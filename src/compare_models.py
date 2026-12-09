# AI use: This file was written with the support of Claude (Anthropic),
# which helped generate code and explain concepts we did not yet know.
# All AI-generated code was reviewed, tested and adapted by our team.

"""
Compare three models, tune them fairly, and save them for the app.

Builds on src/train.py (Jakob): it reuses his data loading, his month logic
and the gradient-boosting recipe, and adds linear regression and random
forest. src/train.py itself stays unchanged.

Two commands (run from the project folder):

  python -m src.compare_models
      1. Tune: each model tries a few settings. It learns from months up to
         2016 and is scored on 2017-2019. The test years are never used here.
      2. Test on 2020-2025 with the best settings. For each test year, a fresh
         model is trained on all earlier months and predicts the 12 months of
         that year.
      3. Feature importance: which indicator each model relies on most.
      Output tables: tuning             (model, settings, score, chosen)
                     predictions        (month, ticker, model, prediction, actual)
                     feature_importance (model, feature, importance)

  python -m src.compare_models forecast
      Train each model with its best settings on all months with a known
      result, save it to models/ for the app, and forecast the month after
      the newest complete month in the data. Needs the tuning table, so run
      python -m src.compare_models first.
      Output: table forecast (month, ticker, model, prediction)
              files models/linear_regression.joblib, models/random_forest.joblib,
                    models/gradient_boosting.joblib

The app runs these steps by itself (ensure_results below) when a table is
missing, does not contain all three models, or the forecast is outdated,
so nobody has to run the commands by hand before opening the app.

The three models:
  Linear regression  simple benchmark: one straight-line formula
  Random forest      many independent trees, their forecasts averaged
  Gradient boosting  trees built one after another, each correcting the last
"""

import json
import sys
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterGrid

from src.database import get_connection, read_table, write_table
from src.features import FEATURES
from src.train import INPUT_COLUMNS, last_complete_month, load_features

# Year split. A year here is the year of the forecast month.
LAST_TUNING_TRAIN_YEAR = 2016   # tuning: learn from months up to here ...
FIRST_VALIDATION_YEAR = 2017    # ... and score the settings on 2017-2019
LAST_VALIDATION_YEAR = 2019
FIRST_TEST_YEAR = 2020          # honest test: never used for tuning
LAST_TEST_YEAR = 2025

# Trained models for the app (Cornelius's forecast page loads them from here)
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# The three models with their starting settings
MODELS = {
    # Simple benchmark: return = a + b1*momentum + b2*volatility + b3*activity
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(
        n_estimators=200,      # number of trees, their forecasts are averaged
        max_depth=6,           # each tree asks at most 6 questions in a row
        min_samples_leaf=500,  # each final group of a tree contains at least 500 rows
        n_jobs=-1,             # use all processor cores, keeps the run to a few minutes
        random_state=0,        # same result every time the code runs
    ),
    # Same starting settings as Jakob's train_model in src/train.py
    "Gradient boosting": HistGradientBoostingRegressor(
        max_depth=3,           # each tree asks at most 3 questions in a row
        learning_rate=0.05,    # how strongly each new tree corrects the trees before it
        max_iter=200,          # number of trees
        min_samples_leaf=500,  # each final group of a tree contains at least 500 rows
        random_state=0,        # same result every time the code runs
    ),
}

# Settings tried during tuning; every combination is tested once
SETTINGS_TO_TRY = {
    "Linear regression": {},   # nothing to tune
    "Random forest": {
        "max_depth": [4, 6, 8],                # shallow to deeper trees
        "min_samples_leaf": [200, 500, 1000],  # small to large final groups
    },
    "Gradient boosting": {
        "max_depth": [2, 3, 4],                # shallow to deeper trees
        "learning_rate": [0.02, 0.05, 0.1],    # careful to strong corrections
    },
}


def train_model(name: str, settings: dict, train: pd.DataFrame):
    """
    The model recipe: take the model `name` from MODELS, apply `settings`
    and fit it on `train`. Used for tuning, testing and forecasting.
    """
    model = clone(MODELS[name]).set_params(**settings)
    model.fit(train[INPUT_COLUMNS], train["target"])
    return model


def monthly_correlation(predictions: pd.DataFrame) -> pd.Series:
    """
    For each month: correlation between forecast and actual result across
    all stocks. High = the model puts the stocks in the right order, which
    is what a portfolio built on the rankings needs.
    """
    return predictions.groupby("month")[["prediction", "actual"]].apply(
        lambda g: g["prediction"].corr(g["actual"]))


# --- Tuning --------------------------------------------------------------------
def tune(features: pd.DataFrame) -> pd.DataFrame:
    """
    Try every setting in SETTINGS_TO_TRY: learn from months up to 2016,
    score on 2017-2019 by the average monthly correlation. Marks the best
    setting per model in the column "chosen".
    """
    known = features.dropna(subset=["target"])
    year = known["forecast_month"].dt.year
    train = known[year <= LAST_TUNING_TRAIN_YEAR]
    valid = known[year.between(FIRST_VALIDATION_YEAR, LAST_VALIDATION_YEAR)]

    # Safety check: tuning must never see a test year
    assert valid["forecast_month"].max() < pd.Timestamp(FIRST_TEST_YEAR, 1, 1)

    rows = []
    for name in MODELS:
        for settings in ParameterGrid(SETTINGS_TO_TRY[name]):
            model = train_model(name, settings, train)
            scored = pd.DataFrame({
                "month": valid["forecast_month"],
                "prediction": model.predict(valid[INPUT_COLUMNS]),
                "actual": valid["target"],
            })
            score = monthly_correlation(scored).mean()
            rows.append({"model": name, "settings": json.dumps(settings), "score": score})
            print(f"{name:<18} {json.dumps(settings):<42} correlation 2017-2019: {score:.4f}")

    tuning = pd.DataFrame(rows)
    tuning["chosen"] = False
    tuning.loc[tuning.groupby("model")["score"].idxmax(), "chosen"] = True
    return tuning


def best_settings(tuning: pd.DataFrame) -> dict:
    """Turn the tuning table into {model name: best settings}."""
    chosen = tuning[tuning["chosen"].astype(bool)]
    return {row.model: json.loads(row.settings) for row in chosen.itertuples()}


# --- Testing -------------------------------------------------------------------
def run_tests(features: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each test year and model: train on all earlier months, predict that
    year, and measure feature importance on that year. Returns the
    predictions and the feature importance averaged over the test years.
    """
    known = features.dropna(subset=["target"])
    prediction_parts, importance_parts = [], []
    for year in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        train = known[known["forecast_month"].dt.year < year]
        test = known[known["forecast_month"].dt.year == year]
        if test.empty:
            print(f"{year}: no rows with a known result, skipped")
            continue

        # Safety check: no training result may come from the test year or later
        assert train["forecast_month"].max() < pd.Timestamp(year, 1, 1)

        for name in MODELS:
            model = train_model(name, settings[name], train)
            prediction_parts.append(pd.DataFrame({
                "month": test["forecast_month"],
                "ticker": test["ticker"],
                "model": name,
                "prediction": model.predict(test[INPUT_COLUMNS]),
                "actual": test["target"],
            }))
            # Feature importance: shuffle one indicator at a time and measure
            # how much worse the forecast gets (drop in R2). Bigger drop =
            # the model relies more on that indicator.
            result = permutation_importance(
                model, test[INPUT_COLUMNS], test["target"],
                n_repeats=5,      # shuffle each indicator 5 times, take the average
                random_state=0,   # same shuffles every time the code runs
            )
            importance_parts.append(pd.DataFrame({
                "model": name, "feature": FEATURES,
                "importance": result.importances_mean,
            }))
        print(f"{year}: trained on {len(train):,} rows, predicted {len(test):,} rows per model")

    predictions = pd.concat(prediction_parts, ignore_index=True)
    importance = (pd.concat(importance_parts)
                  .groupby(["model", "feature"], as_index=False)["importance"].mean())
    return predictions, importance


def print_summary(predictions: pd.DataFrame) -> None:
    """Print the accuracy measures for the whole test period, one block per model."""
    print()
    print(f"Test period: {predictions['month'].min():%Y-%m} to {predictions['month'].max():%Y-%m} "
          f"({predictions['month'].nunique()} months)")
    one_model = predictions.drop_duplicates(["month", "ticker"])
    print(f"Always 'up' would score: {(one_model['actual'] > 0).mean() * 100:.1f} %")
    for name, part in predictions.groupby("model", sort=False):
        error = part["prediction"] - part["actual"]
        monthly_corr = monthly_correlation(part)
        t_stat = monthly_corr.mean() / (monthly_corr.std() / np.sqrt(len(monthly_corr)))
        print()
        print(f"{name} ({len(part):,} predictions)")
        print(f"  MAE:                   {error.abs().mean() * 100:.2f} %")
        print(f"  RMSE:                  {np.sqrt((error ** 2).mean()) * 100:.2f} %")
        print(f"  R2 vs. always 0%:      {1 - (error ** 2).sum() / (part['actual'] ** 2).sum():.4f}")
        print(f"  Hit rate (right sign): "
              f"{(np.sign(part['prediction']) == np.sign(part['actual'])).mean() * 100:.1f} %")
        print(f"  Monthly correlation:   {monthly_corr.mean():.4f}  (t-statistic {t_stat:.2f})")


# --- Forecasting ---------------------------------------------------------------
def model_file(name: str) -> Path:
    """File name of a saved model, e.g. models/random_forest.joblib."""
    return MODELS_DIR / (name.lower().replace(" ", "_") + ".joblib")


def make_forecast(features: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """
    For each model: train on all months with a known result, save the model
    to models/ for the app, and forecast the next month for every stock.
    """
    known = features.dropna(subset=["target"])
    base_month = last_complete_month()
    latest = features[features["month"] == base_month]
    if latest.empty:
        raise ValueError(f"No feature rows for {base_month:%Y-%m}. Run python -m src.features first.")

    MODELS_DIR.mkdir(exist_ok=True)
    parts = []
    for name in MODELS:
        model = train_model(name, settings[name], known)
        joblib.dump(model, model_file(name))
        parts.append(pd.DataFrame({
            "month": latest["forecast_month"],
            "ticker": latest["ticker"],
            "model": name,
            "prediction": model.predict(latest[INPUT_COLUMNS]),
        }))
        print(f"{name}: saved to {model_file(name)}")

    print(f"Trained on {len(known):,} rows ({known['forecast_month'].min():%Y-%m} "
          f"to {known['forecast_month'].max():%Y-%m})")
    print(f"Forecast for {base_month + pd.offsets.MonthEnd(1):%Y-%m}, "
          f"based on data up to the end of {base_month:%Y-%m}: {len(latest)} stocks per model")
    return pd.concat(parts, ignore_index=True).sort_values(["model", "ticker"])


# --- Automatic run for the app -------------------------------------------------
def models_in_table(table: str) -> set:
    """The model names stored in a table; an empty set if the table does not exist."""
    with closing(get_connection()) as conn:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                              (table,)).fetchone()
        if not exists:
            return set()
        return {row[0] for row in conn.execute(f"SELECT DISTINCT model FROM {table}")}


def forecast_is_current() -> bool:
    """True if the forecast is for the month after the newest complete month of data."""
    with closing(get_connection()) as conn:
        newest = conn.execute("SELECT MAX(month) FROM forecast").fetchone()[0]
    expected = last_complete_month() + pd.offsets.MonthEnd(1)
    return newest is not None and pd.Timestamp(newest) == expected


def missing_steps() -> list[str]:
    """
    Which steps must run so that every result table holds all three models:
    "tune", "test" and/or "forecast". An empty list means everything is ready.
    """
    all_models = set(MODELS)
    if models_in_table("tuning") != all_models:
        return ["tune", "test", "forecast"]   # new settings: redo everything after tuning
    steps = []
    if (models_in_table("predictions") != all_models
            or models_in_table("feature_importance") != all_models):
        steps.append("test")
    if models_in_table("forecast") != all_models or not forecast_is_current():
        steps.append("forecast")
    return steps


def ensure_results() -> None:
    """Run only the missing steps. Called by the app pages; does nothing if all is ready."""
    steps = missing_steps()
    if not steps:
        return
    features = load_features()
    if "tune" in steps:
        write_table(tune(features), "tuning")
    settings = best_settings(read_table("tuning"))
    if "test" in steps:
        predictions, importance = run_tests(features, settings)
        write_table(predictions, "predictions")
        write_table(importance, "feature_importance")
    if "forecast" in steps:
        write_table(make_forecast(features, settings), "forecast")


def main() -> None:
    features = load_features()
    if len(sys.argv) > 1 and sys.argv[1] == "forecast":
        try:
            settings = best_settings(read_table("tuning"))
        except Exception:
            sys.exit("No tuning results found. Run python -m src.compare_models first.")
        forecast = make_forecast(features, settings)
        write_table(forecast, "forecast")
        print(f"Stored the forecast for {forecast['ticker'].nunique()} stocks "
              f"and {forecast['model'].nunique()} models in the table 'forecast'")
    else:
        print("Step 1: tuning on 2017-2019")
        tuning = tune(features)
        write_table(tuning, "tuning")
        settings = best_settings(tuning)
        print("Chosen settings:", settings)

        print("\nStep 2: testing on 2020-2025")
        predictions, importance = run_tests(features, settings)
        write_table(predictions, "predictions")
        write_table(importance, "feature_importance")
        print_summary(predictions)

        print("\nFeature importance (drop in R2 when the indicator is shuffled):")
        print(importance.pivot(index="feature", columns="model", values="importance").to_string())
        print(f"\nStored {len(predictions):,} predictions in 'predictions', "
              f"the tuning results in 'tuning' and the feature importance in 'feature_importance'")


if __name__ == "__main__":
    main()
