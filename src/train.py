# AI use: This file was written with the support of Claude (Anthropic),
# which helped generate code and explain concepts we did not yet know.
# All AI-generated code was reviewed, tested and adapted by our team.

"""
Train the model, test it, and make forecasts.

Two commands (run from the project folder):

  python -m src.train
      Test the model on 2019-2025. For each test year, a fresh model is
      trained on all earlier months and predicts the 12 months of that year.
      Output table: gb_predictions (month, ticker, model, prediction, actual)

  python -m src.train forecast
      Train one model on all months with a known result and forecast the
      month after the newest complete month in the data.
      Output table: gb_forecast (month, ticker, model, prediction)

The app uses the tables predictions and forecast from src/compare_models.py
(all three models). This file writes to its own tables, gb_predictions and
gb_forecast, so running it never overwrites the app's results.

How the rows line up: a row of the features table for month t holds the
features known at the end of month t, and its target is the excess return
of month t+1. The column "month" in both output tables is the month that
is forecast (t+1).
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.database import get_connection, read_table, write_table
from src.features import FEATURES

MODEL_NAME = "Gradient boosting"
INPUT_COLUMNS = [name + "_rank" for name in FEATURES]   # the model reads the ranks
FIRST_TEST_YEAR = 2019
LAST_TEST_YEAR = 2025


def train_model(train: pd.DataFrame) -> HistGradientBoostingRegressor:
    """The model recipe. Used for both testing and forecasting."""
    model = HistGradientBoostingRegressor(
        max_depth=3,           # each tree asks at most 3 questions in a row
        learning_rate=0.05,    # how strongly each new tree corrects the trees before it
        max_iter=200,          # number of trees
        min_samples_leaf=500,  # each final group of a tree contains at least 500 rows
        random_state=0,        # same result every time the code runs
    )
    model.fit(train[INPUT_COLUMNS], train["target"])
    return model


def load_features() -> pd.DataFrame:
    """Load the features table and add the month each row's target belongs to."""
    features = read_table("features", parse_dates=["month"])
    features["forecast_month"] = features["month"] + pd.offsets.MonthEnd(1)
    return features


# --- Testing -------------------------------------------------------------------
def run_tests(features: pd.DataFrame) -> pd.DataFrame:
    """Train one model per test year on all earlier months; predict that year."""
    known = features.dropna(subset=["target"])
    parts = []
    for year in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        train = known[known["forecast_month"].dt.year < year]
        test = known[known["forecast_month"].dt.year == year]
        if test.empty:
            print(f"{year}: no rows with a known result, skipped")
            continue

        # Safety check: no training result may come from the test year or later
        assert train["forecast_month"].max() < pd.Timestamp(year, 1, 1)

        model = train_model(train)
        parts.append(pd.DataFrame({
            "month": test["forecast_month"],
            "ticker": test["ticker"],
            "model": MODEL_NAME,
            "prediction": model.predict(test[INPUT_COLUMNS]),
            "actual": test["target"],
        }))
        print(f"{year}: trained on {len(train):,} rows, predicted {len(test):,} rows")
    return pd.concat(parts, ignore_index=True)


def print_summary(predictions: pd.DataFrame) -> None:
    """Print the accuracy measures for the whole test period."""
    error = predictions["prediction"] - predictions["actual"]
    monthly_corr = predictions.groupby("month")[["prediction", "actual"]].apply(
        lambda g: g["prediction"].corr(g["actual"]))
    t_stat = monthly_corr.mean() / (monthly_corr.std() / np.sqrt(len(monthly_corr)))
    print()
    print(f"Test period: {predictions['month'].min():%Y-%m} to {predictions['month'].max():%Y-%m} "
          f"({predictions['month'].nunique()} months, {len(predictions):,} predictions)")
    print(f"MAE:                     {error.abs().mean() * 100:.2f} %")
    print(f"RMSE:                    {np.sqrt((error ** 2).mean()) * 100:.2f} %")
    print(f"R2 vs. always 0%:        {1 - (error ** 2).sum() / (predictions['actual'] ** 2).sum():.4f}")
    print(f"Hit rate (right sign):   "
          f"{(np.sign(predictions['prediction']) == np.sign(predictions['actual'])).mean() * 100:.1f} %")
    print(f"Always 'up' would score: {(predictions['actual'] > 0).mean() * 100:.1f} %")
    print(f"Monthly correlation:     {monthly_corr.mean():.4f}  (t-statistic {t_stat:.2f})")


# --- Forecasting ---------------------------------------------------------------
def last_complete_month() -> pd.Timestamp:
    """The newest month whose last trading day is in the price data."""
    with get_connection() as conn:
        last_day = pd.Timestamp(conn.execute("SELECT MAX(date) FROM prices").fetchone()[0])
    last_business_day = last_day + pd.offsets.BMonthEnd(0)
    if last_day >= last_business_day:
        return last_day + pd.offsets.MonthEnd(0)
    return last_day - pd.offsets.MonthEnd(1)       # current month unfinished: use the one before


def make_forecast(features: pd.DataFrame) -> pd.DataFrame:
    """Train on all months with a known result; forecast the next month for every stock."""
    known = features.dropna(subset=["target"])
    base_month = last_complete_month()
    latest = features[features["month"] == base_month]
    if latest.empty:
        raise ValueError(f"No feature rows for {base_month:%Y-%m}. Run python -m src.features first.")

    model = train_model(known)
    forecast = pd.DataFrame({
        "month": latest["forecast_month"],
        "ticker": latest["ticker"],
        "model": MODEL_NAME,
        "prediction": model.predict(latest[INPUT_COLUMNS]),
    }).sort_values("ticker")
    print(f"Trained on {len(known):,} rows ({known['forecast_month'].min():%Y-%m} "
          f"to {known['forecast_month'].max():%Y-%m})")
    print(f"Forecast for {base_month + pd.offsets.MonthEnd(1):%Y-%m}, "
          f"based on data up to the end of {base_month:%Y-%m}: {len(forecast)} stocks")
    return forecast


def main() -> None:
    features = load_features()
    if len(sys.argv) > 1 and sys.argv[1] == "forecast":
        forecast = make_forecast(features)
        write_table(forecast, "gb_forecast")
        print(forecast.head(10).to_string(index=False))
        print(f"Stored the forecast for {len(forecast)} stocks in the table 'gb_forecast'")
    else:
        predictions = run_tests(features)
        write_table(predictions, "gb_predictions")
        print_summary(predictions)
        print(f"\nStored {len(predictions):,} predictions in the table 'gb_predictions'")


if __name__ == "__main__":
    main()