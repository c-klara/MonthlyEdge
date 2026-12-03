"""
Forecast page (owner: Cornelius).

The user enters an S&P 500 ticker and picks a model. The page shows the
forecast month, the expected relative return, the stock's rank among all
stocks, its decile group, an error range and the main drivers.

Data source: the `forecast` table (written by
`python -m src.compare_models forecast`). It holds the forecast of all
three models for every stock, so no model is trained in the app. The saved
models in models/ are only used to show the drivers.
"""

import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Make the src package importable when Streamlit runs this file directly
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.compare_models import MODELS, model_file  # noqa: E402
from src.config import DB_PATH  # noqa: E402
from src.features import FEATURES  # noqa: E402
from src.train import INPUT_COLUMNS  # noqa: E402

# The home page writes the ticker to this session key (agreed with Klara)
TICKER_KEY = "ticker"

FEATURE_NAMES = {
    "mom_6m": "Momentum (6 months)",
    "vol_1m": "Volatility (1 month)",
    "volume_1m": "Trading volume (1 month)",
}


def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run one SQL query against the project database and return the result."""
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql(sql, conn, params=params)


def to_decile(rank: pd.Series, n: pd.Series) -> pd.Series:
    """Turn a rank (1 = best) into a decile group from 10 (top 10%) to 1 (bottom 10%)."""
    return 11 - np.ceil(rank * 10 / n).astype(int)


def add_rank(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank all stocks of a month by their forecast and add the decile group.

    A stock is always compared with all other stocks of the same month,
    because the models only say which stocks do better than the others.
    """
    group = df.groupby("month")["prediction"]
    df["rank"] = group.rank(ascending=False, method="min").astype(int)
    df["n_stocks"] = group.transform("size")
    df["decile"] = to_decile(df["rank"], df["n_stocks"])
    return df


@st.cache_data
def load_forecast(model: str) -> pd.DataFrame:
    """Load the stored forecast of one model for all stocks, with rank and decile."""
    df = query("SELECT month, ticker, prediction FROM forecast WHERE model = ?", (model,))
    df["month"] = pd.to_datetime(df["month"])
    return add_rank(df)


@st.cache_data
def load_tickers() -> list[str]:
    """All tickers in our database (the S&P 500 universe)."""
    return query("SELECT DISTINCT ticker FROM prices")["ticker"].tolist()


@st.cache_data
def load_features(month: pd.Timestamp) -> pd.DataFrame:
    """Indicators of all stocks at the end of the given month."""
    df = query("SELECT * FROM features WHERE month LIKE ?", (f"{month:%Y-%m-%d}%",))
    return df.set_index("ticker")


@st.cache_data
def error_range(model: str, decile: int) -> pd.Series:
    """
    How stocks in the same decile group actually did in the test period.

    Uses the out-of-sample `predictions` table (2020-2025). Returns the
    10% and 90% quantile of the actual relative return and the share of
    stocks that beat the average stock.
    """
    df = query("SELECT month, prediction, actual FROM predictions WHERE model = ?", (model,))
    df = add_rank(df)
    actual = df.loc[df["decile"] == decile, "actual"]
    return pd.Series({
        "low": actual.quantile(0.10),
        "high": actual.quantile(0.90),
        "beat": (actual > 0).mean(),   # relative return above 0 = beat the average stock
    })


@st.cache_resource
def load_model(model: str):
    """Load a saved model from models/ (only once per app run)."""
    return joblib.load(model_file(model))


def drivers(model, row: pd.DataFrame) -> pd.Series:
    """
    Effect of each indicator on the forecast of one stock.

    Each indicator rank is set to 0 (the middle of all stocks) and the
    model predicts again. The difference to the real forecast shows how
    much that indicator pushes the forecast up or down.
    """
    base = model.predict(row[INPUT_COLUMNS])[0]
    effects = {}
    for feature in FEATURES:
        neutral = row[INPUT_COLUMNS].copy()
        neutral[f"{feature}_rank"] = 0.0
        effects[feature] = base - model.predict(neutral)[0]
    return pd.Series(effects)


# --- Page layout ------------------------------------------------------------
st.set_page_config(page_title="Forecast", layout="wide")
st.title("Forecast")
st.write("Will this stock beat the average S&P 500 stock next month?")

if not DB_PATH.exists() or query("SELECT name FROM sqlite_master "
                                 "WHERE name = 'forecast'").empty:
    st.error("No forecast found. Run `python -m src.compare_models` and "
             "`python -m src.compare_models forecast` first.")
    st.stop()

# --- Inputs -----------------------------------------------------------------
left, right = st.columns(2)
ticker = left.text_input("S&P 500 ticker", key=TICKER_KEY,
                         placeholder="e.g. AAPL").strip().upper()
# The database uses Yahoo tickers with a dash (BRK-B instead of BRK.B)
ticker = ticker.replace(".", "-")
model_name = right.selectbox("Model", list(MODELS), key="model",
                              index=list(MODELS).index("Random forest"))

forecast = load_forecast(model_name)
if forecast.empty:
    st.error(f"No forecast for {model_name}. Run `python -m src.compare_models forecast`.")
    st.stop()
forecast_month = forecast["month"].max()
# The forecast for month t+1 uses the indicators known at the end of month t
base_month = forecast_month - pd.offsets.MonthEnd(1)

st.info(f"Forecast month: **{forecast_month:%B %Y}** "
        f"(based on data up to the end of {base_month:%B %Y}).")

if not ticker:
    st.stop()
if ticker not in load_tickers():
    st.error(f"{ticker} is not an S&P 500 stock in our database. "
             "Please check the ticker.")
    st.stop()

row = forecast[forecast["ticker"] == ticker]
if row.empty:
    st.error(f"No forecast for {ticker} in {forecast_month:%B %Y} "
             "(not enough price data).")
    st.stop()
row = row.iloc[0]

# --- Result -----------------------------------------------------------------
st.header(f"{ticker}: forecast for {forecast_month:%B %Y}")
col1, col2, col3 = st.columns(3)
col1.metric("Expected relative return", f"{row['prediction'] * 100:+.2f}%",
            help="Expected return next month minus the average return of all "
                 "S&P 500 stocks.")
col2.metric("Rank", f"{row['rank']} of {row['n_stocks']}",
            help="1 = highest expected relative return.")
col3.metric("Decile group", f"{row['decile']} of 10",
            help="10 = top 10% of all stocks (best forecast), 1 = bottom 10%.")

# Error range from the test period
if not query("SELECT name FROM sqlite_master WHERE name = 'predictions'").empty:
    err = error_range(model_name, int(row["decile"]))
    st.write(f"**Error range:** in the test period 2020-2025, 8 out of 10 stocks "
             f"in decile group {row['decile']} of 10 (10 = best forecast) ended between {err['low'] * 100:+.1f}% "
             f"and {err['high'] * 100:+.1f}% relative to the average stock. "
             f"{err['beat'] * 100:.0f}% of them beat the average stock.")

# --- Main drivers -----------------------------------------------------------
st.header("Main drivers")
features = load_features(base_month)
if ticker in features.index and model_file(model_name).exists():
    stock = features.loc[[ticker]]
    effects = drivers(load_model(model_name), stock)
    table = pd.DataFrame({
        "Indicator": [FEATURE_NAMES[f] for f in FEATURES],
        # Rank in [-1, 1] -> share of stocks with a lower value
        "Higher than (% of stocks)": [(stock[f"{f}_rank"].iloc[0] + 1) / 2 * 100
                                      for f in FEATURES],
        "Effect on forecast (%)": [effects[f] * 100 for f in FEATURES],
    })
    st.dataframe(table, hide_index=True,
                 column_config={
                     "Higher than (% of stocks)": st.column_config.NumberColumn(format="%.0f"),
                     "Effect on forecast (%)": st.column_config.NumberColumn(format="%+.2f"),
                 },
                 alt=f"Effect of the three indicators on the forecast for {ticker}")
    st.caption("Effect = forecast minus the forecast with this indicator set to "
               "the middle of all stocks. Positive values push the forecast up.")
else:
    st.warning("Drivers not available. Run `python -m src.compare_models forecast`.")

st.caption("For research and educational purposes only, not investment advice.")
