# AI use: This file was written with the support of Claude (Anthropic),
# which helped generate code and explain concepts we did not yet know.
# All AI-generated code was reviewed, tested and adapted by our team.

"""
Forecast page (owner: Cornelius).

The user enters an S&P 500 ticker and picks a model. The page shows the
forecast month, the expected relative return, the stock's rank among all
stocks, its decile group and an error range. Below that: the forecasts of
all three models, the stock's three indicators and how often the model got
the direction right for this stock in the past.

Data sources: the `forecast` table (written by
`python -m src.compare_models forecast`) with the forecast of all three
models for every stock, so no model is trained in the app; the `features`
table for the indicators; the `predictions` table for the track record.
"""

import sqlite3
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Make the src package importable when Streamlit runs this file directly
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.compare_models import MODELS, ensure_results, missing_steps  # noqa: E402
from src.config import DB_PATH  # noqa: E402
from src.features import FEATURES  # noqa: E402

# The home page writes the ticker to this session key (agreed with Klara)
TICKER_KEY = "ticker"

FEATURE_NAMES = {
    "mom_6m": "Momentum",
    "vol_1m": "Volatility",
    "volume_1m": "Trading activity",
}

# Same colours as the home page (app/app.py)
GREEN = "#5DB07E"   # above the average stock
RED = "#D0584F"     # below the average stock
GREY = "#8C928F"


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
    group = df.groupby(["month", "model"])["prediction"]
    df["rank"] = group.rank(ascending=False, method="min").astype(int)
    df["n_stocks"] = group.transform("size")
    df["decile"] = to_decile(df["rank"], df["n_stocks"])
    return df


@st.cache_data
def load_forecast() -> pd.DataFrame:
    """Load the stored forecast of all models for all stocks, with rank and decile."""
    df = query("SELECT month, ticker, model, prediction FROM forecast")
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
    df = query("SELECT month, model, prediction, actual FROM predictions "
               "WHERE model = ?", (model,))
    df = add_rank(df)
    actual = df.loc[df["decile"] == decile, "actual"]
    return pd.Series({
        "low": actual.quantile(0.10),
        "high": actual.quantile(0.90),
        "beat": (actual > 0).mean(),   # relative return above 0 = beat the average stock
    })


@st.cache_data
def track_record(model: str, ticker: str) -> pd.Series:
    """
    How often the model got the direction right for one stock in the test period.

    Uses the out-of-sample `predictions` table (2020-2025). The direction is
    right when forecast and actual relative return have the same sign
    (both above or both below the average stock).
    """
    df = query("SELECT month, prediction, actual FROM predictions "
               "WHERE model = ? AND ticker = ?", (model, ticker))
    hits = np.sign(df["prediction"]) == np.sign(df["actual"])
    return pd.Series({"hits": int(hits.sum()), "months": len(df)})


# --- Page layout ------------------------------------------------------------
st.set_page_config(page_title="Forecast", layout="wide")
st.title("Forecast")
st.write("Will this stock beat the average S&P 500 stock next month?")

if not DB_PATH.exists():
    st.error("No database found. Run `python -m src.fetch_data` "
             "and `python -m src.features` first.")
    st.stop()

# Train the three models automatically if their results are missing or outdated
if missing_steps():
    with st.spinner("Preparing the forecasts of all three models. "
                    "The first time, this takes a few minutes ..."):
        ensure_results()
    st.cache_data.clear()

# --- Inputs -----------------------------------------------------------------
left, right = st.columns(2)
ticker = left.text_input("S&P 500 ticker", key=TICKER_KEY,
                         placeholder="e.g. AAPL").strip().upper()
# The database uses Yahoo tickers with a dash (BRK-B instead of BRK.B)
ticker = ticker.replace(".", "-")
model_name = right.selectbox("Model", list(MODELS), key="model",
                              index=list(MODELS).index("Random forest"))

all_models = load_forecast()
forecast = all_models[all_models["model"] == model_name]
if forecast.empty:
    st.error(f"No forecast for {model_name}. Please reload the page.")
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
has_predictions = not query("SELECT name FROM sqlite_master "
                            "WHERE name = 'predictions'").empty
if has_predictions:
    err = error_range(model_name, int(row["decile"]))
    st.write(f"**Error range:** in the test period 2020-2025, 8 out of 10 stocks "
             f"in decile group {row['decile']} of 10 (10 = best forecast) ended between {err['low'] * 100:+.1f}% "
             f"and {err['high'] * 100:+.1f}% relative to the average stock. "
             f"{err['beat'] * 100:.0f}% of them beat the average stock.")

# --- All three models ------------------------------------------------------
st.header("All three models")
models = all_models[all_models["ticker"] == ticker][["model", "prediction"]].copy()
models["prediction"] *= 100
# Direction: above (> 0) or below (< 0) the average stock next month
n_above = int((models["prediction"] > 0).sum())
n_agree = max(n_above, len(models) - n_above)
majority = "better" if n_above > len(models) / 2 else "worse"
st.write(f"**{n_agree}/{len(models)} agree:** {ticker} is expected to do {majority} than the "
         "average stock next month.")
# Simple average of the three forecasts, the same number as in the home page's ticker tape
st.write(f"Average of all three: {models['prediction'].mean():+.2f}%")
bars = alt.Chart(models).mark_bar().encode(
    x=alt.X("prediction:Q", title="Expected relative return (%)"),
    y=alt.Y("model:N", title=None, sort=list(MODELS)),
    color=alt.condition("datum.prediction > 0", alt.value(GREEN), alt.value(RED)),
    tooltip=[alt.Tooltip("model:N", title="Model"),
             alt.Tooltip("prediction:Q", title="Forecast (%)", format="+.2f")],
)
zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=GREY).encode(x="x:Q")
st.altair_chart((bars + zero).properties(height=150), width="stretch",
                alt=f"Forecasts of the three models for {ticker}: "
                    f"{n_agree} of {len(models)} expect it to do {majority} than the average stock")

# --- Why this forecast --------------------------------------------------------
st.header("Why this forecast")
features = load_features(base_month)
if ticker in features.index:
    ranks = pd.DataFrame({
        "indicator": [FEATURE_NAMES[f] for f in FEATURES],
        # Rank among all stocks that month: -1 = lowest, 0 = middle, +1 = highest
        "rank": [features.loc[ticker, f"{f}_rank"] for f in FEATURES],
    })
    chart = alt.Chart(ranks).mark_bar(color=GREY).encode(
        x=alt.X("rank:Q", title="Rank among all stocks (-1 = lowest, +1 = highest)",
                scale=alt.Scale(domain=[-1, 1])),
        y=alt.Y("indicator:N", title=None, sort=list(FEATURE_NAMES.values())),
        tooltip=[alt.Tooltip("indicator:N", title="Indicator"),
                 alt.Tooltip("rank:Q", title="Rank", format="+.2f")],
    )
    st.altair_chart((chart + zero).properties(height=150), width="stretch",
                    alt=f"Indicators of {ticker} at the end of {base_month:%B %Y}, "
                        "ranked against all S&P 500 stocks")
    st.caption(f"The three indicators the models use, at the end of {base_month:%B %Y}.")
else:
    st.caption("The indicators for this stock are not available.")

# --- Track record for this stock ------------------------------------------------
st.header("Track record for this stock")
record = track_record(model_name, ticker) if has_predictions else None
if record is not None and record["months"] > 0:
    st.write(f"In the test period 2020-2025, the {model_name.lower()} model got the "
             f"direction right for {ticker} in **{record['hits']} of "
             f"{record['months']} months** ({record['hits'] / record['months'] * 100:.0f}%).")
else:
    st.caption(f"No test forecasts for {ticker}.")

st.caption("For research and educational purposes only, not investment advice.")
