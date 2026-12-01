"""
Home page of the Streamlit app (owner: Klara).

States the problem the app solves (Requirement 1), shows live key facts
from our database (Requirement 2), gives a first look at the models'
track record (Requirement 3), and lets the user jump straight to a
forecast (Requirement 4). The other pages live in app/pages/ and appear
automatically in the sidebar:
- 1_Forecast.py       (Cornelius): live forecast for one stock
- 2_Model_quality.py  (Andri):     how reliable each model is

Run from the project root:  streamlit run app/app.py
"""

import sqlite3
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Make the src package importable when Streamlit runs this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH  # noqa: E402
from src.database import read_table  # noqa: E402

# App name chosen by the team; change it here only
APP_NAME = "MonthlyEdge"

# The forecast page reads the ticker from this session key, so a ticker
# typed on the home page is already filled in there (agreed with Cornelius)
TICKER_KEY = "ticker"
FORECAST_PAGE = Path(__file__).parent / "pages" / "1_Forecast.py"

st.set_page_config(page_title=APP_NAME, page_icon="📈", layout="wide")


def table_exists(name: str) -> bool:
    """Return True if the given table exists in the project database."""
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
    return row is not None


@st.cache_data
def database_summary() -> dict:
    """
    Key facts about our data, read live from the database:
    number of stocks, the years covered and the date of the latest price.
    """
    prices = read_table("prices", parse_dates=["date"])
    return {
        "stocks": prices["ticker"].nunique(),
        "start": prices["date"].min().year,
        "end": prices["date"].max().year,
        "latest": prices["date"].max(),
    }


@st.cache_data
def track_record() -> pd.DataFrame | None:
    """
    Direction hit rate per test year and model, from the `predictions`
    table written by src/train.py: how often the forecast had the right
    sign (stock beats / trails the market). Returns None until the
    models have been tested.
    """
    if not table_exists("predictions"):
        return None
    preds = read_table("predictions", parse_dates=["month"])
    preds["year"] = preds["month"].dt.year
    preds["hit"] = np.sign(preds["prediction"]) == np.sign(preds["actual"])
    # One row per year, one column per model, values in percent
    return preds.pivot_table(index="year", columns="model",
                             values="hit", aggfunc="mean") * 100


# --- Title and the question the app answers --------------------------------
st.title(APP_NAME)
st.subheader("Will this stock beat the market next month?")

# --- Problem and use case (Requirement 1) ----------------------------------
st.markdown(
    """
    Large asset managers employ quantitative research teams that test
    systematically whether a stock is likely to outperform. Smaller asset
    managers and family offices usually decide with spreadsheets and
    intuition instead.

    **MonthlyEdge closes that gap.** Enter any S&P 500 stock, and
    machine-learning models we trained ourselves forecast how it will do
    next month **compared with the other S&P 500 stocks**, together with an
    honest measure of how reliable such forecasts have been in the past.
    """
)

# --- Quick start: type a ticker, jump to the forecast (Requirement 4) ------
# Shown only once the forecast page exists, so the button never breaks
if FORECAST_PAGE.exists():
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    ticker = left.text_input("Try it: enter an S&P 500 ticker",
                             placeholder="e.g. AAPL, MSFT, NVDA")
    if right.button("Get forecast", type="primary", use_container_width=True):
        if ticker.strip():
            st.session_state[TICKER_KEY] = ticker.strip().upper()
            st.switch_page("pages/1_Forecast.py")
        else:
            st.warning("Please enter a ticker first.")

# --- Key facts, read live from the database (Requirement 2) ---------------
if not DB_PATH.exists():
    st.info("Database not found. Run `python -m src.fetch_data` first.")
    st.stop()

summary = database_summary()
record = track_record()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Stocks covered", f"{summary['stocks']}")
col2.metric("Price history", f"{summary['start']}–{summary['end']}")
col3.metric("Models tested", f"{record.shape[1]}" if record is not None else "–")
col4.metric("Latest price data", f"{summary['latest']:%d %b %Y}")

# --- Track record: a first look at forecast quality (Requirement 3) --------
if record is not None:
    st.header("Track record")
    st.markdown(
        "How often did the forecast get the direction right? Each year below "
        "was predicted by a model trained **only on earlier years**. The "
        "dashed line at 50% is what a coin flip would achieve."
    )
    # Long format for Altair: one row per (year, model)
    data = record.reset_index().melt("year", var_name="Model",
                                     value_name="Direction correct (%)")
    lines = alt.Chart(data).mark_line(point=True).encode(
        x=alt.X("year:O", title="Test year"),
        y=alt.Y("Direction correct (%):Q", scale=alt.Scale(zero=False)),
        color="Model:N",
    )
    # Coin-flip benchmark: 50% correct by chance
    coin_flip = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(
        strokeDash=[6, 4], color="gray").encode(y=alt.Y("y:Q", title="Direction correct (%)"))
    st.altair_chart(lines + coin_flip, use_container_width=True)
    best = record.mean().idxmax()
    st.caption(
        f"Average over all test years: {best} {record[best].mean():.1f}%. "
        "Details per model and stock are on the Model quality page."
    )

# --- How to use the app ---------------------------------------------------
st.header("How to use it")
st.markdown(
    """
    1. **Forecast:** type a ticker (for example AAPL) and choose a model.
       The app loads the latest prices live and shows next month's forecast
       with its typical error range.
    2. **Model quality:** see how accurate each model was on 2019–2025,
       years it never saw in training, and how it compares with simply
       guessing 0%.
    """
)

# --- What the forecast means ---------------------------------------------
st.header("What the forecast means")
st.markdown(
    """
    The models predict a stock's **relative return**: its return next month
    minus the average return of all S&P 500 stocks that month. Example: the
    stock rises 3% while the average stock rises 1%, so the relative return
    is **+2%**.

    The forecast is based on three indicators computed from past prices:
    momentum over the last six months, volatility over the last month, and
    how much money was traded in the stock per day.
    """
)

# --- Disclaimer -----------------------------------------------------------
st.divider()
st.caption(
    "For research and educational purposes only, not investment advice. "
    "Monthly stock returns are hard to predict; past forecast accuracy does "
    "not guarantee future results. Data: Yahoo Finance (yfinance), "
    "Kenneth R. French Data Library. Group 05.01, University of St. Gallen, "
    "Fundamentals and Methods of Computer Science, HS 2026."
)
