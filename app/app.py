"""
Home page of the Streamlit app (owner: Klara).

States the problem the app solves (Requirement 1), explains how to use it,
and shows the disclaimer. The other pages live in app/pages/ and appear
automatically in the sidebar:
- 1_Forecast.py       (Cornelius): live forecast for one stock
- 2_Model_quality.py  (Andri):     how reliable each model is

Run from the project root:  streamlit run app/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the src package importable when Streamlit runs this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH  # noqa: E402
from src.database import read_table  # noqa: E402

# Working title until the team votes on the name; change it here only
APP_NAME = "Stock Forecast"

st.set_page_config(page_title=APP_NAME, layout="wide")
st.title("ML Stock Ranking")
st.caption("Week-1 skeleton: data pipeline and first feature")

# Stop with a helpful message if the data scripts have not been run yet
if not DB_PATH.exists():
    st.error("No database found. Run `python -m src.fetch_data` "
             "and `python -m src.features` first.")
    st.stop()


@st.cache_data
def database_summary() -> dict | None:
    """
    Return the key facts about our data for the home page:
    number of stocks and the period covered.

    Returns None if the database has not been built yet, so the page
    still works on a fresh clone.
    """
    if not DB_PATH.exists():
        return None
    prices = read_table("prices", parse_dates=["date"])
    return {
        "stocks": prices["ticker"].nunique(),
        "start": prices["date"].min().year,
        "end": prices["date"].max().year,
    }


# --- Title and the question the app answers --------------------------------
st.title(APP_NAME)
st.subheader("Will this stock beat the market next month?")

# --- Section 2: first evidence — does momentum predict next month? --------
st.header("Does momentum predict next month's relative return?")
st.write(
    "Each month, stocks are sorted into ten groups by 6-month momentum. "
    "The chart shows each group's average next-month return relative to "
    "the average stock. A rising pattern means momentum carries a signal."
)
# --- Problem and use case (Requirement 1) ----------------------------------
st.markdown(
    """
    Large asset managers employ quantitative research teams that test
    systematically whether a stock is likely to outperform. Smaller asset
    managers and family offices usually decide with spreadsheets and
    intuition instead.

    **This app closes that gap.** Enter any S&P 500 stock, and machine-learning
    models we trained ourselves forecast its return over the next month
    **relative to the overall market**, together with an honest measure of
    how reliable such forecasts have been in the past.
    """
)

data = FEATURES.dropna(subset=["target"]).copy()
data["decile"] = data.groupby("month")["mom_6m"].transform(
    lambda x: pd.qcut(x, 10, labels=False, duplicates="drop") + 1
)
by_decile = data.groupby("decile")["target"].mean() * 100  # in percent
by_decile.index = by_decile.index.astype(int).astype(str)
st.bar_chart(by_decile, x_label="Momentum decile (1 = lowest)",
             y_label="Avg. next-month excess return (%)")
# --- Key facts about the data, read live from the database -----------------
summary = database_summary()
if summary:
    col1, col2, col3 = st.columns(3)
    col1.metric("Stocks covered", f"{summary['stocks']}")
    col2.metric("Price history", f"{summary['start']}–{summary['end']}")
    col3.metric("Models compared", "3 + benchmark")
else:
    st.info("Database not found. Run `python -m src.fetch_data` first.")

# --- How to use the app ---------------------------------------------------
st.header("How to use it")
st.markdown(
    """
    1. **Forecast:** open the *Forecast* page in the sidebar, type a ticker
       (for example AAPL) and choose a model. The app loads the latest prices
       live and shows next month's forecast with its typical error range.
    2. **Model quality:** open the *Model quality* page to see how accurate
       each model was on 2020–2025, data the models never saw in training,
       and how it compares with simply guessing 0%.
    """
)

# --- Section 3: monthly ranking ------------------------------------------
st.header("Momentum ranking by month")
months = sorted(features["month"].unique(), reverse=True)
month = st.selectbox("Select a month", months,
                     format_func=lambda m: pd.Timestamp(m).strftime("%Y-%m"))
ranking = (features[features["month"] == month]
           .sort_values("mom_6m", ascending=False)
           [["ticker", "mom_6m", "vol_1m", "volume_1m"]])
left, right = st.columns(2)
left.subheader("Top 10")
left.dataframe(ranking.head(10), hide_index=True)
right.subheader("Bottom 10")
right.dataframe(ranking.tail(10), hide_index=True)
# --- What the forecast means ---------------------------------------------
st.header("What the forecast means")
st.markdown(
    """
    The models predict a stock's **excess return**: its return next month
    minus the return of the whole market. Example: the stock rises 3% and
    the market rises 1%, so the excess return is **+2%**.

    The forecast is based on four indicators computed from past prices:
    momentum over the last year, last month's return, volatility over the
    last three months, and trading liquidity.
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
