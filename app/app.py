"""
Home page of the Streamlit app (owner: Klara).

States the problem the app solves (Requirement 1), shows live key facts
from our database (Requirement 2), gives a first look at the models'
track record (Requirement 3), and lets the user jump straight to a
forecast (Requirement 4). The other pages live in app/pages/ and appear
automatically in the sidebar:
- 1_Forecast.py       (Cornelius): live forecast for one stock
- 2_Model_quality.py  (Andri):     how reliable each model is

The app's colours and the hidden developer menu are set for all pages
in .streamlit/config.toml.

Run from the project root:  streamlit run app/app.py
"""

import sqlite3
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# Make the src package importable when Streamlit runs this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH  # noqa: E402

# App name chosen by the team; change it here only
APP_NAME = "MonthlyEdge"

# The forecast page reads the ticker from this session key, so a ticker
# typed on the home page is already filled in there (agreed with Cornelius)
TICKER_KEY = "ticker"
FORECAST_PAGE = Path(__file__).parent / "pages" / "1_Forecast.py"


st.set_page_config(page_title=APP_NAME, page_icon=":material/trending_up:",
                   layout="wide")


# --- Data access -------------------------------------------------------------
def query(sql: str) -> pd.DataFrame:
    """Run one SQL query against the project database and return the result."""
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql(sql, conn)


def table_exists(name: str) -> bool:
    """Return True if the given table exists in the project database."""
    result = query(f"SELECT name FROM sqlite_master "
                   f"WHERE type='table' AND name='{name}'")
    return not result.empty


@st.cache_data
def database_summary() -> dict:
    """
    Key facts about our data: number of stocks, first and last price date.

    Computed inside the database with one SQL query, so the home page
    loads instantly instead of reading all 2.5 million price rows.
    """
    row = query("SELECT COUNT(DISTINCT ticker) AS stocks, "
                "MIN(date) AS first, MAX(date) AS last FROM prices").iloc[0]
    return {
        "stocks": int(row["stocks"]),
        "first": pd.Timestamp(row["first"]),
        "last": pd.Timestamp(row["last"]),
    }


@st.cache_data
def track_record() -> pd.DataFrame | None:
    """
    Direction hit rate per test year and model, from the `predictions`
    table written by src/train.py: how often the forecast had the right
    sign (stock beats / trails the average stock). Returns None until the
    models have been tested.
    """
    if not table_exists("predictions"):
        return None
    # A hit = forecast and actual result have the same sign (both > 0 or both < 0)
    return query(
        """
        SELECT CAST(strftime('%Y', month) AS INTEGER) AS year,
               model,
               100.0 * AVG((prediction > 0) = (actual > 0)) AS hit_rate
        FROM predictions
        GROUP BY year, model
        ORDER BY year, model
        """
    )


@st.cache_data
def forecast_groups(model: str) -> pd.DataFrame:
    """
    Do higher forecasts really lead to higher returns? For one model, sort
    the stocks each test month into ten equal groups by their forecast
    (1 = lowest, 10 = highest) and average what each group really earned
    relative to the average stock. If the model has learned something, the
    bars rise from left to right.
    """
    preds = query(f"SELECT month, prediction, actual FROM predictions "
                  f"WHERE model = '{model}'")
    # Rank within each month first, so every month contributes equally
    preds["group"] = preds.groupby("month")["prediction"].transform(
        lambda p: pd.qcut(p.rank(method="first"), 10, labels=False) + 1)
    groups = preds.groupby("group")["actual"].mean().mul(100).reset_index()
    groups.columns = ["group", "actual"]
    return groups


# --- Styling: navy banner and card-style key figures -----------------------
# Streamlit has no built-in banner, so a little CSS is added here. Colours
# match the theme in .streamlit/config.toml.
st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(135deg, #1F3A5F 0%, #2E5A8C 100%);
        border-radius: 16px;
        padding: 2.6rem 2.4rem 2.2rem;
        margin-bottom: 1.5rem;
        color: #FFFFFF;
    }
    .hero .eyebrow {
        font-size: 0.8rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        opacity: 0.75;
        margin-bottom: 0.4rem;
    }
    .hero h1 {
        color: #FFFFFF;
        font-size: 3rem;
        font-weight: 700;
        padding: 0;
        margin: 0 0 0.6rem;
    }
    .hero .question {
        font-size: 1.45rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .hero .promise {
        font-size: 1.05rem;
        opacity: 0.85;
        margin: 0;
    }
    /* Key figures as cards instead of loose numbers */
    div[data-testid="stMetric"] {
        background: #F2F5F9;
        border: 1px solid #E1E7EF;
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.7rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Hero: name, question and the one-sentence promise ----------------------
st.markdown(
    f"""
    <div class="hero">
        <div class="eyebrow">Machine-learning forecasts · S&amp;P 500</div>
        <h1>{APP_NAME}</h1>
        <div class="question">Will this stock beat the market next month?</div>
        <p class="promise">Forecasts from models we trained ourselves, with an
        honest record of how often they were right.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Quick start: type a ticker, jump to the forecast (Requirement 4) ------
# Shown only once the forecast page exists, so the button never breaks
if FORECAST_PAGE.exists():
    with st.form("quick_start", border=False):
        left, right = st.columns([4, 1], vertical_alignment="bottom")
        ticker = left.text_input("Enter an S&P 500 ticker",
                                 placeholder="e.g. AAPL, MSFT, NVDA")
        submitted = right.form_submit_button(
            "Get forecast", type="primary", width="stretch")
    if submitted:
        if ticker.strip():
            st.session_state[TICKER_KEY] = ticker.strip().upper()
            st.switch_page("pages/1_Forecast.py")
        else:
            st.warning("Please enter a ticker first.")

# --- Problem and use case (Requirement 1) ----------------------------------
st.header("Why MonthlyEdge")
st.markdown(
    """
    Large asset managers employ quantitative research teams that test
    systematically whether a stock is likely to outperform. Smaller asset
    managers and family offices usually decide with spreadsheets and
    intuition instead. **MonthlyEdge closes that gap:** a systematic,
    tested second opinion on any S&P 500 stock, in seconds.
    """
)

# --- How it works: three steps at a glance (Requirements 1, 2, 5) ----------
st.header("How it works")
step1, step2, step3 = st.columns(3)
with step1.container(border=True, height="stretch"):
    st.markdown("#### :material/database: 1 · Data")
    st.markdown("Daily prices of all S&P 500 stocks since 2004, loaded through "
                "the yfinance API and stored in our own SQLite database.")
with step2.container(border=True, height="stretch"):
    st.markdown("#### :material/model_training: 2 · Models")
    st.markdown("Three indicators per stock and month feed models we trained "
                "ourselves, each tested on years it never saw.")
with step3.container(border=True, height="stretch"):
    st.markdown("#### :material/insights: 3 · Forecast")
    st.markdown("For the stock you choose: will it beat the average S&P 500 "
                "stock next month, and by how much?")

# --- Key facts, read live from the database (Requirement 2) ---------------
if not DB_PATH.exists():
    st.info("Database not found. Run `python -m src.fetch_data` first.")
    st.stop()

summary = database_summary()
record = track_record()

st.header("At a glance")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Stocks covered", f"{summary['stocks']}",
            help="S&P 500 members with price data in our database.")
col2.metric("Price history", f"{summary['first'].year}–{summary['last'].year}",
            help="Daily closing prices and volumes from Yahoo Finance.")
col3.metric("Models tested",
            f"{record['model'].nunique()}" if record is not None else "–",
            help="Each model was tested on 2020–2025 after training only "
                 "on earlier years. Settings were tuned on 2017–2019 only.")
col4.metric("Latest price data", f"{summary['last']:%b %Y}",
            help="Most recent trading day in the database.")

# --- Track record: how often the direction was right (Requirement 3) -------
if record is not None:
    st.header("Track record")
    st.markdown(
        "How often did the forecast get the direction right? Each year was "
        "predicted by a model trained **only on earlier years**. The dashed "
        "line at 50% is what a coin flip would achieve."
    )
    lines = alt.Chart(record).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("year:O", title="Test year", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("hit_rate:Q", title="Direction correct (%)",
                scale=alt.Scale(zero=False)),
        color=alt.Color("model:N", title="Model",
                        scale=alt.Scale(scheme="tableau10")),
        tooltip=[alt.Tooltip("year:O", title="Year"),
                 alt.Tooltip("model:N", title="Model"),
                 alt.Tooltip("hit_rate:Q", title="Correct (%)", format=".1f")],
    )
    # Coin-flip benchmark: 50% correct by chance
    coin_flip = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(
        strokeDash=[6, 4], color="gray").encode(y="y:Q")
    st.altair_chart(lines + coin_flip, width="stretch")

    averages = record.groupby("model")["hit_rate"].mean()
    st.caption(f"Best average over all test years: {averages.idxmax()} "
               f"with {averages.max():.1f}% correct. Details per model and "
               "stock are on the Model quality page.")

    # --- Proof chart: higher forecast, higher real return? (Requirement 3) --
    best = averages.idxmax()
    st.header("Do the forecasts hold up?")
    st.markdown(
        f"Every test month, we split the stocks into ten groups by their "
        f"{best.lower()} forecast and checked what each group **really** "
        "earned next month, compared with the average stock."
    )
    groups = forecast_groups(best)
    bars = alt.Chart(groups).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("group:O", title="Forecast group (1 = lowest forecast, "
                                 "10 = highest)",
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("actual:Q", title="Real return vs. average stock (%)"),
        # Navy where the group beat the average stock, red where it trailed
        color=alt.condition("datum.actual > 0", alt.value("#1F3A5F"),
                            alt.value("#C0504D")),
        tooltip=[alt.Tooltip("group:O", title="Group"),
                 alt.Tooltip("actual:Q", title="Real return vs. average (%)",
                             format="+.2f")],
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="gray").encode(
        y="y:Q")
    st.altair_chart(bars + zero, width="stretch")
    spread = groups["actual"].iloc[-1] - groups["actual"].iloc[0]
    st.caption(f"Test period 2020–2025, {best}. The stocks the model rated "
               f"highest beat those it rated lowest by {spread:.2f} "
               "percentage points per month on average.")

# --- Details on demand ------------------------------------------------------
st.header("Good to know")
with st.expander("What exactly does the forecast mean?"):
    st.markdown(
        """
        The models predict a stock's **relative return**: its return next
        month minus the average return of all S&P 500 stocks that month.
        Example: the stock rises 3% while the average stock rises 1%, so
        the relative return is **+2%**. A positive forecast means the model
        expects the stock to beat the average stock.
        """
    )
with st.expander("Which information do the models use?"):
    st.markdown(
        """
        Three indicators, computed from past prices only:
        - **Momentum:** the stock's return over the last six months
        - **Volatility:** how strongly the price swung in the last month
        - **Trading activity:** how much money was traded per day

        Each indicator is ranked against all other stocks that month, so
        the models compare stocks with each other rather than with history.
        """
    )
with st.expander("How were the models tested?"):
    st.markdown(
        """
        First, each model's settings were tuned on 2017–2019 only. Then,
        for every year from 2020 to 2025, the models were trained only on
        the years before it and forecast that year, month by month. The
        test years were never used for tuning, which mirrors real use: no
        model ever saw the future it predicted.
        Every model must also beat the simplest possible forecast, always
        guessing 0%.
        """
    )

# --- Footer: disclaimer and sources -----------------------------------------
st.divider()
st.caption(
    "For research and educational purposes only, not investment advice. "
    "Monthly stock returns are hard to predict; past forecast accuracy does "
    "not guarantee future results. Data: Yahoo Finance (yfinance). "
    "Group 05.01, University of St. Gallen, "
    "Fundamentals and Methods of Computer Science, HS 2026."
)
