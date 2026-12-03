"""
Home page of the Streamlit app (owner: Klara).

Designed as a compact research dashboard: the question first, the key
figures as cards, then the evidence as two charts side by side.

- Requirement 1: the problem and use case (headline and "How it works")
- Requirement 2: every figure is read live from our SQLite database
- Requirement 3: track record and forecast-group charts
- Requirement 4: ticker search that jumps to the forecast page

The other pages live in app/pages/ and appear automatically in the sidebar:
- 1_Forecast.py       (Cornelius): live forecast for one stock
- 2_Model_quality.py  (Andri):     how reliable each model is

Colours (HSG green accent) and the hidden developer menu are set for all
pages in .streamlit/config.toml.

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

# House colours: HSG green for "good", a muted red for "bad", greys for the
# rest. The same green is primaryColor in .streamlit/config.toml.
GREEN = "#00802F"
RED = "#B5523B"
INK = "#1A1F1C"
MUTED = "#6B7A72"
GRID = "#E6EBE8"
MODEL_COLOURS = [GREEN, INK, "#9DB3A6"]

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
    table written by src/compare_models.py: how often the forecast had the
    right sign (stock beats / trails the average stock). Returns None until
    the models have been tested.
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


@st.cache_data
def latest_forecast() -> dict | None:
    """
    Facts about the newest forecast in the `forecast` table (written by
    `python -m src.compare_models forecast`): the month it is for, and for
    how many stocks all three models agree on the direction.
    """
    if not table_exists("forecast"):
        return None
    fc = query("SELECT month, ticker, model, prediction FROM forecast")
    wide = fc.pivot_table(index="ticker", columns="model", values="prediction")
    # Agreement = every model's forecast has the same sign for this stock
    agree = ((wide > 0).all(axis=1) | (wide < 0).all(axis=1)).mean() * 100
    return {"month": pd.Timestamp(fc["month"].max()), "agree": agree}


# --- Look and feel -----------------------------------------------------------
# Streamlit has no built-in header bar or card styles, so a little CSS is
# added here. Inter is a clean, widely used font for data products.
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, .stMarkdown, h1, h2, h3, h4, p {{
        font-family: 'Inter', sans-serif;
    }}
    .block-container {{ padding-top: 3.5rem; max-width: 1200px; }}

    /* Top bar: wordmark left, data status right */
    .topbar {{
        display: flex; justify-content: space-between; align-items: center;
        padding-bottom: 0.9rem; margin-bottom: 2rem;
        border-bottom: 1px solid {GRID};
    }}
    .wordmark {{ display: flex; align-items: center; gap: 0.6rem;
                 font-weight: 700; font-size: 1.15rem; color: {INK}; }}
    .wordmark .mark {{ width: 14px; height: 14px; background: {GREEN};
                       border-radius: 3px; }}
    .wordmark .sub {{ font-weight: 400; color: {MUTED}; font-size: 0.85rem; }}
    .status {{ font-size: 0.8rem; color: {MUTED}; }}
    .status .dot {{ display: inline-block; width: 7px; height: 7px;
                    border-radius: 50%; background: {GREEN};
                    margin-right: 0.4rem; }}

    /* Headline block */
    .eyebrow {{ font-size: 0.75rem; letter-spacing: 0.14em;
                text-transform: uppercase; color: {GREEN}; font-weight: 600; }}
    .headline {{ font-size: 2.6rem; font-weight: 700; color: {INK};
                 line-height: 1.15; margin: 0.4rem 0 0.8rem; }}
    .lede {{ font-size: 1.05rem; color: {MUTED}; max-width: 760px;
             margin-bottom: 1.6rem; }}

    /* Section labels in small caps, like a research terminal */
    .label {{ font-size: 0.75rem; letter-spacing: 0.12em;
              text-transform: uppercase; color: {MUTED}; font-weight: 600;
              margin: 2.2rem 0 0.8rem; }}

    /* Key figures as cards */
    div[data-testid="stMetric"] {{
        background: #FFFFFF; border: 1px solid {GRID};
        border-left: 3px solid {GREEN}; border-radius: 8px;
        padding: 0.9rem 1.1rem;
    }}
    div[data-testid="stMetricLabel"] p {{
        font-size: 0.75rem; text-transform: uppercase;
        letter-spacing: 0.08em; color: {MUTED};
    }}
    div[data-testid="stMetricValue"] {{ font-size: 1.6rem; font-weight: 600;
                                       font-variant-numeric: tabular-nums; }}

    /* Step cards */
    .step {{ border: 1px solid {GRID}; border-radius: 8px; padding: 1.1rem;
             height: 100%; }}
    .step .num {{ color: {GREEN}; font-weight: 700; font-size: 0.8rem;
                  letter-spacing: 0.1em; }}
    .step .title {{ font-weight: 600; font-size: 1.05rem; color: {INK};
                    margin: 0.3rem 0; }}
    .step .text {{ color: {MUTED}; font-size: 0.92rem; }}

    .footer {{ border-top: 1px solid {GRID}; margin-top: 3rem;
               padding-top: 1rem; font-size: 0.78rem; color: {MUTED}; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def label(text: str) -> None:
    """Small upper-case section label, used instead of large headings."""
    st.markdown(f'<div class="label">{text}</div>', unsafe_allow_html=True)


def style_chart(chart: alt.Chart) -> alt.Chart:
    """Apply the house style to an Altair chart: quiet axes, light grid."""
    return (chart
            .configure_view(strokeWidth=0)
            .configure_axis(domain=False, gridColor=GRID, tickColor=GRID,
                            labelColor=MUTED, titleColor=MUTED,
                            labelFont="Inter", titleFont="Inter",
                            titleFontWeight=500)
            .configure_legend(labelColor=INK, titleColor=MUTED,
                              labelFont="Inter", titleFont="Inter",
                              orient="bottom", direction="horizontal",
                              columns=3, labelFontSize=11, labelLimit=0,
                              symbolSize=50))


# --- Database check ----------------------------------------------------------
if not DB_PATH.exists():
    st.info("Database not found. Run `python -m src.fetch_data` first.")
    st.stop()

summary = database_summary()
record = track_record()
forecast = latest_forecast()

# --- Top bar: wordmark and data status -------------------------------------
status = (f"Forecast for {forecast['month']:%B %Y}" if forecast
          else f"Prices up to {summary['last']:%d %b %Y}")
st.markdown(
    f"""
    <div class="topbar">
        <div class="wordmark"><div class="mark"></div>{APP_NAME}
            <span class="sub">· University of St. Gallen</span></div>
        <div class="status"><span class="dot"></span>{status}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Headline: the question and the use case (Requirement 1) ---------------
st.markdown(
    """
    <div class="eyebrow">Machine-learning forecasts · S&amp;P 500</div>
    <div class="headline">Will this stock beat the market next month?</div>
    <div class="lede">Large asset managers have research teams for this
    question; smaller asset managers and family offices decide on intuition.
    MonthlyEdge gives them a systematic, tested second opinion on any
    S&amp;P 500 stock, in seconds.</div>
    """,
    unsafe_allow_html=True,
)

# --- Ticker search (Requirement 4) -------------------------------------------
# Shown only once the forecast page exists, so the button never breaks
if FORECAST_PAGE.exists():
    with st.form("quick_start", border=False):
        left, right, _ = st.columns([3, 1, 2], vertical_alignment="bottom")
        ticker = left.text_input("Ticker", placeholder="e.g. AAPL, MSFT, NVDA",
                                 label_visibility="collapsed")
        submitted = right.form_submit_button(
            "Get forecast", type="primary", width="stretch")
    if submitted:
        if ticker.strip():
            st.session_state[TICKER_KEY] = ticker.strip().upper()
            st.switch_page("pages/1_Forecast.py")
        else:
            st.warning("Please enter a ticker first.")

# --- Key figures, read live from the database (Requirement 2) ---------------
label("At a glance")
cards = st.columns(4)
cards[0].metric("Stocks covered", f"{summary['stocks']}",
                help="S&P 500 members with price data in our database.")
cards[1].metric("Price history", f"{summary['first'].year}–{summary['last'].year}",
                help="Daily closing prices and volumes from Yahoo Finance.")
if record is not None:
    averages = record.groupby("model")["hit_rate"].mean()
    best = averages.idxmax()
    cards[2].metric("Direction correct", f"{averages.max():.1f}%",
                    help=f"Best model ({best}), averaged over the test years "
                         "2020–2025. A coin flip would score 50%.")
else:
    cards[2].metric("Direction correct", "–",
                    help="Appears once the models have been tested.")
if forecast is not None:
    cards[3].metric("Models agree", f"{forecast['agree']:.0f}%",
                    help="Share of stocks for which all three models forecast "
                         f"the same direction for {forecast['month']:%B %Y}.")
else:
    cards[3].metric("Latest price data", f"{summary['last']:%b %Y}",
                    help="Most recent trading day in the database.")

# --- Evidence: two charts side by side (Requirement 3) ----------------------
if record is not None:
    label("The evidence · test years 2020–2025, never seen in training")
    left, right = st.columns(2, gap="large")

    with left.container(border=True, height="stretch"):
        st.markdown("**How often was the direction right?**")
        lines = alt.Chart(record).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("hit_rate:Q", title="Correct (%)",
                    scale=alt.Scale(zero=False)),
            color=alt.Color("model:N", title=None,
                            scale=alt.Scale(range=MODEL_COLOURS)),
            tooltip=[alt.Tooltip("year:O", title="Year"),
                     alt.Tooltip("model:N", title="Model"),
                     alt.Tooltip("hit_rate:Q", title="Correct (%)",
                                 format=".1f")],
        )
        # Coin-flip benchmark: 50% correct by chance
        coin_flip = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(
            strokeDash=[5, 4], color=MUTED).encode(y="y:Q")
        st.altair_chart(style_chart((lines + coin_flip).properties(height=300)),
                        width="stretch")
        st.caption("Each year forecast by a model trained only on earlier "
                   "years. Dashed line: a coin flip (50%).")

    with right.container(border=True, height="stretch"):
        st.markdown("**Do higher forecasts really earn more?**")
        groups = forecast_groups(best)
        bars = alt.Chart(groups).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("group:O", title="Forecast group: 1 = lowest, 10 = highest",
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("actual:Q", title="Real return vs. average (%)"),
            # Green where the group beat the average stock, red where it trailed
            color=alt.condition("datum.actual > 0", alt.value(GREEN),
                                alt.value(RED)),
            tooltip=[alt.Tooltip("group:O", title="Group"),
                     alt.Tooltip("actual:Q", title="Real return vs. average (%)",
                                 format="+.2f")],
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
            color=MUTED).encode(y="y:Q")
        st.altair_chart(style_chart((bars + zero).properties(height=300)),
                        width="stretch")
        spread = groups["actual"].iloc[-1] - groups["actual"].iloc[0]
        st.caption(f"{best}: each month, stocks split into ten groups by "
                   f"forecast. Top group vs. bottom group: {spread:+.2f} "
                   "percentage points per month.")

# --- How it works: three steps (Requirements 1, 2, 5) -----------------------
label("How it works")
steps = [
    ("01", "Data", "Daily prices of all S&amp;P 500 stocks since 2004, loaded "
                   "through the yfinance API into our own SQLite database."),
    ("02", "Models", "Three indicators per stock and month feed three models "
                     "we trained ourselves, tuned on 2017–2019 only."),
    ("03", "Forecast", "For the stock you choose: will it beat the average "
                       "S&amp;P 500 stock next month, and by how much?"),
]
for column, (num, title, text) in zip(st.columns(3), steps):
    column.markdown(
        f'<div class="step"><div class="num">STEP {num}</div>'
        f'<div class="title">{title}</div><div class="text">{text}</div></div>',
        unsafe_allow_html=True,
    )

# --- Details on demand -------------------------------------------------------
label("Good to know")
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
        """
    )

# --- Footer: disclaimer and sources -----------------------------------------
st.markdown(
    """
    <div class="footer">For research and educational purposes only, not
    investment advice. Monthly stock returns are hard to predict; past
    forecast accuracy does not guarantee future results.<br>
    Data: Yahoo Finance (yfinance). Group 05.01 · University of St. Gallen ·
    Fundamentals and Methods of Computer Science · HS 2026</div>
    """,
    unsafe_allow_html=True,
)
