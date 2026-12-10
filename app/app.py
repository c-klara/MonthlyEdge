# AI use: This file was written with the support of Claude (Anthropic),
# which helped generate code and explain concepts we did not yet know.
# All AI-generated code was reviewed, tested and adapted by our team.

"""
Home page of the Streamlit app (owner: Klara).

Designed as a dark research terminal: a live ticker tape with this month's
forecasts, the headline and ticker search, three key figures, the forecast
map, then the out-of-sample scorecard, the drivers and two evidence charts.
Every number is computed live from the database, with the same formulas as
src/compare_models.py, so the page always matches the latest model run.

- Requirement 1: the problem and use case (hero and "Methodology")
- Requirement 2: every figure is read live from our SQLite database
- Requirement 3: ticker tape, forecast map, scorecard and charts
- Requirement 4: ticker search that jumps to the forecast page

The other pages live in app/pages/ and appear automatically in the sidebar:
- 1_Forecast.py       (Cornelius): the forecast for one stock
- 2_Model_quality.py  (Andri):     how reliable each model is

The dark theme with the green accent and the hidden developer menu are set
for all pages in .streamlit/config.toml.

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

from src.compare_models import ensure_results, missing_steps  # noqa: E402
from src.config import DB_PATH  # noqa: E402

# =============================================================================
# EDITABLE SETTINGS: texts, names and colours of the home page.
# Change them here; nothing else in this file needs to be touched.
# (Plain text; write "&amp;" for "&" inside the texts.)
# =============================================================================
APP_NAME = "MonthlyEdge"

# Hero at the top of the page
HERO_EYEBROW = "Quantitative research · S&amp;P 500"
HERO_HEADLINE = "Stock forecasts that"
HERO_HEADLINE_ACCENT = "show their own track record."   # shown in green italics
HERO_SENTENCE = ("Three models we trained ourselves forecast how each S&amp;P 500 "
                 "stock will do against the average stock next month, and show "
                 "how often they were right. Built for asset managers without "
                 "a quantitative research team.")

# Section titles (numbered 01-04 on the page)
SECTION_MAP = "Forecast map"          # the month is added automatically
SECTION_RECORD = "Track record, 2020–2025"
SECTION_METHOD = "Methodology"
SECTION_NOTES = "Notes"

# Footer credits
TEAM = "Jakob · Raphael · Cornelius · Andri · Klara"
COURSE = "Group 05.01 · Fundamentals and Methods of Computer Science"
UNIVERSITY = "University of St.Gallen (HSG) · Autumn 2026"
# =============================================================================

# The forecast page reads the ticker from this session key, so a ticker
# typed on the home page is already filled in there (agreed with Cornelius)
TICKER_KEY = "ticker"
FORECAST_PAGE = Path(__file__).parent / "pages" / "1_Forecast.py"

# House colours: HSG green on warm concrete greys. HSG_GREEN is primaryColor in
# .streamlit/config.toml.
HSG_GREEN = "#00802F"   # the university's green: buttons and the logo slash
GREEN = "#5DB07E"       # muted green for positive numbers and lines on dark
RED = "#D0584F"
AMBER = "#E3A24A"       # kept for the terminal read-out only
TEXT = "#ECEEEC"
MUTED = "#8C928F"
PANEL = "#181B1A"       # warm concrete grey, a nod to the HSG campus buildings
LINE = "#2A2F2D"
MODEL_COLOURS = [GREEN, "#C9CFCB", "#5F6B65"]

# Well-known stocks shown first in the ticker tape (if they are in the data)
TAPE_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
                "JPM", "V", "UNH", "XOM", "JNJ", "PG", "MA", "HD", "COST",
                "NFLX", "KO", "PEP", "DIS", "NKE", "MCD", "BAC", "ORCL"]

# Logo: lowercase wordmark "monthly/edge" with the green slash, and the
# icon "m/" (top bar and browser tab). Sources in assets/logo_lowercase.svg.
LOGO_SVG = f"""
<svg width="28" height="28" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
  <rect x="1" y="1" width="62" height="62" rx="10" fill="{PANEL}" stroke="{LINE}" stroke-width="2"/>
  <text x="32" y="44" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif"
        font-weight="700" font-size="34" letter-spacing="-2" fill="{TEXT}">m<tspan fill="{GREEN}">/</tspan></text>
</svg>
"""
WORDMARK = f'monthly<span style="color:{GREEN}">/</span>edge'
FAVICON = Path(__file__).resolve().parent.parent / "assets" / "icon_monthlyedge.png"

st.set_page_config(page_title=APP_NAME,
                   page_icon=str(FAVICON) if FAVICON.exists() else ":material/trending_up:",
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
    The newest forecast from the `forecast` table (written by
    `python -m src.compare_models forecast`): the month it is for, the
    share of stocks on which all three models agree, and per stock the
    average forecast of the three models for the ticker tape.
    """
    if not table_exists("forecast"):
        return None
    fc = query("SELECT month, ticker, model, prediction FROM forecast")
    wide = fc.pivot_table(index="ticker", columns="model", values="prediction")
    # Agreement = every model's forecast has the same sign for this stock
    agree = ((wide > 0).all(axis=1) | (wide < 0).all(axis=1)).mean() * 100
    # Tape: well-known names first, then fill up with the rest of the list
    average = wide.mean(axis=1) * 100
    known = [t for t in TAPE_TICKERS if t in average.index]
    others = [t for t in average.index if t not in known]
    tape = average.loc[(known + others)[:24]]
    # Per stock: average forecast and how many models share its direction
    same_sign = wide.gt(0).sum(axis=1).where(average > 0, wide.lt(0).sum(axis=1))
    stocks = pd.DataFrame({"forecast": average, "votes": same_sign,
                           "models": wide.shape[1]}).rename_axis("ticker")
    return {"month": pd.Timestamp(fc["month"].max()), "agree": agree,
            "tape": tape, "stocks": stocks.reset_index()}


@st.cache_data
def scorecard() -> tuple[pd.DataFrame, float] | None:
    """
    Out-of-sample scorecard per model from the `predictions` table, with the
    same formulas as src/compare_models.py (print_summary):
    - hit rate: share of forecasts with the right sign
    - monthly correlation between forecast and actual result, and its
      t-statistic (above about 2 = unlikely to be luck)
    - R² against always guessing 0%, and the mean absolute error
    Also returns how often "always up" would have been right, as a benchmark.
    """
    if not table_exists("predictions"):
        return None
    preds = query("SELECT month, model, prediction, actual FROM predictions")
    rows = []
    for model, part in preds.groupby("model"):
        # Correlation across stocks within each month, then averaged over months
        corr = part.groupby("month").apply(
            lambda g: g["prediction"].corr(g["actual"]))
        error = part["actual"] - part["prediction"]
        rows.append({
            "model": model,
            "forecasts": len(part),
            "hit": ((part["prediction"] > 0) == (part["actual"] > 0)).mean() * 100,
            "corr": corr.mean(),
            "t": corr.mean() / (corr.std() / len(corr) ** 0.5),
            "r2": 1 - (error ** 2).sum() / (part["actual"] ** 2).sum(),
            "mae": error.abs().mean() * 100,
        })
    table = pd.DataFrame(rows).sort_values("hit", ascending=False)
    one_model = preds[preds["model"] == table["model"].iloc[0]]
    always_up = (one_model["actual"] > 0).mean() * 100
    return table.reset_index(drop=True), always_up


@st.cache_data
def drivers(model: str) -> pd.DataFrame | None:
    """
    Feature importance of one model from the `feature_importance` table:
    the drop in R² when an indicator is shuffled (written by compare_models).
    """
    if not table_exists("feature_importance"):
        return None
    table = query(f"SELECT feature, importance FROM feature_importance "
                  f"WHERE model = '{model}'")
    names = {"mom_6m": "Momentum", "vol_1m": "Volatility",
             "volume_1m": "Trading activity"}
    table["feature"] = table["feature"].map(names).fillna(table["feature"])
    return table.sort_values("importance", ascending=False)


# --- Look and feel -----------------------------------------------------------
# Streamlit has no built-in header bar, ticker tape or panel styles, so a
# little CSS is added here. Fonts: EB Garamond (classic serif) for headlines,
# Hanken Grotesk for text, Geist Mono for numbers and data.
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@700&family=EB+Garamond:ital,wght@0,400;0,500;1,400;1,500&family=Hanken+Grotesk:wght@400;500;600&family=Geist+Mono:wght@400;500;600&display=swap');
    html, body, .stMarkdown, p, li, label {{
        font-family: 'Hanken Grotesk', 'Helvetica Neue', Arial, sans-serif;
    }}
    .block-container {{ padding-top: 3.2rem; max-width: 1240px; }}
    .mono {{ font-family: 'Geist Mono', 'IBM Plex Mono', monospace; }}

    /* Top bar: logo and wordmark left, terminal status right */
    .topbar {{
        display: flex; justify-content: space-between; align-items: center;
        padding-bottom: 0.8rem; border-bottom: 1px solid {LINE};
    }}
    .wordmark {{ display: flex; align-items: center; gap: 0.7rem;
                 font-family: 'Inter', sans-serif; font-weight: 700;
                 font-size: 1.2rem; color: {TEXT}; letter-spacing: 0.02em; }}
    .wordmark .wm {{ font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif;
                     font-weight: 700; font-size: 1.35rem; letter-spacing: -0.04em; }}
    .wordmark .sub {{ font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-weight: 400;
                      color: {MUTED}; font-size: 0.72rem;
                      letter-spacing: 0.08em; }}
    .status {{ font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-size: 0.72rem;
               color: {MUTED}; letter-spacing: 0.06em; }}
    .status b {{ color: {AMBER}; font-weight: 500; }}
    .status .dot {{ display: inline-block; width: 7px; height: 7px;
                    border-radius: 50%; background: {GREEN};
                    box-shadow: 0 0 8px {GREEN}; margin: 0 0.35rem 0 1rem; }}

    /* Ticker tape: this month's forecasts scrolling past */
    .tape {{ overflow: hidden; white-space: nowrap; border-bottom: 1px solid {LINE};
             padding: 0.55rem 0; margin-bottom: 2.4rem;
             font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-size: 0.8rem; }}
    .tape-inner {{ display: inline-block; animation: scroll 70s linear infinite; }}
    .tape-item {{ margin-right: 2.2rem; color: {TEXT}; }}
    .tape-item .up {{ color: {GREEN}; }}
    .tape-item .down {{ color: {RED}; }}
    .tape-tag {{ color: {AMBER}; margin-right: 2.2rem; }}
    @keyframes scroll {{ from {{ transform: translateX(0); }}
                        to {{ transform: translateX(-50%); }} }}

    /* Headline block */
    .eyebrow {{ font-size: 0.85rem; color: {MUTED}; }}
    .headline {{ font-family: 'EB Garamond', Garamond, Georgia, serif; font-size: 2.9rem;
                 font-weight: 500; color: {TEXT}; line-height: 1.1;
                 letter-spacing: -0.01em; margin: 0.5rem 0 0.9rem; }}
    .headline .accent {{ color: {GREEN}; font-style: italic; }}
    .lede {{ font-size: 1.02rem; color: {MUTED}; max-width: 780px;
             margin-bottom: 1.6rem; line-height: 1.6; }}

    /* Section labels: Swiss numbering with a thin rule, e.g. "01 / FORECAST MAP" */
    .label {{ font-family: 'EB Garamond', Garamond, Georgia, serif; font-size: 1.75rem;
              font-weight: 500; color: {TEXT}; margin: 2.8rem 0 1rem;
              padding-top: 0.9rem; border-top: 1px solid {LINE}; }}
    .label .key {{ font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-size: 0.75rem;
                   color: {MUTED}; margin-right: 0.9rem; vertical-align: 0.35em; }}

    /* Key figures as terminal panels */
    div[data-testid="stMetric"] {{
        background: {PANEL}; border: 1px solid {LINE};
        border-top: 2px solid {GREEN}; border-radius: 0;
        padding: 0.9rem 1.1rem;
    }}
    div[data-testid="stMetricLabel"] p {{
        font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-size: 0.7rem;
        text-transform: uppercase; letter-spacing: 0.1em; color: {MUTED};
    }}
    div[data-testid="stMetricValue"] {{
        font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-size: 1.7rem;
        font-weight: 500; color: {TEXT};
    }}

    /* Chart panels and their titles */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: {PANEL}; border-color: {LINE} !important;
        border-radius: 0 !important;
    }}
    .panel-title {{ font-size: 0.95rem; font-weight: 600;
                    letter-spacing: 0; color: {TEXT};
                    margin-bottom: 0.3rem; }}
    .panel-title span {{ color: {MUTED}; font-weight: 400; }}

    /* Step panels */
    .step {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 0;
             padding: 1.1rem; height: 100%; }}
    .step .num {{ font-family: 'Geist Mono', 'IBM Plex Mono', monospace; color: {GREEN};
                  font-size: 0.75rem; letter-spacing: 0.12em; }}
    .step .title {{ font-family: 'EB Garamond', Garamond, Georgia, serif; font-weight: 500;
                    font-size: 1.1rem; color: {TEXT}; margin: 0.3rem 0; }}
    .step .text {{ color: {MUTED}; font-size: 0.9rem; line-height: 1.55; }}

    /* Hero: just the headline and one sentence, directly on the page background */
    .hero {{ position: relative; display: flex; gap: 3rem; align-items: stretch;
             padding: 2.6rem 0 2rem; margin-bottom: 0.6rem; }}
    /* St. Gallen's coordinates, set vertically along the right edge */
    .coords {{ position: absolute; right: 0.9rem; top: 50%; z-index: 1;
               transform: translateY(-50%) rotate(180deg); writing-mode: vertical-rl;
               font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-size: 0.62rem;
               letter-spacing: 0.2em; color: rgba(236,238,236,0.45); }}
    .hero-left {{ flex: 1; position: relative; z-index: 1; }}
    /* Key figures: large serif numbers, no boxes */
    .figures {{ display: flex; gap: 3rem; margin: 2.2rem 0 0.4rem; }}
    .fig {{ flex: 1; border-top: 1px solid {LINE}; padding-top: 0.9rem; }}
    .fig .num {{ font-family: 'EB Garamond', Garamond, Georgia, serif; font-size: 3rem;
                 font-weight: 500; color: {TEXT}; line-height: 1; }}
    .fig .cap {{ color: {MUTED}; font-size: 0.9rem; margin-top: 0.5rem;
                 line-height: 1.45; max-width: 260px; }}
    .hero .lede {{ margin-bottom: 0; color: {MUTED}; max-width: 920px; }}
    .hero .headline {{ font-size: 3.3rem; line-height: 1.08; }}
    .term {{ flex: 1; position: relative; z-index: 1; background: rgba(0,0,0,0.28);
             padding: 1.1rem 1.2rem;
             font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-size: 0.78rem; }}
    .term .head {{ color: {TEXT}; letter-spacing: 0.1em; margin-bottom: 0.6rem;
                   display: flex; justify-content: space-between; }}
    .term .head .live {{ color: {GREEN}; animation: blink 1.6s step-end infinite; }}
    @keyframes blink {{ 50% {{ opacity: 0.25; }} }}
    .term .row {{ display: flex; align-items: baseline; gap: 0.5rem;
                  padding: 0.32rem 0; color: {MUTED}; }}
    .term .row .fill {{ flex: 1; border-bottom: 1px solid rgba(236,238,236,0.12); }}
    .term .row b {{ color: {TEXT}; font-weight: 500; }}
    .term .row b.g {{ color: {GREEN}; }}

    /* Highest / lowest forecasts list */
    .movers {{ font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-size: 0.8rem; }}
    .movers .h {{ color: {MUTED}; letter-spacing: 0.1em; font-size: 0.7rem;
                  margin: 0.2rem 0 0.4rem; }}
    .movers .r {{ display: flex; justify-content: space-between;
                  padding: 0.34rem 0; border-bottom: 1px solid {LINE}; color: {TEXT}; }}
    .movers .up {{ color: {GREEN}; }}
    .movers .down {{ color: {RED}; }}
    .movers .v {{ color: {MUTED}; font-size: 0.7rem; margin-left: 0.6rem; }}

    .footer {{ display: flex; gap: 3rem; border-top: 1px solid {LINE};
               margin-top: 3.5rem; padding-top: 1.4rem; font-size: 0.8rem;
               color: {MUTED}; line-height: 1.65; }}
    .footer .fcol {{ flex: 1; }}
    .footer .fh {{ font-family: 'Geist Mono', 'IBM Plex Mono', monospace; font-size: 0.68rem;
                   letter-spacing: 0.1em; text-transform: uppercase;
                   color: {TEXT}; margin-bottom: 0.4rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def label(key: str, text: str) -> None:
    """Section title with a small number, e.g. 01 Forecast map."""
    st.markdown(f'<div class="label"><span class="key">{key}</span>{text}</div>',
                unsafe_allow_html=True)


def panel_title(title: str, note: str) -> None:
    """Monospace title at the top of a chart panel, with a grey note."""
    st.markdown(f'<div class="panel-title">{title} <span>· {note}</span></div>',
                unsafe_allow_html=True)


def style_chart(chart: alt.Chart) -> alt.Chart:
    """Apply the dark house style to an Altair chart: quiet axes, faint grid."""
    return (chart
            .configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(domain=False, gridColor=LINE, tickColor=LINE,
                            labelColor=MUTED, titleColor=MUTED,
                            labelFont="Geist Mono, IBM Plex Mono, monospace", titleFont="Geist Mono, IBM Plex Mono, monospace",
                            titleFontWeight=400, labelFontSize=11)
            .configure_legend(labelColor=TEXT, labelFont="Geist Mono, IBM Plex Mono, monospace",
                              orient="bottom", direction="horizontal",
                              columns=3, labelFontSize=11, labelLimit=0,
                              symbolSize=50))


# --- Database check ----------------------------------------------------------
if not DB_PATH.exists():
    st.info("Database not found. Run `python -m src.fetch_data` first.")
    st.stop()

# Train the three models automatically if their results are missing or outdated
if missing_steps():
    with st.spinner("Preparing the forecasts of all three models. "
                    "The first time, this takes a few minutes ..."):
        ensure_results()
    st.cache_data.clear()

summary = database_summary()
record = track_record()
forecast = latest_forecast()

# --- Top bar: logo, wordmark and terminal status -----------------------------
fc_text = f"FCST <b>{forecast['month']:%b %Y}</b>".upper() if forecast else ""
st.markdown(
    f"""
    <div class="topbar">
        <div class="wordmark">{LOGO_SVG}<span class="wm">{WORDMARK}</span></div>
        <div class="status">S&amp;P 500 · {summary['stocks']} STOCKS · {fc_text}
            <span class="dot"></span>DATA AS OF {summary['last'].strftime('%d %b %Y').upper()}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Ticker tape: this month's forecasts, average of the three models -------
if forecast is not None:
    items = "".join(
        f'<span class="tape-item">{ticker} '
        f'<span class="{"up" if value > 0 else "down"}">'
        f'{"▲" if value > 0 else "▼"} {value:+.2f}%</span></span>'
        for ticker, value in forecast["tape"].items()
    )
    tag = f'<span class="tape-tag">FCST {forecast["month"]:%b %Y} VS AVG S&amp;P 500 STOCK</span>'.upper()
    # The content is repeated once so the scrolling loop has no gap
    st.markdown(f'<div class="tape"><div class="tape-inner">{tag}{items}{tag}{items}'
                f'</div></div>', unsafe_allow_html=True)
else:
    st.markdown('<div style="margin-bottom:2.4rem"></div>', unsafe_allow_html=True)

# --- Key results, used in the figures row below the hero -------------------
score = scorecard()
if record is not None and score is not None:
    card, always_up = score
    best = card["model"].iloc[0]          # highest share of directions correct
    best_row = card.iloc[0]
    weak = card[card["t"] < 2]            # models not better than chance
    groups = forecast_groups(best)

# --- Hero: what MonthlyEdge does and for whom (Requirement 1) ---------------
# Kept deliberately quiet; detail builds up section by section further down.
st.markdown(
    f"""
    <div class="hero">
      <div class="hero-left">
        <div class="eyebrow">{HERO_EYEBROW}</div>
        <div class="headline">{HERO_HEADLINE}
        <span class="accent">{HERO_HEADLINE_ACCENT}</span></div>
        <div class="lede">{HERO_SENTENCE}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Ticker search (Requirement 4) -------------------------------------------
# Shown only once the forecast page exists, so the button never breaks
if FORECAST_PAGE.exists():
    with st.form("quick_start", border=False):
        left, right, _ = st.columns([3, 1, 2], vertical_alignment="bottom")
        ticker = left.text_input("Ticker", placeholder="Enter ticker, e.g. NVDA",
                                 label_visibility="collapsed")
        submitted = right.form_submit_button(
            "Get forecast  →", type="primary", width="stretch")
    if submitted:
        if ticker.strip():
            st.session_state[TICKER_KEY] = ticker.strip().upper()
            st.switch_page("pages/1_Forecast.py")
        else:
            st.warning("Please enter a ticker first.")

# --- Three key figures, read live from the database (Requirement 2) --------
figures = [(f"{summary['stocks']}", "S&amp;P 500 stocks with daily prices "
            f"since {summary['first'].year}, stored in our own database")]
if record is not None and score is not None:
    weak_text = "; ".join(f"{m.lower()} (t = {t:.2f}) is not"
                          for m, t in zip(weak["model"], weak["t"]))
    figures += [(f"{best_row['hit']:.1f}%", "of monthly directions called "
                 f"correctly out of sample ({best.lower()}, 2020–2025), "
                 "against 50% by chance"),
                (f"t = {best_row['t']:.2f}", "the forecasts are significantly "
                 "linked to what really happened"
                 + (f"; {weak_text}" if weak_text else ""))]
st.markdown(
    '<div class="figures">' + "".join(
        f'<div class="fig"><div class="num">{num}</div><div class="cap">{cap}</div></div>'
        for num, cap in figures) + "</div>",
    unsafe_allow_html=True,
)

# --- Forecast map: every stock at a glance (Requirements 2, 3) ---------------
if forecast is not None:
    month_name = f"{forecast['month']:%B %Y}"
    label("01", f"{SECTION_MAP}, {month_name}")
    stocks = forecast["stocks"].sort_values("ticker").reset_index(drop=True)
    # Lay the stocks out alphabetically on a grid, 25 per row
    columns_per_row = 25
    stocks["col"] = stocks.index % columns_per_row
    stocks["row"] = stocks.index // columns_per_row
    stocks["pct"] = stocks["forecast"]
    limit = stocks["pct"].abs().quantile(0.95)
    n_rows = int(stocks["row"].max()) + 1

    map_col, list_col = st.columns([3, 1.15], gap="medium")
    with map_col.container(border=True, height="stretch"):
        panel_title("All stocks", "green = expected to beat the average stock")
        base = alt.Chart(stocks).encode(
            x=alt.X("col:O", axis=None), y=alt.Y("row:O", axis=None))
        tiles = base.mark_rect(cornerRadius=2, stroke="#0A0E0C",
                               strokeWidth=2).encode(
            color=alt.Color("pct:Q", legend=None,
                            scale=alt.Scale(domain=[-limit, 0, limit],
                                            range=[RED, "#16201B", GREEN],
                                            interpolate="rgb", clamp=True)),
            tooltip=[alt.Tooltip("ticker:N", title="Stock"),
                     alt.Tooltip("pct:Q", title="Forecast vs. average (%)",
                                 format="+.2f"),
                     alt.Tooltip("votes:Q", title="Models agreeing")],
        )
        names = base.mark_text(font="Geist Mono, IBM Plex Mono, monospace", fontSize=7,
                               color=TEXT).encode(text="ticker:N")
        st.altair_chart(style_chart((tiles + names).properties(height=n_rows * 24)),
                        width="stretch")
        st.caption("Hover over a tile for the exact forecast. Each tile is one "
                   "stock, sorted alphabetically.")

    with list_col.container(border=True, height="stretch"):
        panel_title("Strongest signals", "this month")

        def mover_rows(frame: pd.DataFrame) -> str:
            """HTML lines for the list: ticker, forecast, model votes."""
            return "".join(
                f'<div class="r"><span>{r.ticker}</span><span>'
                f'<span class="{"up" if r.pct > 0 else "down"}">{r.pct:+.2f}%</span>'
                f'<span class="v">{r.votes}/{r.models}</span></span></div>'
                for r in frame.itertuples())

        top = stocks.nlargest(6, "pct")
        bottom = stocks.nsmallest(6, "pct")
        st.markdown(
            f'<div class="movers"><div class="h">▲ HIGHEST FORECAST</div>'
            f'{mover_rows(top)}<div class="h" style="margin-top:1rem">▼ LOWEST '
            f'FORECAST</div>{mover_rows(bottom)}</div>',
            unsafe_allow_html=True)
        st.caption("x/3 = how many models agree on the direction. "
                   "A forecast, not a recommendation.")

# --- Evidence: two charts side by side (Requirement 3) ----------------------
if record is not None and score is not None:
    label("02", SECTION_RECORD)

    # Scorecard of all models against the benchmark, plus what drives them
    table_col, drivers_col = st.columns([1.6, 1], gap="medium")
    with table_col.container(border=True, height="stretch"):
        panel_title("Out-of-sample scorecard",
                    f"{int(card['forecasts'].iloc[0]):,} forecasts per model, "
                    "never seen in training")
        shown = pd.DataFrame({
            "Model": card["model"],
            "Direction correct": card["hit"].map("{:.1f}%".format),
            "Correlation (t)": [f"{c:.3f} ({t:.2f})"
                                for c, t in zip(card["corr"], card["t"])],
            "R² vs 0%": card["r2"].map("{:.4f}".format),
            "MAE": card["mae"].map("{:.2f}%".format),
        })
        benchmark = pd.DataFrame([{"Model": "Always 0% (benchmark)",
                                   "Direction correct": "–",
                                   "Correlation (t)": "–", "R² vs 0%": "0",
                                   "MAE": "–"}])
        st.dataframe(pd.concat([shown, benchmark], ignore_index=True),
                     hide_index=True, width="stretch")
        st.caption("Above 50% and t above 2: better than chance. Always "
                   f"guessing “up” would have scored {always_up:.1f}%.")

    importance = drivers(best)
    with drivers_col.container(border=True, height="stretch"):
        panel_title("What drives the forecasts", best.lower())
        if importance is None:
            st.caption("Not available yet.")
        else:
            bars = alt.Chart(importance).mark_bar(color=GREEN).encode(
                x=alt.X("importance:Q", title="Drop in R² when shuffled"),
                y=alt.Y("feature:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=200)),
                tooltip=[alt.Tooltip("feature:N", title="Indicator"),
                         alt.Tooltip("importance:Q", format=".4f")],
            )
            st.altair_chart(style_chart(bars.properties(height=180)),
                            width="stretch")
            st.caption("The order matters, not the size.")

    left, right = st.columns(2, gap="medium")

    with left.container(border=True, height="stretch"):
        panel_title("Hit rate by year", "direction correct, %")
        lines = alt.Chart(record).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("hit_rate:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color("model:N", title=None,
                            scale=alt.Scale(range=MODEL_COLOURS)),
            tooltip=[alt.Tooltip("year:O", title="Year"),
                     alt.Tooltip("model:N", title="Model"),
                     alt.Tooltip("hit_rate:Q", title="Correct (%)",
                                 format=".1f")],
        )
        # Coin-flip benchmark: 50% correct by chance
        coin_flip = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(
            strokeDash=[4, 4], color=MUTED).encode(y="y:Q")
        st.altair_chart(style_chart((lines + coin_flip).properties(height=290)),
                        width="stretch")
        st.caption("Each year forecast by a model trained only on earlier "
                   "years. Dashed line: a coin flip (50%).")

    with right.container(border=True, height="stretch"):
        panel_title("Forecast groups", f"{best}, real return vs. average, %")
        bars = alt.Chart(groups).mark_bar(cornerRadiusEnd=2).encode(
            x=alt.X("group:O", title="Group 1 = lowest forecast · 10 = highest",
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("actual:Q", title=None),
            # Green where the group beat the average stock, red where it trailed
            color=alt.condition("datum.actual > 0", alt.value(GREEN),
                                alt.value(RED)),
            tooltip=[alt.Tooltip("group:O", title="Group"),
                     alt.Tooltip("actual:Q", title="Real return vs. average (%)",
                                 format="+.2f")],
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
            color=MUTED).encode(y="y:Q")
        st.altair_chart(style_chart((bars + zero).properties(height=290)),
                        width="stretch")
        spread = groups["actual"].iloc[-1] - groups["actual"].iloc[0]
        st.caption("Each month, stocks split into ten groups by forecast. "
                   f"Top group vs. bottom group: {spread:+.2f} percentage "
                   "points per month.")

# --- Methodology: three steps (Requirements 1, 2, 5) ----------------------
label("03", SECTION_METHOD)
steps = [
    ("01 / DATA", "Market data", "Daily prices and volumes of all S&amp;P 500 "
     "stocks since 2004, loaded through the yfinance API into our own SQLite "
     "database."),
    ("02 / MODELS", "Three in-house models", "Momentum, volatility and trading "
     "activity feed a linear regression, a random forest and gradient "
     "boosting, tuned on 2017–2019 only."),
    ("03 / TEST", "Out-of-sample record", "Every year from 2020 to 2025 is "
     "forecast by models trained only on earlier years, and compared with "
     "always guessing 0%."),
]
for column, (num, title, text) in zip(st.columns(3), steps):
    column.markdown(
        f'<div class="step"><div class="num">{num}</div>'
        f'<div class="title">{title}</div><div class="text">{text}</div></div>',
        unsafe_allow_html=True,
    )

# --- Details on demand -------------------------------------------------------
label("04", SECTION_NOTES)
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
        - **Momentum:** the stock's return over six months, leaving out
          the most recent month
        - **Volatility:** how strongly the price swung in the last month
        - **Trading activity:** how much money was traded per day in the
          last month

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

# --- Footer: method, team and disclaimer -----------------------------------
st.markdown(
    f"""
    <div class="footer">
      <div class="fcol"><div class="fh">Data and method</div>
        Daily prices from Yahoo Finance (yfinance), stored in SQLite.
        Three models trained in-house, tuned on 2017–2019 and tested on
        2020–2025. Data as of {summary['last']:%d %B %Y}.</div>
      <div class="fcol"><div class="fh">Built by</div>
        {TEAM}<br>{COURSE}<br>{UNIVERSITY}</div>
      <div class="fcol"><div class="fh">Disclaimer</div>
        For research and educational purposes only, not investment advice.
        Past forecast accuracy does not guarantee future results.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
