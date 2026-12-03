"""
Home page of the Streamlit app (owner: Klara).

Designed as a dark research terminal: a live ticker tape with this month's
forecasts, the question and ticker search, key figures as panels, then the
evidence as two charts side by side.

- Requirement 1: the problem and use case (headline and "How it works")
- Requirement 2: every figure is read live from our SQLite database
- Requirement 3: ticker tape, track record and forecast-group charts
- Requirement 4: ticker search that jumps to the forecast page

The other pages live in app/pages/ and appear automatically in the sidebar:
- 1_Forecast.py       (Cornelius): live forecast for one stock
- 2_Model_quality.py  (Andri):     how reliable each model is

The dark theme with the green accent and the hidden developer menu are set
for all pages in .streamlit/config.toml.

Run from the project root:  streamlit run app/app.py
"""

import sqlite3
import sys
from datetime import datetime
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

# House colours: HSG green on warm concrete greys. HSG_GREEN is primaryColor in
# .streamlit/config.toml.
HSG_GREEN = "#00802F"   # the university's green: buttons, logo, large fills
GREEN = "#2FA35A"       # a lighter tint of HSG green for text and lines on dark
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
FAVICON = Path(__file__).resolve().parent.parent / "assets" / "favicon.png"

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


# --- Look and feel -----------------------------------------------------------
# Streamlit has no built-in header bar, ticker tape or panel styles, so a
# little CSS is added here. Fonts: Newsreader (academic serif) for headlines,
# Inter Tight (Swiss-style grotesque) for text, IBM Plex Mono for data.
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@700&family=Inter+Tight:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,500;1,6..72,500&display=swap');
    html, body, .stMarkdown, p, li, label {{
        font-family: 'Inter Tight', 'Helvetica Neue', Arial, sans-serif;
    }}
    .block-container {{ padding-top: 3.2rem; max-width: 1240px; }}
    .mono {{ font-family: 'IBM Plex Mono', monospace; }}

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
    .wordmark .sub {{ font-family: 'IBM Plex Mono', monospace; font-weight: 400;
                      color: {MUTED}; font-size: 0.72rem;
                      letter-spacing: 0.08em; }}
    .status {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
               color: {MUTED}; letter-spacing: 0.06em; }}
    .status b {{ color: {AMBER}; font-weight: 500; }}
    .status .dot {{ display: inline-block; width: 7px; height: 7px;
                    border-radius: 50%; background: {GREEN};
                    box-shadow: 0 0 8px {GREEN}; margin: 0 0.35rem 0 1rem; }}

    /* Ticker tape: this month's forecasts scrolling past */
    .tape {{ overflow: hidden; white-space: nowrap; border-bottom: 1px solid {LINE};
             padding: 0.55rem 0; margin-bottom: 2.4rem;
             font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; }}
    .tape-inner {{ display: inline-block; animation: scroll 70s linear infinite; }}
    .tape-item {{ margin-right: 2.2rem; color: {TEXT}; }}
    .tape-item .up {{ color: {GREEN}; }}
    .tape-item .down {{ color: {RED}; }}
    .tape-tag {{ color: {AMBER}; margin-right: 2.2rem; }}
    @keyframes scroll {{ from {{ transform: translateX(0); }}
                        to {{ transform: translateX(-50%); }} }}

    /* Headline block */
    .eyebrow {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem;
                letter-spacing: 0.16em; text-transform: uppercase;
                color: {GREEN}; }}
    .headline {{ font-family: 'Newsreader', Georgia, serif; font-size: 2.9rem;
                 font-weight: 500; color: {TEXT}; line-height: 1.1;
                 letter-spacing: -0.01em; margin: 0.5rem 0 0.9rem; }}
    .headline .accent {{ color: {GREEN}; font-style: italic; }}
    .lede {{ font-size: 1.02rem; color: {MUTED}; max-width: 780px;
             margin-bottom: 1.6rem; line-height: 1.6; }}

    /* Section labels: Swiss numbering with a thin rule, e.g. "01 / FORECAST MAP" */
    .label {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem;
              letter-spacing: 0.12em; text-transform: uppercase; color: {TEXT};
              margin: 2.6rem 0 0.9rem; padding-top: 0.6rem;
              border-top: 1px solid {LINE}; }}
    .label .key {{ color: {GREEN}; margin-right: 0.5rem; }}

    /* Key figures as terminal panels */
    div[data-testid="stMetric"] {{
        background: {PANEL}; border: 1px solid {LINE};
        border-top: 2px solid {GREEN}; border-radius: 4px;
        padding: 0.9rem 1.1rem;
    }}
    div[data-testid="stMetricLabel"] p {{
        font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
        text-transform: uppercase; letter-spacing: 0.1em; color: {MUTED};
    }}
    div[data-testid="stMetricValue"] {{
        font-family: 'IBM Plex Mono', monospace; font-size: 1.7rem;
        font-weight: 500; color: {TEXT};
    }}

    /* Chart panels and their titles */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: {PANEL}; border-color: {LINE} !important;
        border-radius: 4px;
    }}
    .panel-title {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem;
                    letter-spacing: 0.06em; color: {TEXT};
                    text-transform: uppercase; }}
    .panel-title span {{ color: {MUTED}; }}

    /* Step panels */
    .step {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 4px;
             padding: 1.1rem; height: 100%; }}
    .step .num {{ font-family: 'IBM Plex Mono', monospace; color: {GREEN};
                  font-size: 0.75rem; letter-spacing: 0.12em; }}
    .step .title {{ font-family: 'Newsreader', Georgia, serif; font-weight: 500;
                    font-size: 1.1rem; color: {TEXT}; margin: 0.3rem 0; }}
    .step .text {{ color: {MUTED}; font-size: 0.9rem; line-height: 1.55; }}

    /* Hero: headline left, terminal read-out right, on concrete with a 12-column grid */
    .hero {{ position: relative; overflow: hidden; display: flex; gap: 2.5rem;
             align-items: stretch; border: 1px solid {LINE}; border-radius: 6px;
             padding: 2.4rem 3.2rem 2.4rem 2.2rem; margin-bottom: 1.4rem;
             border-left: 4px solid {HSG_GREEN};
             background:
               url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='3'/><feColorMatrix values='0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 0.05 0'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>"),
               linear-gradient(90deg, {LINE} 1px, transparent 1px) 0 0 / calc(100% / 12) 100%,
               #141716; }}
    /* St. Gallen's coordinates, set vertically along the right edge */
    .coords {{ position: absolute; right: 0.55rem; top: 50%; z-index: 1;
               transform: translateY(-50%) rotate(180deg); writing-mode: vertical-rl;
               font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem;
               letter-spacing: 0.2em; color: {MUTED}; }}
    .hero-left {{ flex: 1.6; position: relative; z-index: 1; }}
    .hero .lede {{ margin-bottom: 0; }}
    .hero .headline {{ font-size: 2.45rem; }}
    .term {{ flex: 1; position: relative; z-index: 1; background: rgba(17,19,18,0.92);
             border: 1px solid {LINE}; border-radius: 4px; padding: 1rem 1.1rem;
             font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; }}
    .term .head {{ color: {AMBER}; letter-spacing: 0.1em; margin-bottom: 0.6rem;
                   display: flex; justify-content: space-between; }}
    .term .head .live {{ color: {GREEN}; animation: blink 1.6s step-end infinite; }}
    @keyframes blink {{ 50% {{ opacity: 0.25; }} }}
    .term .row {{ display: flex; align-items: baseline; gap: 0.5rem;
                  padding: 0.32rem 0; color: {MUTED}; }}
    .term .row .fill {{ flex: 1; border-bottom: 1px dotted {LINE}; }}
    .term .row b {{ color: {TEXT}; font-weight: 500; }}
    .term .row b.g {{ color: {GREEN}; }}

    /* Highest / lowest forecasts list */
    .movers {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; }}
    .movers .h {{ color: {MUTED}; letter-spacing: 0.1em; font-size: 0.7rem;
                  margin: 0.2rem 0 0.4rem; }}
    .movers .r {{ display: flex; justify-content: space-between;
                  padding: 0.34rem 0; border-bottom: 1px solid {LINE}; color: {TEXT}; }}
    .movers .up {{ color: {GREEN}; }}
    .movers .down {{ color: {RED}; }}
    .movers .v {{ color: {MUTED}; font-size: 0.7rem; margin-left: 0.6rem; }}

    .footer {{ border-top: 1px solid {LINE}; margin-top: 3rem; padding-top: 1rem;
               font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
               color: {MUTED}; line-height: 1.7; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def label(key: str, text: str) -> None:
    """Section label with Swiss numbering, e.g. 01 / FORECAST MAP."""
    st.markdown(f'<div class="label"><span class="key">{key} /</span>{text}</div>',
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
                            labelFont="IBM Plex Mono, monospace", titleFont="IBM Plex Mono, monospace",
                            titleFontWeight=400, labelFontSize=11)
            .configure_legend(labelColor=TEXT, labelFont="IBM Plex Mono, monospace",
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

# --- Top bar: logo, wordmark and terminal status -----------------------------
fc_text = f"FCST <b>{forecast['month']:%b %Y}</b>".upper() if forecast else ""
st.markdown(
    f"""
    <div class="topbar">
        <div class="wordmark">{LOGO_SVG}<span class="wm">{WORDMARK}</span>
            <span class="sub">UNIVERSITY OF ST.GALLEN · HS26</span></div>
        <div class="status">S&amp;P 500 · {summary['stocks']} STOCKS · {fc_text}
            <span class="dot"></span>{datetime.now():%d %b %Y %H:%M}</div>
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

# --- Key results used in the hero read-out --------------------------------
if record is not None:
    averages = record.groupby("model")["hit_rate"].mean()
    best = averages.idxmax()
    groups = forecast_groups(best)
    spread = groups["actual"].iloc[-1] - groups["actual"].iloc[0]


def term_row(key: str, value: str, green: bool = False) -> str:
    """One line of the terminal read-out: key, dotted leader, value."""
    css = ' class="g"' if green else ""
    return (f'<div class="row">{key}<span class="fill"></span>'
            f'<b{css}>{value}</b></div>')


rows = [term_row("UNIVERSE", f"{summary['stocks']} S&amp;P 500 STOCKS"),
        term_row("PRICE HISTORY", f"{summary['first'].year}–{summary['last'].year}")]
if forecast is not None:
    rows.append(term_row("FORECAST FOR", f"{forecast['month']:%b %Y}".upper(), True))
if record is not None:
    rows += [term_row("MODELS TESTED", f"{record['model'].nunique()} · IN-HOUSE"),
             term_row("DIRECTION CORRECT", f"{averages.max():.1f}% VS 50.0%", True),
             term_row("TOP VS BOTTOM 10%", f"{spread:+.2f} PP / MONTH")]
if forecast is not None:
    rows.append(term_row("MODELS AGREE", f"{forecast['agree']:.0f}% OF STOCKS"))

# --- Hero: the question, the use case and the live read-out (Requirements 1, 2)
st.markdown(
    f"""
    <div class="hero">
      <div class="hero-left">
        <div class="eyebrow">Machine-learning forecasts · S&amp;P 500</div>
        <div class="headline">Will this stock beat the market
        <span class="accent">next month?</span></div>
        <div class="lede">Large asset managers have research teams for this
        question; smaller asset managers and family offices decide on
        intuition. MonthlyEdge gives them a systematic, tested second opinion
        on any S&amp;P 500 stock, in seconds.</div>
      </div>
      <div class="coords">47°25′ N · 9°22′ E · ST.GALLEN</div>
      <div class="term">
        <div class="head"><span>MONTHLYEDGE &lt;GO&gt;</span>
          <span class="live">● LIVE DB</span></div>
        {"".join(rows)}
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

# --- Forecast map: every stock at a glance (Requirements 2, 3) ---------------
if forecast is not None:
    month_name = f"{forecast['month']:%B %Y}"
    label("01", f"Forecast map · {month_name} · average of the three models")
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
        names = base.mark_text(font="IBM Plex Mono, monospace", fontSize=7,
                               color=TEXT).encode(text="ticker:N")
        st.altair_chart(style_chart((tiles + names).properties(height=n_rows * 24)),
                        width="stretch")
        st.caption("Hover over a tile for the exact forecast. Each tile is one "
                   "stock, sorted alphabetically.")

    with list_col.container(border=True, height="stretch"):
        panel_title("Extremes", "this month")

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
if record is not None:
    label("02", "The evidence · test years 2020–2025, never seen in training")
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
        st.caption("Each month, stocks split into ten groups by forecast. "
                   f"Top group vs. bottom group: {spread:+.2f} percentage "
                   "points per month.")

# --- How it works: three steps (Requirements 1, 2, 5) -----------------------
label("03", "How it works")
steps = [
    ("01 / DATA", "Prices via API", "Daily prices of all S&amp;P 500 stocks "
     "since 2004, loaded through the yfinance API into our own SQLite database."),
    ("02 / MODELS", "Trained in-house", "Three indicators per stock and month "
     "feed three models we trained ourselves, tuned on 2017–2019 only."),
    ("03 / FORECAST", "One clear answer", "For the stock you choose: will it "
     "beat the average S&amp;P 500 stock next month, and by how much?"),
]
for column, (num, title, text) in zip(st.columns(3), steps):
    column.markdown(
        f'<div class="step"><div class="num">{num}</div>'
        f'<div class="title">{title}</div><div class="text">{text}</div></div>',
        unsafe_allow_html=True,
    )

# --- Details on demand -------------------------------------------------------
label("04", "Good to know")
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
    <div class="footer">FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY · NOT
    INVESTMENT ADVICE · PAST FORECAST ACCURACY DOES NOT GUARANTEE FUTURE
    RESULTS<br>DATA: YAHOO FINANCE (YFINANCE) · GROUP 05.01 · UNIVERSITY OF
    ST. GALLEN · FUNDAMENTALS AND METHODS OF COMPUTER SCIENCE · HS 2026</div>
    """,
    unsafe_allow_html=True,
)
