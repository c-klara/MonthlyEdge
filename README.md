# MonthlyEdge: ML Stock Forecasts — Group 05.01

Fundamentals and Methods of Computer Science, HSG, Herbstsemester 2026.

We train three machine-learning models (linear regression, random forest and
gradient boosting) to forecast how much each S&P 500 stock will beat or trail
the average S&P 500 stock next month. The models use three indicators:
6-month momentum, 1-month volatility and 1-month trading activity. They are
tuned on 2017–2019 and tested on 2020–2025, months they never saw during
training or tuning, and their accuracy is compared with each other and with
simply guessing 0% for every stock. The Streamlit app shows the forecast for
any S&P 500 stock and how reliable the models have been.

## Setup

```bash
git clone https://github.com/c-klara/monthly-edge.git
cd monthly-edge
pip install -r requirements.txt
python -m src.fetch_data     # download prices into data/market.db (10-20 min)
python -m src.features       # build the monthly indicators and the target
streamlit run app/app.py     # launch the app
```

Run all commands from this folder (the project root). On Windows, activate the
virtual environment first with `.venv\Scripts\activate`.

On its first start, the app trains the three models by itself, which takes a
few minutes. After that it loads instantly. It trains again automatically
whenever the results are missing, incomplete or out of date, for example after
new data was downloaded.

To run the model steps by hand (optional):

```bash
python -m src.compare_models            # tune and test the three models, print the results
python -m src.compare_models forecast   # forecast next month, save the models to models/
python -m src.train                     # gradient boosting on its own, tested 2019-2025
```

## How it works

1. **Data:** daily prices and trading volumes of the current S&P 500 members
   from 2004 to 2025 (Yahoo Finance).
2. **Indicators:** for each stock and month t, using only data known at the end
   of month t:
   - `mom_6m`: price change from month t-6 to t-1 (the latest month is skipped)
   - `vol_1m`: standard deviation of the daily returns in month t
   - `volume_1m`: average dollars traded per day in month t

   Each indicator is ranked among all stocks of the same month and scaled to
   the range -1 to 1. The models read these ranks.
3. **Target:** the stock's return in month t+1 minus the average return of all
   stocks in month t+1.
4. **Tuning:** each model tries a few settings. It learns from months up to
   2016 and is scored on 2017–2019. The best settings are kept.
5. **Testing:** for each year from 2020 to 2025, a fresh model is trained on
   all earlier months and predicts the 12 months of that year.
6. **Accuracy:** mean absolute error, root mean squared error, R² against
   guessing 0%, hit rate (share of forecasts with the right direction) and the
   monthly correlation between forecast and actual return with its
   t-statistic. Feature importance shows how much each model relies on each
   indicator.
7. **Forecast:** each model is trained on all months with a known result and
   forecasts the month after the newest complete month of data.

## Structure

```
src/config.py                 all settings (period, universe size, data URLs)
src/database.py               read/write helpers for the SQLite database
src/fetch_data.py             step 1: download prices (yfinance) and factors (Kenneth French)
src/features.py               step 2: monthly indicators and the target
src/compare_models.py         step 3: tune, test and compare the three models; forecast
src/train.py                  gradient boosting on its own; helpers used by compare_models.py
app/app.py                    Streamlit home page
app/pages/1_Forecast.py       forecast for one stock from all three models
app/pages/2_Model_quality.py  scorecard, forecast vs. actual, indicator importance
.streamlit/config.toml        app theme
assets/                       app icon and logo
data/                         SQLite database (not committed to Git)
models/                       trained models for the app (not committed to Git)
log/                          contribution and GenAI log
```

## Database tables

| Table              | Columns                                                         | Written by                           |
|--------------------|-----------------------------------------------------------------|--------------------------------------|
| prices             | ticker, date, close, volume                                     | src/fetch_data.py                    |
| factors            | date, mkt_rf, smb, hml, rf (downloaded, currently not used)     | src/fetch_data.py                    |
| features           | ticker, month, mom_6m, vol_1m, volume_1m, *_rank columns, target | src/features.py                      |
| tuning             | model, settings, score, chosen                                  | src/compare_models.py                |
| predictions        | month, ticker, model, prediction, actual (test period 2020–2025) | src/compare_models.py                |
| feature_importance | model, feature, importance                                      | src/compare_models.py                |
| forecast           | month, ticker, model, prediction                                | src/compare_models.py forecast       |
| gb_predictions     | as predictions, gradient boosting only, 2019–2025               | src/train.py                         |
| gb_forecast        | as forecast, gradient boosting only                             | src/train.py forecast                |

The app reads `prices`, `features`, `predictions`, `feature_importance` and
`forecast`.

## Known limitations

- **Survivorship bias:** the stock list is today's S&P 500. Companies that left
  the index or stopped trading before today are missing.
- **"Average stock"** means the average of our roughly 500 stocks, each counted
  equally. It is not the S&P 500 index, which gives large companies more weight.
- **Data ends in December 2025** (`END_DATE` in `src/config.py`). A forecast for
  a later month needs a new download with a later end date.
- **Adjusted prices:** prices are adjusted for splits and dividends, so the
  traded values in early years are slightly lower than the amounts actually
  traded.
- **Universe filter:** `N_STOCKS` (600) is larger than the number of S&P 500
  members, so currently all stocks are kept. With a smaller value, the filter
  would choose stocks by their liquidity over the whole sample, which uses
  information from the future.
- **Small signal:** monthly stock returns are mostly unpredictable. The models
  find a small but measurable tendency, not certainty. The app is for research
  and educational purposes only and is not investment advice.

## AI use

AI use: This file was written with the support of Claude (Anthropic),
which helped generate code and explain concepts we did not yet know.
All AI-generated code was reviewed, tested and adapted by our team.
