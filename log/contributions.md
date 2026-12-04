# Contribution and GenAI log

Update weekly. Required for the video (Requirement 7).

| Week | Member | Work done | GenAI used for | How we verified it |
|------|--------|-----------|----------------|--------------------|
| 1 | Klara | Project skeleton (config, database, data download, features, app) | Generated the initial code skeleton with Claude | Ran the pipeline on test data; reviewed every function |
| 1 | Klara | Downloaded prices for all S&P 500 stocks (2004–2025) with retry logic for Yahoo throttling; video storyboard and timing | Claude diagnosed the throttling errors and wrote the pause-and-retry code; Claude drafted the storyboard structure | Re-ran the download until all stocks had data; checked the database: 500 stocks, 2004–2025 |
| 1 | Klara | Wrote fetch_single_ticker (last 15 months of prices for one stock, rejects non-S&P 500 tickers) for the forecast page | Claude wrote the function | Reviewed the code; agreed the interface (ticker in, price table out) with Cornelius |
| 1 | Jakob | Features: mom_6m (6-month momentum), vol_1m (monthly volatility), volume_1m (monthly dollar volume), all rank-normalized to -1..1; removed rev_1m; updated the app | Claude wrote the feature code and the step-by-step instructions | Ran a check script: no missing values, ranks between -1 and 1, and no feature uses data from after its month |
| 1 | Raphael | Draft of src/train.py (time split, three models) | TBD | TBD |
| 1 | Andri | Maintained the contribution and GenAI log; collected this week's entries | Claude explained how to edit the file and use Git | Checked the table in the Markdown preview |
| 2 | Klara | Home page: problem statement, quick start to the forecast, live key facts via SQL, track-record chart with coin-flip benchmark, explanations, app-wide theme | Claude generated the page layout, SQL queries and theme | Test-rendered the page; checked that the figures match the database and the test period matches compare_models.py |
| 2 | Cornelius | Forecast page (app/pages/1_Forecast.py): ticker input with error message, model choice, expected relative return, rank among all stocks, forecast group, error range from the 2020-2025 test and the main drivers; reads the forecast table and shows the forecast month | Claude wrote a first draft of the page; a second Claude agent reviewed it. Claude's first draft was too elaborate, so we cut it down to the agreed spec. The review found tied forecasts getting different ranks and BRK.B not being recognised | Ran the app and tested AAPL, NVDA, BRK.B, XYZ123 and SAP with all three models; checked that the saved models reproduce the forecast table exactly |
