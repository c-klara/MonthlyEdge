# Contribution and GenAI log

Update weekly. Required for the video (Requirement 7).

| Week | Member | Work done | GenAI used for | How we verified it |
|------|--------|-----------|----------------|--------------------|
| 1 | Klara | Project skeleton (config, database, data download, features, app) | Generated the initial code skeleton with Claude | Ran the pipeline on test data; reviewed every function |
| 1 | Klara | Downloaded prices for all S&P 500 stocks; video storyboard and timing | TBD | TBD |
| 1 | Cornelius | Wrote fetch_single_ticker (last 15 months of prices for one stock) | TBD | TBD |
| 1 | Jakob | Features: mom_6m (6-month momentum), vol_1m (monthly volatility), volume_1m (monthly dollar volume), all rank-normalized to -1..1; removed rev_1m; updated the app | Claude wrote the feature code and the step-by-step instructions | Ran a check script: no missing values, ranks between -1 and 1, and no feature uses data from after its month |
| 1 | Raphael | Draft of src/train.py (time split, three models) | TBD | TBD |
| 1 | Andri | Maintained the contribution and GenAI log; collected this week's entries | Claude explained how to edit the file and use Git | Checked the table in the Markdown preview |