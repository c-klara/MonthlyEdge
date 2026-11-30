"""
Step 2 of the pipeline: turn daily prices into monthly stock characteristics.

Every feature for month t uses ONLY information available at the end of
month t. The target is the return in month t+1. Mixing these up
(look-ahead bias) would make any backtest worthless.

Features
- mom_6m    : return from month t-6 to t-1 (skips the latest month)
- vol_1m    : standard deviation of the daily returns in month t
- volume_1m : average dollars traded per day in month t

Target
- target   : excess return in month t+1: the stock's return in month t+1
             minus the risk-free rate of month t+1

Output table: features (ticker, month, mom_6m, vol_1m, volume_1m,
              mom_6m_rank, vol_1m_rank, volume_1m_rank, target)

Run from the project root:  python -m src.features
"""

import pandas as pd

from src.database import read_table, write_table

FEATURES = ["mom_6m", "vol_1m", "volume_1m"]

# A stock needs at least this many trading days in a month for vol_1m and volume_1m
MIN_DAYS = 15


def monthly_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert daily long-format prices into a wide table of month-end prices."""
    wide = prices.pivot(index="date", columns="ticker", values="close")
    return wide.resample("ME").last()


def rank_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Within each month, replace values by their rank scaled to [-1, 1].

    This makes features comparable across months and neutralises outliers;
    it is standard practice in machine-learning asset pricing studies.
    """
    ranks = df.rank(axis=1)
    n = df.notna().sum(axis=1)
    return 2 * (ranks - 1).div(n - 1, axis=0) - 1


def monthly_volatility_and_volume(prices: pd.DataFrame):
    """
    Compute two values for every stock and month t, using only the days of month t:
    - vol_1m    : standard deviation of the daily returns in month t
    - volume_1m : average daily dollar volume (closing price x shares traded) in month t
    Months with fewer than MIN_DAYS trading days stay empty.
    """
    close = prices.pivot(index="date", columns="ticker", values="close")
    volume = prices.pivot(index="date", columns="ticker", values="volume")
    daily_return = close.pct_change(fill_method=None)
    dollar_volume = close * volume

    return_days = daily_return.resample("ME").count()
    vol_1m = daily_return.resample("ME").std().where(return_days >= MIN_DAYS)

    volume_days = dollar_volume.resample("ME").count()
    volume_1m = dollar_volume.resample("ME").mean().where(volume_days >= MIN_DAYS)
    return vol_1m, volume_1m


def monthly_risk_free_rate() -> pd.Series:
    """
    Compound the daily risk-free rate (factors table) into one rate per month:
    (1 + rate of day 1) x (1 + rate of day 2) x ... - 1
    """
    factors = read_table("factors", parse_dates=["date"])
    daily_rf = factors.set_index("date")["rf"]
    return (1 + daily_rf).resample("ME").prod() - 1


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute features and target for every stock and month."""
    mp = monthly_prices(prices)
    returns = mp.pct_change(fill_method=None)

    vol_1m, volume_1m = monthly_volatility_and_volume(prices)    
    
    raw = {
        # Price one month ago divided by price seven months ago
        "mom_6m": mp.shift(1) / mp.shift(7) - 1,
        # Standard deviation of the daily returns in month t
        "vol_1m": vol_1m,
        # Average dollars traded per day in month t
        "volume_1m": volume_1m,
    }

    # Next month's return minus next month's risk-free rate (the excess return)
    next_ret = returns.shift(-1)
    next_rf = monthly_risk_free_rate().reindex(returns.index).shift(-1)
    target = next_ret.sub(next_rf, axis=0)

    # Assemble one long table: one row per (month, ticker)
    columns = {name: df.stack() for name, df in raw.items()}
    columns.update({f"{name}_rank": rank_normalize(df).stack() for name, df in raw.items()})
    columns["target"] = target.stack()
    table = pd.DataFrame(columns).reset_index()
    table = table.rename(columns={"date": "month"})

    # Drop rows without a complete feature set (e.g. the first 7 months)
    return table.dropna(subset=FEATURES)


def main() -> None:
    """Load prices from the database, build features, and store them."""
    prices = read_table("prices", parse_dates=["date"])
    features = build_features(prices)
    write_table(features, "features")
    print(f"Stored {len(features):,} feature rows "
          f"({features['month'].min():%Y-%m} to {features['month'].max():%Y-%m})")


if __name__ == "__main__":
    main()
