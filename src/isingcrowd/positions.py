"""The crowd: how far speculators lean in each market, compared with their own past."""
import numpy as np
import pandas as pd

from .config import MARKETS, MIN_THREE_YEARS, MIN_YEAR, THREE_YEARS, YEAR
from .dates import published


def lean(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Net position of speculators as a share of open interest, by week and market, and the date of each report.

    A few reports are dated on another day than Tuesday; they are put on the Tuesday of their week. A week without a
    report repeats the last one, for two weeks at most."""
    day = table["report"]
    week = day - pd.to_timedelta(day.dt.dayofweek - 1, unit="D")
    share = (table["long"] - table["short"]) / table["open_interest"]
    wide = pd.DataFrame({"week": week, "market": table["market"], "share": share}).pivot_table(
        index="week", columns="market", values="share", aggfunc="last")
    weeks = pd.date_range(wide.index[0], wide.index[-1], freq="W-TUE")
    dates = day.groupby(week).max()
    return wide.reindex(index=weeks, columns=list(MARKETS)).ffill(limit=2), dates


def usual(share: pd.DataFrame) -> pd.DataFrame:
    """Mean of the past year, this week included."""
    return share.rolling(YEAR, min_periods=MIN_YEAR).mean()


def crowding(share: pd.DataFrame) -> pd.DataFrame:
    """Lean minus its mean over the 52 weeks before, the measure of Kang, Rouwenhorst and Tang (2021)."""
    return share - usual(share).shift(1)


def scaled(x: pd.DataFrame) -> pd.DataFrame:
    """Distance from zero in standard deviations of the past three years."""
    return x / x.rolling(THREE_YEARS, min_periods=MIN_THREE_YEARS).std()


def standard(x: pd.Series) -> pd.Series:
    """Distance from the mean of the past three years in their standard deviations."""
    past = x.rolling(THREE_YEARS, min_periods=MIN_THREE_YEARS)
    return (x - past.mean()) / past.std()


def spins(share: pd.DataFrame) -> pd.DataFrame:
    """+1: speculators have piled into the market, -1: they have fled it, 0: nothing unusual."""
    return np.tanh(scaled(crowding(share)))


def as_known(table: pd.DataFrame, dates: pd.Series, days: pd.DatetimeIndex) -> pd.DataFrame:
    """For each day the row of the last report published before it; earlier days are empty."""
    place = np.searchsorted(published(pd.DatetimeIndex(dates)), days, side="left") - 1
    out = table.reindex(pd.DatetimeIndex(dates.index)[np.maximum(place, 0)]).set_axis(days)
    out.loc[place < 0] = np.nan
    return out
