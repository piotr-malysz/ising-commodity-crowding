"""Returns of front futures contracts and the weekly days on which the books trade."""
import numpy as np
import pandas as pd

from .config import HALFLIFE
from .dates import last_trading_days


def returns(close: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns of the front contract, without the session on which the series jumps to the next contract."""
    out = {}
    for market in close:
        c = close[market].dropna()
        r = np.log(c).diff()
        ends = last_trading_days(market, c.index[0].year, c.index[-1].year + 1)
        jumps = r.index.searchsorted(pd.DatetimeIndex(ends), side="right")
        r.iloc[[j for j in jumps if 0 < j < len(r)]] = np.nan
        out[market] = r
    return pd.DataFrame(out)


def trading_days(close: pd.DataFrame) -> pd.DatetimeIndex:
    """The first session of each week, usually a Monday: the first close after a report published on a Friday."""
    sessions = close.index[close.notna().sum(axis=1) >= close.shape[1] / 2]
    weeks = sessions.to_period("W-SUN")
    return sessions[~weeks.duplicated()]


def weekly(daily: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Log return of each market from one trading day of the book to the next, dated by the end of the week."""
    path = daily.fillna(0).cumsum().where(daily.notna().cummax())
    return path.reindex(days, method="ffill").diff()


def volatility(daily: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Volatility a year, exponentially weighted over past sessions."""
    var = (daily**2).ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean()
    return np.sqrt(252 * var).reindex(days, method="ffill")
