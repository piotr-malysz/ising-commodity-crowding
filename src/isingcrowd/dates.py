"""When a report became public and when a front contract stopped trading."""
import functools

import pandas as pd
from pandas.tseries.holiday import GoodFriday, USFederalHolidayCalendar

from .config import MARKETS

# Reports that came out late: the date of the positions and the day of publication. Sources: CFTC releases 6745-13,
# 7864-19 and 8662-23 and the CFTC's page of special announcements. For October 2013 only the weeks are known; the
# last possible day is used.
LATE = {
    "2013-10-01": "2013-10-25", "2013-10-08": "2013-11-01", "2013-10-15": "2013-11-01",
    "2013-10-22": "2013-11-08", "2013-10-29": "2013-11-08",
    "2018-12-24": "2019-02-01", "2018-12-31": "2019-02-05", "2019-01-08": "2019-02-08", "2019-01-15": "2019-02-12",
    "2019-01-22": "2019-02-15", "2019-01-29": "2019-02-19", "2019-02-05": "2019-02-22", "2019-02-12": "2019-02-26",
    "2019-02-19": "2019-03-01", "2019-02-26": "2019-03-05",
    "2023-01-31": "2023-02-24", "2023-02-07": "2023-03-03", "2023-02-14": "2023-03-08", "2023-02-21": "2023-03-10",
    "2023-02-28": "2023-03-14", "2023-03-07": "2023-03-16", "2023-03-14": "2023-03-21",
    "2025-09-30": "2025-11-19", "2025-10-07": "2025-11-21", "2025-10-14": "2025-11-25", "2025-10-21": "2025-12-02",
    "2025-10-28": "2025-12-05", "2025-11-04": "2025-12-09", "2025-11-10": "2025-12-10", "2025-11-18": "2025-12-12",
    "2025-11-25": "2025-12-15", "2025-12-02": "2025-12-17", "2025-12-09": "2025-12-19", "2025-12-16": "2025-12-23",
}
FEDERAL = pd.offsets.CustomBusinessDay(calendar=USFederalHolidayCalendar())


class _Exchange(USFederalHolidayCalendar):
    """Days without a settlement: federal holidays but Columbus, Veterans and Juneteenth days, plus Good Friday."""
    rules = [r for r in USFederalHolidayCalendar.rules
             if not any(word in r.name for word in ("Columbus", "Veterans", "Juneteenth"))] + [GoodFriday]


SESSION = pd.offsets.CustomBusinessDay(calendar=_Exchange())
_MONTH = {letter: k for k, letter in enumerate("FGHJKMNQUVXZ", start=1)}


def published(reports: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The day each report came out: the third federal business day after the positions, a Friday in a normal week."""
    late = {pd.Timestamp(a): pd.Timestamp(b) for a, b in LATE.items()}
    return pd.DatetimeIndex([late.get(day, day + 3 * FEDERAL) for day in reports])


@functools.cache
def _sessions(year: int, month: int) -> pd.DatetimeIndex:
    first = pd.Timestamp(year, month, 1)
    return pd.date_range(first, first + pd.offsets.MonthEnd(0), freq=SESSION)


def last_trading_day(market: str, year: int, month: int) -> pd.Timestamp:
    """Last trading day of the contract for delivery in that month, from the rules of the exchange."""
    before = (year - 1, 12) if month == 1 else (year, month - 1)
    this = _sessions(year, month)
    if market == "CL":                                  # three sessions before the 25th of the month before
        day = pd.Timestamp(*before, 25)
        return (day if day in _sessions(*before) else day - SESSION) - 3 * SESSION
    if market in ("HO", "RB", "SB"):
        return _sessions(*before)[-1]
    if market == "NG":
        return pd.Timestamp(year, month, 1) - 3 * SESSION
    if market in ("ZC", "ZW", "KE", "ZS", "ZM", "ZL"):
        return pd.Timestamp(year, month, 15) - SESSION
    if market == "GF":                                  # the last Thursday
        return this[this.dayofweek == 3][-1]
    place = {"GC": -3, "SI": -3, "HG": -3, "PL": -3, "PA": -3, "KC": -9, "CT": -17, "LE": -1, "HE": 9}
    return this[place[market]]


def last_trading_days(market: str, first_year: int, last_year: int) -> list[pd.Timestamp]:
    return [last_trading_day(market, year, _MONTH[letter])
            for year in range(first_year, last_year + 1) for letter in MARKETS[market].months]
