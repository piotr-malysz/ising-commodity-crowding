import pandas as pd
import pytest

from isingcrowd.dates import LATE, last_trading_day, published


@pytest.mark.parametrize(("report", "out"), [
    ("2019-06-04", "2019-06-07"),       # an ordinary week
    ("2025-11-25", "2025-12-15"),       # held back by the shutdown of 2025
    ("2024-11-26", "2024-12-02"),       # Thanksgiving
    ("2023-07-03", "2023-07-07"),       # positions of a Monday, because the Tuesday was a holiday
    ("2018-12-24", "2019-02-01"),       # the first report after the shutdown of 2018
    ("2022-11-08", "2022-11-14"),       # Veterans Day on the Friday
])
def test_a_report_is_known_from_the_day_it_came_out(report, out):
    assert published(pd.DatetimeIndex([report]))[0] == pd.Timestamp(out)


def test_late_reports_come_out_in_order_and_after_the_usual_day():
    reports = pd.DatetimeIndex(sorted(LATE))
    late = published(reports)
    assert late.is_monotonic_increasing
    assert ((late - reports).days > 3).all()


@pytest.mark.parametrize(("market", "year", "month", "day"), [
    ("CL", 2020, 5, "2020-04-21"),      # the day after the price went below zero
    ("NG", 2021, 1, "2020-12-29"),
    ("HO", 2020, 1, "2019-12-31"),
    ("GC", 2019, 12, "2019-12-27"),
    ("ZC", 2019, 12, "2019-12-13"),
    ("KC", 2019, 12, "2019-12-18"),
    ("CT", 2019, 12, "2019-12-06"),
    ("LE", 2019, 12, "2019-12-31"),
    ("HE", 2019, 12, "2019-12-13"),
    ("SB", 2020, 3, "2020-02-28"),
])
def test_last_trading_days_follow_the_rules_of_the_exchanges(market, year, month, day):
    assert last_trading_day(market, year, month) == pd.Timestamp(day)
