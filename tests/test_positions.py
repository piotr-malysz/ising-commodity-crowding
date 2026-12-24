import numpy as np
import pandas as pd

from isingcrowd import positions
from isingcrowd.config import MARKETS


def reports(days, share):
    return pd.DataFrame({"report": pd.DatetimeIndex(days), "market": "GC", "open_interest": 1000.0,
                         "long": 500 * (1 + np.asarray(share)), "short": 500 * (1 - np.asarray(share))})


def test_the_lean_is_the_net_position_over_open_interest_on_the_tuesday_of_the_week():
    share, dates = positions.lean(reports(["2010-01-05", "2010-01-11", "2010-01-19"], [0.1, 0.2, -0.3]))
    assert list(share.index) == list(pd.to_datetime(["2010-01-05", "2010-01-12", "2010-01-19"]))
    np.testing.assert_allclose(share["GC"], [0.1, 0.2, -0.3])
    assert dates.iloc[1] == pd.Timestamp("2010-01-11")
    assert list(share.columns) == list(MARKETS)


def test_a_missing_week_repeats_the_last_report_for_two_weeks_only():
    share, _ = positions.lean(reports(["2010-01-05", "2010-02-02"], [0.1, 0.4]))
    assert share["GC"].isna().tolist() == [False, False, False, True, False]


def test_two_reports_in_one_week_leave_the_later_one():
    share, dates = positions.lean(reports(["2026-12-14", "2026-12-16"], [0.1, 0.4]))
    assert len(share) == 1
    assert share["GC"].iloc[0] == 0.4
    assert dates.iloc[0] == pd.Timestamp("2026-12-16")


def test_crowding_is_the_distance_from_the_52_weeks_before():
    share = pd.DataFrame({"GC": np.r_[np.full(52, 0.1), 0.35]})
    assert np.isclose(positions.crowding(share)["GC"].iloc[-1], 0.25)


def test_spins_stay_between_minus_one_and_one():
    share = pd.DataFrame(np.random.default_rng(1).standard_normal((400, 3)).cumsum(axis=0) / 100)
    spins = positions.spins(share).dropna()
    assert len(spins) > 200
    assert spins.abs().to_numpy().max() < 1


def test_a_day_sees_only_reports_published_before_it():
    share, dates = positions.lean(reports(["2019-06-04", "2019-06-11"], [0.1, 0.4]))
    days = pd.DatetimeIndex(["2019-06-07", "2019-06-10", "2019-06-14", "2019-06-17"])
    seen = positions.as_known(share, dates, days)["GC"]
    assert np.isnan(seen.iloc[0])                               # the Friday of publication itself does not count
    np.testing.assert_allclose(seen.iloc[1:], [0.1, 0.1, 0.4])
