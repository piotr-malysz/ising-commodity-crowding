import numpy as np
import pandas as pd

from isingcrowd import books
from isingcrowd.config import TRADED


def panel(values):
    return pd.DataFrame([values], columns=TRADED[:len(values)], index=pd.DatetimeIndex(["2019-01-07"]))


def test_ranks_are_centred():
    r = books.rank(panel([5.0, 1.0, 3.0])).iloc[0]
    np.testing.assert_allclose(r, [2 / 3, -2 / 3, 0])


def test_halves_split_the_markets():
    assert books.halves(panel([5.0, 1.0, 3.0, 4.0])).iloc[0].tolist() == [1, -1, -1, 1]


def test_weights_carry_the_same_risk_for_the_same_signal():
    w = books.weights(panel([1.0, -1.0]), panel([0.4, 0.1])).iloc[0]
    np.testing.assert_allclose(w * [0.4, 0.1], [0.05, -0.05])


def test_a_week_with_few_markets_is_left_out():
    x = pd.DataFrame(1.0, index=range(2), columns=TRADED)
    x.iloc[1, 11:] = np.nan
    ok = books.complete(x, x)
    assert ok.iloc[0].all()
    assert not ok.iloc[1].any()


def test_costs_charge_trades_and_rolls():
    w = pd.DataFrame({"CL": [1.0, 1.0, -1.0], "KC": [0.0, 0.0, 0.0]})
    roll = 2 * 12 / 52 * 6e-4
    np.testing.assert_allclose(books.costs(w), [6e-4 + roll, roll, 2 * 6e-4 + roll])


def test_the_book_earns_the_week_after_it_trades():
    w = pd.DataFrame({"GC": [1.0, 0.0, 0.0]})
    week = pd.DataFrame({"GC": [0.5, np.log(1.1), 0.5]})
    np.testing.assert_allclose(books.result(w, week, cost=False), [0.1, 0.0, 0.0])
    np.testing.assert_allclose(books.ahead(week, 2)["GC"].iloc[0], np.log(1.1) + 0.5)
