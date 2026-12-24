import numpy as np
import pandas as pd

from isingcrowd import stats


def test_a_regression_finds_the_slope_and_sound_errors():
    rng = np.random.default_rng(1)
    t = []
    for _ in range(400):
        x = pd.Series(rng.standard_normal(200))
        t.append(stats.regress(pd.Series(rng.standard_normal(200)), x.to_frame("x"), 4).loc["x", "t"])
    assert 0.9 < np.std(t) < 1.15
    x = pd.Series(rng.standard_normal(5000))
    r = stats.regress(2 + 0.5 * x + rng.standard_normal(5000), x.to_frame("x"), 4).loc["x"]
    assert abs(r.slope - 0.5) < 0.05
    assert r.weeks == 5000


def test_overlapping_returns_need_the_lags():
    rng = np.random.default_rng(2)
    naive, corrected = [], []
    for _ in range(300):
        e = pd.Series(rng.standard_normal(403)).rolling(4).sum().dropna().reset_index(drop=True)
        x = pd.Series(rng.standard_normal(400)).ewm(halflife=8).mean().to_frame("x")
        naive.append(stats.regress(e, x, 1).loc["x", "t"])
        corrected.append(stats.regress(e, x, 8).loc["x", "t"])
    assert np.std(naive) > 1.3
    assert np.std(corrected) < np.std(naive) - 0.2


def test_fama_macbeth_separates_two_signals():
    rng = np.random.default_rng(3)
    a, b = (pd.DataFrame(rng.standard_normal((300, 20))) for _ in range(2))
    y = 0.3 * a - 0.2 * b + rng.standard_normal((300, 20))
    table, weekly = stats.fama_macbeth(y, {"a": a, "b": b}, 4)
    assert abs(table.loc["a", "slope"] - 0.3) < 0.05
    assert abs(table.loc["b", "slope"] + 0.2) < 0.05
    assert len(weekly) == 300


def test_one_slope_for_one_book_is_the_plain_regression():
    rng = np.random.default_rng(4)
    x = pd.Series(rng.standard_normal(500))
    y = 0.4 * x + rng.standard_normal(500)
    one, plain = stats.pooled({"m": y}, {"m": x}, 8), stats.regress(y, x.to_frame("x"), 8).loc["x"]
    assert np.isclose(one["slope"], plain.slope)
    assert abs(one["t"] - plain.t) < 0.3


def test_power_is_half_when_the_new_sample_gives_the_critical_value():
    assert np.isclose(stats.power(1.645 * 2, 400, 100), 0.5, atol=0.001)


def test_the_interval_of_a_sharpe_change_covers_an_equal_book():
    rng = np.random.default_rng(5)
    covered = []
    for _ in range(40):
        a = pd.Series(rng.standard_normal(300))
        r = stats.sharpe_change(a + 0.5 * rng.standard_normal(300), a)
        covered.append(r["lo90"] < 0 < r["hi90"])
    assert np.mean(covered) > 0.75
    better = stats.sharpe_change(a + 0.3, a)
    assert better["lo90"] > 0
    assert better["p"] < 0.01
