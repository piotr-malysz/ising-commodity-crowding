import numpy as np
import pandas as pd
import pytest

from isingcrowd import ising


def crowd(weeks: int, seed: int, pair: float = 0.0) -> np.ndarray:
    """Six markets; the first two follow a common swing with weight ``pair``."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((weeks, 6))
    x[:, 1] = pair * x[:, 0] + np.sqrt(1 - pair**2) * x[:, 1]
    return np.tanh(x)


def test_a_tied_pair_is_found_and_the_rest_stays_at_zero():
    w = ising.fit(crowd(1500, 1, pair=0.8), 0.3)
    others = np.abs(w - np.diag(np.diag(w)))
    others[0, 1] = others[1, 0] = 0
    assert w[0, 1] > 0.4
    assert others.max() < 0.05
    np.testing.assert_allclose(w, w.T)
    np.testing.assert_allclose(np.diag(w), 0)


def test_an_opposite_pair_gets_a_negative_coupling():
    assert ising.fit(crowd(1500, 2, pair=-0.8), 0.3)[0, 1] < -0.4


def test_a_heavier_penalty_means_fewer_ties():
    s = crowd(150, 3, pair=0.5)
    count = [np.count_nonzero(ising.fit(s, penalty)) for penalty in (0.01, 0.3, 3.0)]
    assert count[0] > count[1] >= count[2]


def test_missing_markets_neither_pull_nor_are_fitted():
    s = crowd(1000, 4, pair=0.8)
    s[:600, 5] = np.nan
    w = ising.fit(s, 0.3)
    assert w[0, 1] > 0.4
    assert np.isfinite(w).all()
    assert np.isfinite(ising.field(s, w)).all()


def test_the_strongest_mode_of_a_known_matrix():
    w = np.full((4, 4), 0.2) - 0.2 * np.eye(4)
    assert np.isclose(ising.strongest_mode(w), 0.6)


def test_fields_of_a_year_do_not_change_with_later_reports():
    weeks = pd.date_range("2001-01-02", "2008-12-30", freq="W-TUE")
    spins = pd.DataFrame(crowd(len(weeks), 5, pair=0.7), index=weeks)
    fields, by_year, couplings = ising.walk_forward(spins, 2003, 2008)
    changed = spins.copy()
    changed.loc["2007":] = 0.9 * np.sign(changed.loc["2007":])
    again, _, _ = ising.walk_forward(changed, 2003, 2008)
    pd.testing.assert_frame_equal(fields.loc[:"2006"], again.loc[:"2006"])
    assert not np.allclose(fields.loc["2008"], again.loc["2008"])
    assert by_year["year"].tolist() == list(range(2003, 2009)) == list(couplings)
    assert (by_year["explained_year"] > 0.05).all()


@pytest.mark.parametrize("pair", [0.0, 0.8])
def test_the_placebo_breaks_ties_between_markets(pair):
    s = crowd(800, 6, pair=pair)
    chance = ising.placebo(s, 0.3, 20, seed=1)
    real = ising.strongest_mode(ising.fit(s, 0.3))
    assert (real > chance.max()) == (pair > 0)
