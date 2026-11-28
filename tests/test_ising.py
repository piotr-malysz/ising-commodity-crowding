import numpy as np
import pandas as pd
import pytest

import ising_fear_greed as m


@pytest.fixture(scope="module")
def panel(yf_frame):
    return m.build_panel(yf_frame)


def test_panel_shapes_and_ranges(panel):
    assert panel.spins.shape == (len(panel.dates), m.N_INDICATORS)
    assert np.all(np.abs(panel.spins) < 1)
    assert panel.stress.min() >= 0 and panel.stress.max() <= 5
    assert panel.dates[0] >= pd.Timestamp(m.START_DATE)


def test_panel_has_no_lookahead(yf_frame, panel):
    cut = pd.Timestamp("2012-06-29")
    shocked = yf_frame.copy()
    later = shocked.index > cut
    shocked.loc[later, ("Close", "SPY")] *= 3.0
    shocked.loc[later, ("Volume", "SPY")] *= 10.0
    shocked.loc[later, ("Close", "^VIX")] *= 0.2
    moved = m.build_panel(shocked)
    keep = panel.dates <= cut
    assert np.array_equal(panel.dates[keep], moved.dates[: keep.sum()])
    np.testing.assert_allclose(panel.spins[keep], moved.spins[: keep.sum()])
    np.testing.assert_allclose(panel.stress[keep], moved.stress[: keep.sum()])
    assert not np.allclose(panel.spins[~keep], moved.spins[keep.sum():])


def test_missing_ticker_is_reported(yf_frame):
    broken = yf_frame.copy()
    broken.loc[:, ("Close", "HYG")] = np.nan
    with pytest.raises(m.DataError, match="HYG"):
        m.build_panel(broken)


def test_couplings_are_symmetric_with_zero_diagonal():
    params = np.arange(1, m.N_W + 1, dtype=float)
    W = m.unpack_couplings(params, m.N_INDICATORS)
    assert np.allclose(W, W.T)
    assert np.allclose(np.diag(W), 0)
    assert W[0, 1] == 1 and W[m.N_INDICATORS - 2, m.N_INDICATORS - 1] == m.N_W


def test_loss_matches_numpy_and_batch(panel):
    rng = np.random.default_rng(0)
    pop = rng.uniform(-0.5, 0.5, (8, m.N_PARAMS))
    pop[:, -1] = np.abs(pop[:, -1])
    s, st = panel.spins, panel.stress
    for p in pop:
        ref = np.mean((s - m.ising_magnetization(p, s, st)) ** 2) + m.LAMBDA_L1 * np.abs(p[:-1]).sum()
        assert m.network_loss(p, s, st, m.LAMBDA_L1) == pytest.approx(ref, rel=1e-10)
    batch = m.de_objective(pop.T, s, st, m.LAMBDA_L1)
    single = [m.de_objective(p, s, st, m.LAMBDA_L1) for p in pop]
    np.testing.assert_allclose(batch, single, rtol=1e-12)


def test_fit_improves_on_no_coupling(panel):
    train = panel.years < 2011
    res = m.fit_ising(panel.spins[train], panel.stress[train], maxiter=10, popsize=8)
    zero = np.zeros(m.N_PARAMS)
    assert res.fun < m.network_loss(zero, panel.spins[train], panel.stress[train], m.LAMBDA_L1)
    assert m.r2_vs_null(panel.spins[train], m.ising_magnetization(res.x, panel.spins[train], panel.stress[train])) > 0


def test_newey_west_reduces_to_white_without_lags():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(500), rng.normal(size=500)])
    y = X @ [0.5, 2.0] + rng.normal(size=500) * (1 + np.abs(X[:, 1]))
    beta, t = m.ols_newey_west(y, X, lags=0)
    np.testing.assert_allclose(beta, np.linalg.lstsq(X, y, rcond=None)[0])
    u = y - X @ beta
    inv = np.linalg.inv(X.T @ X)
    se_white = np.sqrt(np.diag(inv @ (X * u[:, None] ** 2).T @ X @ inv))
    np.testing.assert_allclose(t, beta / se_white)


def test_regime_thresholds():
    assert [m.assign_regime(x) for x in (0.31, 0.30, -0.30, -0.31, -0.50, -0.51)] == [
        "BULL", "NEUTRAL", "BEAR", "BEAR", "CRASH", "CRASH"]


def test_walk_forward_fits_only_on_the_past(panel):
    m_model, refits, test_years = m.walk_forward(panel, maxiter=5, popsize=6, verbose=False)
    assert test_years == [2013, 2014, 2015, 2016]
    assert [r["n_train"] for r in refits] == [int((panel.dates < pd.Timestamp(f"{y}-01-01")).sum()) for y in test_years]
    assert np.isfinite(m_model).all()


def test_run_end_to_end(yf_frame, tmp_path):
    out = m.run(yf_frame, plot_path=tmp_path / "chart.png", show=False, maxiter=5, popsize=6)
    assert (tmp_path / "chart.png").stat().st_size > 10_000
    assert set(out["regimes"]) <= {"BULL", "NEUTRAL", "BEAR", "CRASH"}
    assert np.isfinite(out["t_stat"])
