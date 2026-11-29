import numpy as np
import pandas as pd
import pytest

import ising_fear_greed as ifg


def test_unpack_couplings_is_symmetric_with_zero_diagonal():
    W = ifg.unpack_couplings(np.array([0.1, 0.2, 0.3, 9.0]), 3)
    np.testing.assert_allclose(W, W.T)
    assert np.all(np.diag(W) == 0) and W[0, 1] == 0.1 and W[0, 2] == 0.2 and W[1, 2] == 0.3


def _overlapping(n=6000, h=21, beta=0.0, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + h)
    x = rng.standard_normal(n + h)
    fwd = np.array([e[t + 1 : t + 1 + h].sum() for t in range(n)])
    signal = pd.Series(x[:n]).rolling(h, min_periods=1).mean().to_numpy()
    return fwd + beta * signal, np.column_stack([np.ones(n), signal])


def test_hansen_hodrick_and_non_overlapping_keep_size_under_overlap():
    t_hh, t_no = [], []
    for seed in range(60):
        y, X = _overlapping(n=2500, seed=seed)
        t_hh.append(ifg.ols_hansen_hodrick(y, X, 20)[1][1])
        t_no.append(ifg.non_overlapping_t(y, X, 21)[1][1])
    naive = []
    for seed in range(60):
        y, X = _overlapping(n=2500, seed=seed)
        naive.append(ifg.ols_newey_west(y, X, 0)[1][1])
    assert np.mean(np.abs(t_hh) > 1.96) < 0.2
    assert np.mean(np.abs(t_no) > 1.96) < 0.15
    assert np.mean(np.abs(naive) > 1.96) > 0.4


def test_non_overlapping_detects_real_effect():
    y, X = _overlapping(n=6000, beta=3.0, seed=1)
    beta, t, n = ifg.non_overlapping_t(y, X, 21)
    assert n == len(y[::21]) and t[1] > 3


def _synthetic_panel(start="2005-06-01", end="2015-12-31", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    tickers = ["SPY", "^VIX", "^VIX3M", "HYG", "LQD", "TLT", "IWM"]
    common = np.cumsum(rng.normal(0, 0.01, n))
    close = {}
    for k, t in enumerate(tickers):
        own = np.cumsum(rng.normal(0, 0.008, n))
        close[t] = 100 * np.exp(0.5 * common * (1 if k % 2 == 0 else -1) + own)
    close["^VIX"] = 15 * np.exp(-2 * (common - pd.Series(common).rolling(60, min_periods=1).mean().to_numpy()) + 0.1 * rng.standard_normal(n))
    close["^VIX3M"] = close["^VIX"] * np.exp(0.05 + 0.03 * rng.standard_normal(n))
    frames = {"Close": pd.DataFrame(close, index=idx)}
    frames["High"] = frames["Close"] * np.exp(np.abs(rng.normal(0, 0.006, (n, len(tickers)))))
    frames["Low"] = frames["Close"] * np.exp(-np.abs(rng.normal(0, 0.006, (n, len(tickers)))))
    frames["Open"] = frames["Close"]
    frames["Volume"] = pd.DataFrame(rng.integers(1e6, 5e6, (n, len(tickers))).astype(float), index=idx, columns=tickers)
    return pd.concat(frames, axis=1)


def test_main_runs_end_to_end_on_synthetic_prices(monkeypatch, capsys):
    panel = _synthetic_panel()
    monkeypatch.setattr(ifg, "load_prices", lambda tickers, start, end, refresh=False: panel)
    monkeypatch.setattr(ifg, "START_DATE", "2006-06-01")
    monkeypatch.setattr(ifg, "END_DATE", "2016-01-01")
    monkeypatch.setattr(ifg, "FIRST_TEST_YEAR", 2013)
    monkeypatch.setattr(ifg, "DE_MAXITER", 3)
    monkeypatch.setattr(ifg, "DE_POPSIZE", 5)
    with pytest.raises(SystemExit) as stop:
        ifg.main(["--no-plot"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert "Hansen-Hodrick" in out and "Raw spin average" in out and "WALK-FORWARD" in out
