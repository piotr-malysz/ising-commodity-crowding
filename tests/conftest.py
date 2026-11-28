import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

TICKERS = ["SPY", "HYG", "LQD", "TLT", "^VIX", "IWM"]


def synthetic_yf_frame(start="2007-01-01", end="2016-12-31", seed=0) -> pd.DataFrame:
    """A frame with yfinance's (field, ticker) columns: a common market factor drives all assets and VIX."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    vol = np.empty(n)
    vol[0] = 0.01
    for t in range(1, n):
        vol[t] = np.clip(0.0002 + 0.97 * vol[t - 1] + 0.002 * rng.standard_normal(), 0.004, 0.04)
    mkt = vol * rng.standard_normal(n)
    betas = {"SPY": 1.0, "HYG": 0.4, "LQD": 0.1, "TLT": -0.3, "IWM": 1.2}
    fields = {f: {} for f in ("Open", "High", "Low", "Close", "Volume")}
    for tk, b in betas.items():
        r = b * mkt + 0.004 * rng.standard_normal(n)
        close = 100 * np.exp(np.cumsum(r))
        rng_hl = np.abs(rng.normal(0, vol, n)) + 0.002
        fields["Close"][tk] = close
        fields["Open"][tk] = close * np.exp(rng.normal(0, 0.002, n))
        fields["High"][tk] = close * np.exp(rng_hl)
        fields["Low"][tk] = close * np.exp(-rng_hl)
        fields["Volume"][tk] = 1e7 * (1 + 30 * vol) * np.exp(rng.normal(0, 0.2, n))
    vix = 100 * np.sqrt(252) * vol * np.exp(rng.normal(0, 0.05, n))
    for f in ("Open", "High", "Low", "Close"):
        fields[f]["^VIX"] = vix
    fields["Volume"]["^VIX"] = np.zeros(n)
    frames = {f: pd.DataFrame(cols, index=idx)[TICKERS] for f, cols in fields.items()}
    out = pd.concat(frames, axis=1)
    out.columns.names = ["Price", "Ticker"]
    return out


@pytest.fixture(scope="session")
def yf_frame():
    return synthetic_yf_frame()
