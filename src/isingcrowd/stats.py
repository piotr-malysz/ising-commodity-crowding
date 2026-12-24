"""Regressions with Newey-West errors, Fama-MacBeth slopes, block bootstrap."""
import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import BLOCK, DRAWS, SEED


def _long_run(u: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West sum of autocovariances of the columns of u."""
    total = u.T @ u
    for k in range(1, lags + 1):
        cross = u[k:].T @ u[:-k]
        total += (1 - k / (lags + 1)) * (cross + cross.T)
    return total


def regress(y: pd.Series, x: pd.DataFrame, lags: int) -> pd.DataFrame:
    """Slopes of y on the columns of x (a constant is added) with Newey-West t-statistics."""
    both = pd.concat([y.rename("y"), x], axis=1, sort=True).dropna()
    a = np.column_stack([np.ones(len(both)), both[x.columns]])
    inverse = np.linalg.inv(a.T @ a)
    b = inverse @ a.T @ both["y"].to_numpy()
    u = a * (both["y"].to_numpy() - a @ b)[:, None]
    se = np.sqrt(np.diag(inverse @ _long_run(u, lags) @ inverse))
    return pd.DataFrame({"slope": b[1:], "t": b[1:] / se[1:], "weeks": len(both)}, index=x.columns)


def pooled(y: dict[str, pd.Series], x: dict[str, pd.Series], lags: int) -> dict[str, float]:
    """One slope for several books together: each book's return on its own regressor, with one coefficient for all."""
    names = list(y)
    d = pd.concat([y[n].rename(("y", n)) for n in names] + [x[n].rename(("x", n)) for n in names], axis=1,
                  sort=True).dropna()
    d = d - d.mean()
    square = sum(d[("x", n)] ** 2 for n in names)
    b = sum(d[("y", n)] * d[("x", n)] for n in names).sum() / square.sum()
    u = sum((d[("y", n)] - b * d[("x", n)]) * d[("x", n)] for n in names).to_numpy()[:, None]
    return {"slope": b, "t": b * square.sum() / math.sqrt(_long_run(u, lags)[0, 0]), "weeks": len(d)}


def fama_macbeth(y: pd.DataFrame, x: dict[str, pd.DataFrame], lags: int, at_least: int = 10
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A regression across markets in every week: mean slopes with Newey-West t-statistics, and the weekly slopes."""
    names, slopes = list(x), {}
    values = {name: table.reindex_like(y).to_numpy() for name, table in x.items()}
    target = y.to_numpy()
    for i, day in enumerate(y.index):
        a = np.column_stack([values[name][i] for name in names])
        ok = ~np.isnan(target[i]) & ~np.isnan(a).any(axis=1)
        if ok.sum() >= at_least:
            slopes[day] = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), a[ok]]), target[i][ok], rcond=None)[0][1:]
    s = pd.DataFrame.from_dict(slopes, orient="index", columns=names)
    mean = s.mean()
    se = np.sqrt(np.diag(_long_run((s - mean).to_numpy(), lags))) / len(s)
    return pd.DataFrame({"slope": mean, "t": mean / se, "weeks": len(s)}), s


def one_sided(t: float, sign: int) -> float:
    """p-value of a t-statistic when the hypothesis gives the sign."""
    return float(norm.sf(sign * t))


def power(t: float, weeks: int, new_weeks: int, level: float = 0.05) -> float:
    """Chance that a new sample passes a one-sided test if the effect is as large as in the old one."""
    return float(norm.cdf(abs(t) * math.sqrt(new_weeks / weeks) - norm.ppf(1 - level)))


def sharpe(x, axis=None):
    """Sharpe ratio a year of weekly excess returns."""
    return math.sqrt(52) * np.mean(x, axis=axis) / np.std(x, axis=axis)


def resamples(n: int, block: int = BLOCK, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """Circular block bootstrap: ``draws`` rows of ``n`` positions."""
    starts = np.random.default_rng(seed).integers(0, n, (draws, math.ceil(n / block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def sharpe_change(new: pd.Series, old: pd.Series, level: float = 0.90) -> dict[str, float]:
    """Change in the Sharpe ratio with a block bootstrap interval; both books are resampled in the same weeks."""
    a, b = new.to_numpy(), old.to_numpy()
    rows = resamples(len(a))
    draws = sharpe(a[rows], axis=1) - sharpe(b[rows], axis=1)
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return {"change": sharpe(a) - sharpe(b), "lo90": float(lo), "hi90": float(hi), "p": float((draws <= 0).mean())}
