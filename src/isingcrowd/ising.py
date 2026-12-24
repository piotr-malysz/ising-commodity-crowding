"""A mean-field Ising model of the crowd: each market's spin answers to the spins of the markets coupled to it.

    m_i = tanh(sum_j W_ij s_j)

The couplings W are symmetric and have no diagonal. They minimize the mean squared gap between spins and their fields
m, plus an L1 penalty that keeps weak couplings at zero. A market without a spin in some week gives no pull and is not
fitted in that week."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import PENALTIES, YEAR

SMOOTH = 1e-6       # |w| is replaced by sqrt(w^2 + SMOOTH), so that a gradient method can be used


def fit(spins: np.ndarray, penalty: float, start: np.ndarray | None = None) -> np.ndarray:
    """Couplings from past spins (weeks x markets, NaN where a market has none)."""
    seen = ~np.isnan(spins)
    s = np.where(seen, spins, 0.0)
    n = s.shape[1]
    upper = np.triu_indices(n, 1)
    count = seen.sum()

    def loss(p):
        w = np.zeros((n, n))
        w[upper] = p
        w += w.T
        m = np.tanh(s @ w)
        gap = np.where(seen, m - s, 0.0)
        pull = s.T @ (2 * gap * (1 - m**2)) / count
        size = np.sqrt(p**2 + SMOOTH)
        return (gap**2).sum() / count + penalty / n * size.sum(), (pull + pull.T)[upper] + penalty / n * p / size

    x0 = np.zeros(len(upper[0])) if start is None else start[upper]
    best = minimize(loss, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 4000}).x
    w = np.zeros((n, n))
    w[upper] = np.where(np.abs(best) < 10 * np.sqrt(SMOOTH), 0.0, best)
    return w + w.T


def field(spins: np.ndarray, w: np.ndarray) -> np.ndarray:
    """What the other markets' positions say about each market, between -1 and 1."""
    return np.tanh(np.nan_to_num(spins) @ w)


def strongest_mode(w: np.ndarray) -> float:
    """Largest eigenvalue of the couplings. Above 1 the mean-field crowd can stay on one side without news."""
    return float(np.linalg.eigvalsh(w)[-1])


def errors(spins: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """Squared gaps between spins and fields, and squared spins: one minus their ratio is the share explained."""
    ok = ~np.isnan(spins)
    return float(((spins - m)[ok] ** 2).sum()), float((spins[ok] ** 2).sum())


def walk_forward(spins: pd.DataFrame, first: int, last: int
                 ) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, np.ndarray]]:
    """Fields of each year from couplings fitted on the reports of all years before it.

    The penalty is chosen on the past as well: the one whose couplings would have explained best the year after each
    fit, over all earlier years. Trials start once there is a year of spins to fit, the fields a year later. Returns the
    fields, one row of diagnostics a year, and the couplings by year."""
    years = spins.index.year
    fields, rows, couplings = pd.DataFrame(np.nan, spins.index, spins.columns), [], {}
    lost, last_fit = dict.fromkeys(PENALTIES, 0.0), dict.fromkeys(PENALTIES)
    weeks = spins.notna().any(axis=1).groupby(years).sum().cumsum()
    trials = next(year + 1 for year in weeks.index if weeks[year] >= YEAR)
    for year in range(trials, last + 1):
        past, now = spins[years < year].to_numpy(), spins[years == year].to_numpy()
        for penalty in PENALTIES:
            last_fit[penalty] = fit(past, penalty, last_fit[penalty])
        if year >= max(first, trials + 1):
            best = min(PENALTIES, key=lost.get)
            w = couplings[year] = last_fit[best]
            m = fields.loc[years == year] = field(now, w)
            ties = np.abs(w[np.triu_indices(len(w), 1)])
            gap, total = errors(now, m)
            gap_past, total_past = errors(past, field(past, w))
            rows.append({"year": year, "penalty": best, "largest_eigenvalue": strongest_mode(w),
                         "couplings": int((ties > 0.05).sum()), "possible": len(ties),
                         "explained_past": 1 - gap_past / total_past, "explained_year": 1 - gap / total})
        for penalty in PENALTIES:
            lost[penalty] += errors(now, field(now, last_fit[penalty]))[0]
    return fields, pd.DataFrame(rows), couplings


def placebo(spins: np.ndarray, penalty: float, draws: int, seed: int) -> np.ndarray:
    """Largest eigenvalues when every market keeps its own history but the histories are shifted against each other."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        moved = np.column_stack([np.roll(column, rng.integers(52, len(column) - 52)) for column in spins.T])
        out.append(strongest_mode(fit(moved, penalty)))
    return np.array(out)
