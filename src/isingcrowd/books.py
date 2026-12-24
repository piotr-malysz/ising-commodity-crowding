"""Books of commodity futures: signals, weights and returns after costs."""
import numpy as np
import pandas as pd

from .config import COST_BP, HORIZON, MARKETS, MIN_MARKETS, ROLLS, TARGET


def rank(x: pd.DataFrame) -> pd.DataFrame:
    """Rank across markets each week, centred: from about -1 for the lowest to about 1 for the highest."""
    r = x.rank(axis=1)
    return 2 * r.sub(r.mean(axis=1), axis=0).div(r.count(axis=1), axis=0)


def halves(x: pd.DataFrame) -> pd.DataFrame:
    """+1 for the upper half of the markets, -1 for the lower half."""
    return (2.0 * (x.rank(axis=1, pct=True) > 0.5) - 1).where(x.notna())


def complete(*tables: pd.DataFrame) -> pd.DataFrame:
    """Where every table has a value, in weeks with at least MIN_MARKETS such markets."""
    ok = tables[0].notna()
    for table in tables[1:]:
        ok &= table.notna()
    return ok & np.broadcast_to((ok.sum(axis=1) >= MIN_MARKETS).to_numpy()[:, None], ok.shape)


def weights(signal: pd.DataFrame, vol: pd.DataFrame) -> pd.DataFrame:
    """Notional per market: the same risk for the same signal, held for HORIZON weeks in equal parts."""
    w = (TARGET * signal / vol).div(signal.abs().sum(axis=1), axis=0)
    return w.fillna(0).rolling(HORIZON, min_periods=1).mean()


def costs(w: pd.DataFrame) -> pd.Series:
    """Cost of the week that starts with these weights: trading to get there and the contracts rolled during it."""
    rate = pd.Series({m: COST_BP[MARKETS[m].sector] / 1e4 for m in w})
    rolled = pd.Series({m: 2 * ROLLS[MARKETS[m].sector] / 52 for m in w})
    traded = w.diff().abs()
    traded.iloc[0] = w.iloc[0].abs()
    return (traded * rate).sum(axis=1) + (w.abs() * rolled * rate).sum(axis=1)


def result(w: pd.DataFrame, week: pd.DataFrame, cost: bool = True) -> pd.Series:
    """Return of the week after each trading day, net of costs, dated by the trading day."""
    gross = (w * np.expm1(week.shift(-1))).sum(axis=1)
    return gross - costs(w) if cost else gross


def ahead(week: pd.DataFrame, weeks: int = HORIZON) -> pd.DataFrame:
    """Log return over the next ``weeks`` weeks."""
    return sum(week.shift(-k) for k in range(1, weeks + 1))
