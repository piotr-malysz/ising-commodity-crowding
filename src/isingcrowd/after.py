"""Questions asked after the holdout was scored: where the change of sign in H1 comes from. They describe, they do not
test."""
from pathlib import Path

import pandas as pd

from . import books, guard, stats, study
from .config import DATA, HORIZON, MARKETS, RESULTS, SAMPLES, TARGET

LAGS = study.LAGS[HORIZON]
CONTROLS = {"none": (), "momentum": ("momentum",), "usual lean": ("usual lean",), "past month": ("past month",),
            "all three, as in H1": ("momentum", "usual lean", "past month")}


def inputs(p: study.Panel, start: str) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The ranks of H1 and the returns of the next four weeks, in basis points for a market at 10% volatility."""
    ok = books.complete(p.crowding, p.usual, p.past["year"], p.vol)
    y = 1e4 * (TARGET * books.ahead(p.week) / p.vol).where(ok)
    y = y[y.index >= pd.Timestamp(start)]
    x = {"crowding": p.crowding, "momentum": p.past["year"], "usual lean": p.usual, "past month": p.past["month"]}
    return {name: books.rank(table.where(ok)).loc[y.index] for name, table in x.items()}, y


def controls(x: dict[str, pd.DataFrame], y: pd.DataFrame) -> pd.DataFrame:
    """The slope on crowding next to different controls."""
    rows = []
    for name, extra in CONTROLS.items():
        r = stats.fama_macbeth(y, {n: x[n] for n in ("crowding", *extra)}, LAGS)[0].loc["crowding"]
        rows.append({"controls": name, "slope_bp": r.slope, "t": r.t, "weeks": int(r.weeks)})
    return pd.DataFrame(rows)


def by_year(x: dict[str, pd.DataFrame], y: pd.DataFrame) -> pd.DataFrame:
    """The slope of H1 in each calendar year."""
    rows = []
    for year, part in y.groupby(y.index.year):
        r = stats.fama_macbeth(part, x, LAGS)[0].loc["crowding"]
        rows.append({"year": year, "slope_bp": r.slope, "t": r.t, "weeks": int(r.weeks)})
    return pd.DataFrame(rows)


def by_market(x: dict[str, pd.DataFrame], y: pd.DataFrame) -> pd.DataFrame:
    """What each market adds to the slope without controls; the average over markets is that slope."""
    rank = x["crowding"].where(y.notna())
    part = (rank * y.sub(y.mean(axis=1), axis=0)).mean() / (rank**2).mean(axis=1).mean()
    return pd.DataFrame({"market": [MARKETS[m].name for m in part.index],
                         "sector": [MARKETS[m].sector for m in part.index], "slope_bp": part.to_numpy()})


def thirds(x: dict[str, pd.DataFrame], y: pd.DataFrame) -> pd.DataFrame:
    """Average return over four weeks of the most crowded third of the markets, the middle and the least crowded."""
    place = x["crowding"].where(y.notna()).rank(axis=1, pct=True)
    groups = {"most crowded": place > 2 / 3, "middle": (place > 1 / 3) & (place <= 2 / 3), "least crowded":
              place <= 1 / 3}
    return pd.DataFrame([{"third": name, "return_bp": y.where(here).mean(axis=1).mean()}
                         for name, here in groups.items()])


def run(folder: Path = DATA) -> Path:
    """Writes every table for both samples to results/after/."""
    guard.require_scored("holdout")
    samples = {name: inputs(study.load(s.end, folder=folder), s.start) for name, s in SAMPLES.items()}
    out = RESULTS / "after"
    out.mkdir(parents=True, exist_ok=True)
    for table in (controls, by_year, by_market, thirds):
        both = pd.concat([table(x, y).assign(sample=name) for name, (x, y) in samples.items()])
        both.to_csv(out / f"{table.__name__}.csv", index=False, float_format="%.6g")
    return out
