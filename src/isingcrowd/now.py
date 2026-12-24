"""Where the crowd stands in the latest report, market by market."""
import pandas as pd

from . import data, ising, positions
from .config import MARKETS, REPORTS_FROM
from .study import crowd_index

CROWDED = 0.5       # size of a spin that is worth a line of its own


def table(reports: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp, float, float]:
    """One row a market, the date of the report, the crowd index and the largest eigenvalue of the couplings."""
    share, dates = positions.lean(reports)
    spins = positions.spins(share)
    fields, by_year, _ = ising.walk_forward(spins, share.index[-1].year, share.index[-1].year)
    last = share.index[-1]
    out = pd.DataFrame({
        "market": {m: MARKETS[m].name for m in share},
        "lean, % of open interest": 100 * share.loc[last],
        "past year": 100 * positions.usual(share).shift(1).loc[last],
        "spin": spins.loc[last],
        "field": fields.loc[last],
    })
    out["crowd"] = ["piled in" if s > CROWDED else "fled" if s < -CROWDED else "" for s in out["spin"]]
    return (out.sort_values("spin", ascending=False), dates.loc[last], float(crowd_index(spins).loc[last]),
            float(by_year["largest_eigenvalue"].iloc[-1]))


def report(folder=data.DATA) -> str:
    """Downloads the reports published so far and prints the table. Since December 2026 there are two a week; the
    later one stands for its week."""
    today = pd.Timestamp.today().date().isoformat()
    path = data.snapshot(data.path("cftc_legacy", REPORTS_FROM, today, folder),
                         lambda: data.download_reports("legacy", REPORTS_FROM, today))
    rows, day, index, mode = table(data.read_reports(path))
    lines = rows.to_string(index=False, float_format=lambda x: f"{x:.2f}")
    return (f"Positions of {day.date()}, futures only, non-commercial traders\n\n{lines}\n\n"
            f"Crowd index: {index:.0f} of 100 (50: nothing unusual). Largest eigenvalue of the couplings: {mode:.2f}.\n"
            "spin: +1 when speculators have piled in, -1 when they have fled; field: what the coupled markets say.")
