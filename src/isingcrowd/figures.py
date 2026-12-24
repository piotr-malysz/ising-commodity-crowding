"""The figures of the study, from the tables in results/ and the snapshots of the data."""
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from . import guard, study
from .config import DATA, FIGURES, MARKETS, RESULTS, SAMPLES, TARGET

INK, INK_SECONDARY, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, QUIET = "#2a78d6", "#eb6834", "#a3a19a"
DPI = 160


def _axes(width: float, height: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, height), facecolor=SURFACE, layout="constrained")
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    return fig, ax


def _save(fig, name: str) -> Path:
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=DPI)
    plt.close(fig)
    return FIGURES / name


def _weekly() -> tuple[pd.DataFrame, bool]:
    """Weekly books and crowd index of every scored sample, and whether the holdout is among them."""
    scored = guard.marker("holdout").exists()
    parts = [pd.read_csv(RESULTS / s / "weekly.csv", index_col="day", parse_dates=True)
             for s in ("research", *(["holdout"] if scored else []))]
    return pd.concat(parts), scored


def _holdout(ax, last: pd.Timestamp, scored: bool) -> None:
    if scored:
        start = pd.Timestamp(SAMPLES["holdout"].start)
        ax.axvspan(start, last, color=QUIET, alpha=0.13, linewidth=0)
        ax.text(start + (last - start) / 2, 0.985, "holdout", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, color=INK_SECONDARY)


def years(table: pd.DataFrame) -> Path:
    """The slope of H1 by calendar year with 90% intervals, and its average in each sample."""
    fig, ax = _axes(9, 4.2)
    table = table[table["weeks"] >= 40]                 # 2001 has 20 weeks
    error = 1.645 * (table["slope_bp"] / table["t"])
    ax.vlines(table["year"], table["slope_bp"] - error, table["slope_bp"] + error, color=QUIET, linewidth=1.6)
    ax.scatter(table["year"], table["slope_bp"], s=46, color=INK_SECONDARY, edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    for sample, color, label in (("research", BLUE, "research sample"), ("holdout", ORANGE, "holdout")):
        mean = pd.read_csv(RESULTS / sample / "verdicts.csv").set_index("hypothesis").loc["H1", "estimate"]
        when = table.loc[table["sample"] == sample, "year"]
        ax.plot([when.min() - 0.4, when.max() + 0.4], [mean, mean], color=color, linewidth=2.6, zorder=2,
                label=f"average of the {label}: {mean:+.0f} bp".replace("-", "\N{MINUS SIGN}"))
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK, borderaxespad=0.2)
    ax.set_xlim(2001.3, 2026.7)
    ax.set_xticks(range(2004, 2027, 4))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} bp".replace("-", "\N{MINUS SIGN}"))
    ax.set_title("What the most crowded market earned in four weeks against the middle of the ranking, by year",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, "by_year.png")


def books(weekly: pd.DataFrame, scored: bool) -> Path:
    """Sum of weekly returns after costs, each book scaled to 10% volatility by its research sample."""
    fig, ax = _axes(9, 4.4)
    end = pd.Timestamp(SAMPLES["research"].end)
    for name, color, label, width in (("momentum", QUIET, "momentum", 1.8),
                                      ("momentum, leaning", BLUE, "momentum that leans\nagainst the crowd", 2.2)):
        r = weekly[name].dropna()
        path = 100 * (r * TARGET / (r.loc[:end].std() * np.sqrt(52))).cumsum()
        ax.plot(path.index, path, color=color, linewidth=width, solid_joinstyle="round")
        ax.annotate(f"{label}: {path.iloc[-1]:+.0f}%", (path.index[-1], path.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlim(weekly.index[0], weekly.index[-1])
    _holdout(ax, weekly.index[-1], scored)
    ax.set_title("Sum of weekly returns after costs, 21 commodity futures, books at 10% volatility", loc="left",
                 fontsize=11, color=INK)
    return _save(fig, "books.png")


def index(weekly: pd.DataFrame, scored: bool) -> Path:
    """The crowd index: the average spin on a scale from 0 to 100."""
    fig, ax = _axes(9, 3.6)
    x = weekly["crowd_index"].dropna()
    ax.fill_between(x.index, 50, x, where=x >= 50, color=BLUE, alpha=0.30, linewidth=0, interpolate=True)
    ax.fill_between(x.index, 50, x, where=x <= 50, color=ORANGE, alpha=0.30, linewidth=0, interpolate=True)
    ax.plot(x.index, x, color=INK_SECONDARY, linewidth=0.9)
    ax.axhline(50, color=INK_SECONDARY, linewidth=0.8)
    ax.set_ylim(0, 100)
    ax.set_xlim(x.index[0], x.index[-1])
    ax.text(0.005, 0.95, "speculators have piled in", transform=ax.transAxes, fontsize=9, color=INK_SECONDARY, va="top")
    ax.text(0.005, 0.05, "speculators have fled", transform=ax.transAxes, fontsize=9, color=INK_SECONDARY)
    _holdout(ax, x.index[-1], scored)
    ax.set_title("Crowd index: average spin of the commodity markets, 50 when nothing is unusual", loc="left",
                 fontsize=11, color=INK)
    return _save(fig, "crowd_index.png")


def network(spins: pd.Series, w: np.ndarray, day: str) -> Path:
    """Markets on a circle: lines are couplings, circles are spins."""
    fig, ax = _axes(8.4, 7.6)
    ax.grid(False)
    ax.set_axis_off()
    names = list(spins.index)
    sector = [MARKETS[m].sector for m in names]
    place = np.arange(len(names)) + 0.7 * np.cumsum([0, *(a != b for a, b in pairwise(sector))])
    angle = np.pi / 2 - 2 * np.pi * place / (place[-1] + 1.7)
    x, y = np.cos(angle), np.sin(angle)
    for i, j in zip(*np.triu_indices(len(names), 1), strict=True):
        if abs(w[i, j]) > 0.05:
            t = np.linspace(0, 1, 40)[:, None]
            a, b = np.array([x[i], y[i]]), np.array([x[j], y[j]])
            bend = 0.45 * (a + b) / 2
            path = (1 - t) ** 2 * a + 2 * t * (1 - t) * bend + t**2 * b
            ax.plot(*path.T, color=BLUE if w[i, j] > 0 else ORANGE, linewidth=0.6 + 11 * abs(w[i, j]), alpha=0.42,
                    solid_capstyle="round", zorder=1)
    size = 60 + 340 * spins.abs().fillna(0)
    ax.scatter(x, y, s=size, c=np.where(spins >= 0, BLUE, ORANGE), edgecolor=SURFACE, linewidth=1.5, zorder=2)
    for k, m in enumerate(names):
        turn = np.degrees(angle[k])
        right = np.cos(angle[k]) >= -1e-9
        ax.text(1.09 * x[k], 1.09 * y[k], MARKETS[m].name, rotation=turn if right else turn + 180,
                rotation_mode="anchor", ha="left" if right else "right", va="center", fontsize=9.5, color=INK)
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-2.12, 1.62)
    ax.set_aspect("equal")
    ax.set_title(f"The crowd as an Ising network, report of {day}", loc="left", fontsize=11, color=INK)
    for row, text in enumerate(("circles: spins, larger when positions are further from usual",
                                "lines: couplings, wider when stronger",
                                "blue: longer than usual, or markets that go together",
                                "orange: shorter than usual, or markets that go apart")):
        ax.text(-1.5, -1.78 - 0.105 * row, text, fontsize=9, color=INK_SECONDARY)
    return _save(fig, "network.png")


def study_figures(folder: Path = DATA) -> list[Path]:
    weekly, scored = _weekly()
    p = study.load(SAMPLES["holdout" if scored else "research"].end, folder=folder)
    last = p.all_spins.iloc[-1]
    paths = [books(weekly, scored), network(last, p.couplings[max(p.couplings)], str(last.name.date())),
             index(weekly, scored)]
    slopes = RESULTS / "after" / "by_year.csv"
    return [*paths, years(pd.read_csv(slopes))] if slopes.exists() else paths
