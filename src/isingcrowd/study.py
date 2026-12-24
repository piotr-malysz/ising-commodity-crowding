"""The hypotheses on one sample. Research can be rerun; the holdout is scored once."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import books, data, guard, ising, positions, prices, stats
from .config import (
    DATA,
    FIRST_YEAR,
    HOLDOUT_WEEKS,
    HORIZON,
    LEVEL,
    MARKETS,
    MIN_YEAR,
    PLACEBO,
    RESULTS,
    SAMPLES,
    SEED,
    TARGET,
    THREE_YEARS,
    TRADED,
    YEAR,
)

LAGS = {1: 4, HORIZON: 2 * HORIZON}         # Newey-West lags by horizon in weeks
MONTH_SESSIONS = 20
PP = 100 * TARGET * np.sqrt(HORIZON / 52)   # one standard deviation of a four-week return in pp, book at 10% a year


@dataclass
class Panel:
    """Everything known on each trading day of the books, and the returns that followed."""
    days: pd.DatetimeIndex
    daily: pd.DataFrame         # returns of the front contracts, session by session
    week: pd.DataFrame          # returns from one trading day to the next
    vol: pd.DataFrame
    past: dict[str, pd.DataFrame]       # returns of the past month, quarter and year, price change over three years
    crowding: pd.DataFrame
    usual: pd.DataFrame
    spin: pd.DataFrame
    field: pd.DataFrame
    all_spins: pd.DataFrame     # every market by week of the report, also those without prices
    all_fields: pd.DataFrame
    ising: pd.DataFrame
    couplings: dict[int, np.ndarray]


def load(end: str, kind: str = "legacy", folder: Path = DATA, delay: int = 0) -> Panel:
    """The inputs with nothing after ``end``; ``delay`` holds the positions back by further weeks."""
    close = data.closes(end, folder)
    daily, days = prices.returns(close), prices.trading_days(close)
    week = prices.weekly(daily, days)
    share, reported = positions.lean(data.reports(kind, end, folder))
    spins = positions.spins(share)
    fields, by_year, couplings = ising.walk_forward(spins, FIRST_YEAR, share.index[-1].year)

    def known(table):
        return positions.as_known(table, reported, days)[TRADED].shift(delay)

    level = np.log(close.reindex(days, method="ffill"))
    past = {"month": week.rolling(HORIZON).sum(), "quarter": week.rolling(13).sum(),
            "year": week.rolling(YEAR, min_periods=MIN_YEAR).sum(), "three years": level.diff(THREE_YEARS)}
    return Panel(days, daily, week, prices.volatility(daily, days), past, known(positions.crowding(share)),
                 known(positions.usual(share)), known(spins), known(fields), spins, fields, by_year, couplings)


def _cut(table, start: str):
    return table.loc[table.index >= pd.Timestamp(start)]


def where(p: Panel, start: str, markets: list[str] | None = None) -> pd.DataFrame:
    """H1 and H4: returns across markets on the rank of crowding, at equal momentum.

    Slopes in basis points for a market at 10% volatility, from the middle rank to the most crowded market."""
    cols = markets or TRADED
    ok = books.complete(p.crowding[cols], p.usual[cols], p.past["year"][cols], p.vol[cols])
    x = {"crowding": p.crowding, "momentum": p.past["year"], "usual lean": p.usual, "past month": p.past["month"]}
    models = {"main": list(x), "with the past quarter": [*x, "past quarter"], "with the field": [*x, "field"]}
    x |= {"past quarter": p.past["quarter"], "field": p.field}
    ranks = {name: books.rank(table[cols].where(ok)) for name, table in x.items()}
    rows = []
    for h in LAGS:
        y = _cut((TARGET * books.ahead(p.week[cols], h) / p.vol[cols]).where(ok), start)
        for model, names in models.items():
            table, _ = stats.fama_macbeth(1e4 * y, {n: ranks[n] for n in names}, LAGS[h])
            rows += [{"weeks_ahead": h, "model": model, "variable": n, "slope_bp": r.slope, "t": r.t, "weeks": r.weeks}
                     for n, r in table.iterrows()]
    return pd.DataFrame(rows)


def strategies(p: Panel) -> dict[str, pd.DataFrame]:
    """Sides of the books whose crowding is measured: momentum and value by halves, trend by the sign of the year."""
    ok = books.complete(p.crowding, p.past["year"], p.vol, p.past["three years"])
    return {"momentum": books.halves(p.past["year"].where(ok)), "value": books.halves(-p.past["three years"].where(ok)),
            "trend": np.sign(p.past["year"]).where(ok)}


def when(p: Panel, start: str) -> pd.DataFrame:
    """H2 and H6: the next four weeks of a strategy on its crowding, plain or by the field of the coupled markets.

    Slopes in pp over four weeks for a book at 10% volatility, per standard deviation of the past three years."""
    rows, ys, zs = [], {}, {}
    for name, side in strategies(p).items():
        w = side / p.vol if name == "trend" else side
        w = w.div(w.abs().sum(axis=1), axis=0)
        y = _cut((w * books.ahead(p.week)).sum(axis=1, min_count=1), start)
        ys[name] = PP * y / y.std()
        for measure, table in (("crowding", p.crowding), ("field", p.field)):
            zs[measure, name] = _cut(positions.standard((side * table).mean(axis=1)), start)
            r = stats.regress(ys[name], zs[measure, name].to_frame("z"), LAGS[HORIZON]).loc["z"]
            rows.append({"strategy": name, "measure": measure, "slope_pp": r.slope, "t": r.t, "weeks": r.weeks})
    both = ("momentum", "value")
    for measure in ("crowding", "field"):
        r = stats.pooled({n: ys[n] for n in both}, {n: zs[measure, n] for n in both}, LAGS[HORIZON])
        rows.append({"strategy": "momentum and value", "measure": measure, "slope_pp": r["slope"], "t": r["t"],
                     "weeks": r["weeks"]})
    return pd.DataFrame(rows)


def lean_books(p: Panel, markets: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Weights of the momentum book, of the book against the crowd, and of momentum that leans against it."""
    cols = markets or TRADED
    ok = books.complete(p.crowding[cols], p.past["year"][cols], p.vol[cols])
    momentum, crowd = (books.rank(t[cols].where(ok)) for t in (p.past["year"], p.crowding))
    pull = books.rank(p.field[cols].where(ok))
    signals = {"momentum": momentum, "against the crowd": -crowd, "momentum, leaning": momentum - crowd,
               "momentum, leaning on the field": momentum - pull}
    return {name: books.weights(s, p.vol[cols]) for name, s in signals.items()}


def _live(p: Panel, w: pd.DataFrame, start: str) -> pd.DatetimeIndex:
    """Trading days with a book and a week of returns after it."""
    held = w.abs().sum(axis=1) > 0
    return p.days[held & (p.days >= pd.Timestamp(start)) & p.week.shift(-1).notna().any(axis=1)]


def money(p: Panel, start: str, markets: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H3: books after costs, and the change that leaning makes to momentum; also the weekly returns."""
    week, series, rows = p.week[markets or TRADED], {}, []
    for name, w in lean_books(p, markets).items():
        t = _live(p, w, start)
        series[name], gross = books.result(w, week).loc[t], books.result(w, week, cost=False).loc[t]
        scale = TARGET / (series[name].std() * np.sqrt(52))
        path = (scale * series[name]).cumsum()
        rows.append({"book": name, "sharpe": stats.sharpe(series[name]), "sharpe_gross": stats.sharpe(gross),
                     "return_pct": 5200 * scale * series[name].mean(), "worst_fall_pct":
                     100 * float((path.cummax().clip(lower=0) - path).max()),
                     "turnover": 52 * scale * float(w.diff().abs().sum(axis=1).loc[t].mean()),
                     "leverage": scale * float(w.abs().sum(axis=1).loc[t].mean()), "weeks": len(t)})
    out = pd.DataFrame(rows).set_index("book")
    for name in ("momentum, leaning", "momentum, leaning on the field"):
        for key, value in stats.sharpe_change(series[name], series["momentum"]).items():
            out.loc[name, key] = value
    return out.reset_index(), pd.DataFrame(series)


def risk(p: Panel, start: str) -> pd.DataFrame:
    """H5: log volatility of a book over the next four weeks on the crowding of its positions, given past volatility."""
    ok = books.complete(p.crowding, p.past["year"], p.vol)
    trend = (np.sign(p.past["year"]).where(ok) / p.vol).div(ok.sum(axis=1), axis=0).fillna(0)
    rows = []
    for name, w in (("momentum", lean_books(p)["momentum"]), ("trend", trend)):
        held = w.reindex(p.daily.index, method="ffill").shift(1)
        d = (held * np.expm1(p.daily)).sum(axis=1)[held.abs().sum(axis=1) > 0]
        later = np.sqrt((d**2).rolling(MONTH_SESSIONS).mean()).shift(-MONTH_SESSIONS)
        before = np.sqrt((d**2).ewm(halflife=MONTH_SESSIONS, min_periods=MONTH_SESSIONS).mean())
        y, control = (np.log(x).reindex(p.days, method="ffill") for x in (later, before))
        y[y.index > d.index[-MONTH_SESSIONS - 1]] = np.nan
        for measure, table in (("crowding", p.crowding), ("field", p.field)):
            crowd = _cut((np.sign(w) * table).where(ok).mean(axis=1), start)
            x = pd.DataFrame({"crowd": crowd / crowd.std(), "before": control})
            r = stats.regress(_cut(y, start), x, LAGS[HORIZON]).loc["crowd"]
            rows.append({"book": name, "measure": measure, "slope_pct": 100 * r.slope, "t": r.t, "weeks": r.weeks})
    return pd.DataFrame(rows)


def rivals(spins: pd.DataFrame, first: int) -> dict[str, pd.DataFrame]:
    """Fields from plain averages of the other markets, all or of the same sector, with a slope from past years."""
    years = spins.index.year
    out = {}
    for name in ("average of all", "average of the sector"):
        guess = pd.DataFrame(np.nan, spins.index, spins.columns)
        for m in spins:
            peers = [n for n in spins if n != m and (name.endswith("all") or MARKETS[n].sector == MARKETS[m].sector)]
            mean = spins[peers].mean(axis=1).fillna(0)
            for year in range(first, years[-1] + 1):
                past = (years < year) & spins[m].notna()
                square = (mean[past] ** 2).sum()
                slope = (spins[m][past] * mean[past]).sum() / square if square > 0 else 0.0
                guess.loc[years == year, m] = slope * mean[years == year]
        out[name] = guess
    return out


def ties(p: Panel, start: str) -> pd.DataFrame:
    """H6: share of the squared spins that the field explains, against plain averages, with bootstrap intervals."""
    first = max(min(p.couplings), pd.Timestamp(start).year)
    spins = p.all_spins[p.all_spins.index.year >= first]
    guesses = {"field": p.all_fields} | rivals(p.all_spins, first)
    total = (spins**2).sum(axis=1).to_numpy()
    lost = {n: ((spins - g.loc[spins.index]) ** 2).sum(axis=1).to_numpy() for n, g in guesses.items()}
    rows, picks = [], stats.resamples(len(spins))
    for name, gap in lost.items():
        row = {"guess": name, "explained_pct": 100 * (1 - gap.sum() / total.sum()), "weeks": len(spins)}
        if name != "field":
            draws = 100 * (gap[picks].sum(axis=1) - lost["field"][picks].sum(axis=1)) / total[picks].sum(axis=1)
            row |= {"field_better_by": 100 * (gap.sum() - lost["field"].sum()) / total.sum(),
                    "lo90": np.quantile(draws, 0.05), "hi90": np.quantile(draws, 0.95)}
        rows.append(row)
    return pd.DataFrame(rows)


def next_moves(p: Panel, start: str) -> pd.DataFrame:
    """Does the crowd follow its neighbours? Change of each spin on the spin, the field and past price moves."""
    x = {"spin": p.spin, "field": p.field, "past month": p.past["month"] / p.vol, "past quarter":
         p.past["quarter"] / p.vol}
    rows = []
    for h in LAGS:
        table, _ = stats.fama_macbeth(_cut(p.spin.shift(-h) - p.spin, start), x, LAGS[h])
        rows += [{"weeks_ahead": h, "variable": n, "slope": r.slope, "t": r.t, "weeks": r.weeks}
                 for n, r in table.iterrows()]
    return pd.DataFrame(rows)


def crowd_index(spins: pd.DataFrame) -> pd.Series:
    """The magnetization of the model on a scale from 0 (speculators have fled every market) to 100."""
    return 50 * (1 + spins.mean(axis=1))


def index_test(p: Panel, start: str) -> pd.DataFrame:
    """Exploratory: the next weeks of all markets together on the crowd index, alone and next to past returns."""
    broad = (TARGET * p.week / p.vol.shift(1)).mean(axis=1)
    index = _cut(crowd_index(p.spin.where(p.crowding.notna())), start)
    rows = []
    for h in LAGS:
        y = _cut(sum(broad.shift(-k) for k in range(1, h + 1)), start)
        y = 100 * TARGET * np.sqrt(h / 52) * y / y.std()
        for control in (None, 13, YEAR):
            x = pd.DataFrame({"index": index / index.std()})
            if control:
                x["past"] = _cut(broad.rolling(control).sum(), start)
            r = stats.regress(y, x, LAGS[h]).loc["index"]
            rows.append({"weeks_ahead": h, "next_to": f"return of the past {control} weeks" if control else "nothing",
                         "slope_pp": r.slope, "t": r.t, "weeks": r.weeks})
    return pd.DataFrame(rows)


def _core(p: Panel, start: str) -> dict[str, float]:
    """The statistics of H1, H2, H6c and H3, for the placebo."""
    ok = books.complete(p.crowding, p.usual, p.past["year"], p.vol)
    tables = {"crowding": p.crowding, "momentum": p.past["year"], "usual lean": p.usual, "past month": p.past["month"]}
    y = _cut((TARGET * books.ahead(p.week) / p.vol).where(ok), start)
    slopes, _ = stats.fama_macbeth(y, {n: books.rank(t.where(ok)) for n, t in tables.items()}, LAGS[HORIZON])
    n = when(p, start).set_index(["strategy", "measure"])["t"]
    w = lean_books(p)
    t = _live(p, w["momentum"], start)
    sharpe = {name: stats.sharpe(books.result(w[name], p.week).loc[t]) for name in ("momentum", "momentum, leaning")}
    return {"H1": slopes.loc["crowding", "t"], "H2": n[("momentum and value", "crowding")],
            "H6c": n[("momentum and value", "field")], "H3": sharpe["momentum, leaning"] - sharpe["momentum"]}


def placebo(p: Panel, start: str, draws: int = PLACEBO) -> pd.DataFrame:
    """The same tests with every market given the positions of another one, drawn at random."""
    rng = np.random.default_rng(SEED)
    rows = []
    for _ in range(draws):
        order = rng.permutation(TRADED)
        crowding, usual, field = (t[order].set_axis(TRADED, axis=1) for t in (p.crowding, p.usual, p.field))
        rows.append(_core(replace(p, crowding=crowding, usual=usual, field=field), start))
    chance, actual = pd.DataFrame(rows), _core(p, start)
    out = []
    for name in chance:
        sign = 1 if name == "H3" else -1
        row = {"hypothesis": name, "statistic": "change in Sharpe" if name == "H3" else "t", "actual": actual[name],
               "placebo_mean": chance[name].mean(), "placebo_sd": chance[name].std(),
               "p_placebo": float((sign * chance[name] >= sign * actual[name]).mean()), "draws": draws}
        if name != "H3":
            row["rejected_at_5pct"] = float((chance[name] < -1.645).mean())
        out.append(row)
    return pd.DataFrame(out)


def _error(r) -> float:
    """Standard error behind a verdict, from its t-statistic or its 90% interval."""
    return r.estimate / r.t if pd.notna(r.t) else (r.hi90 - r.lo90) / 3.29


def power(v: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """Chance that each test passes on ``weeks`` new weeks if the effect stays as large as here."""
    rows = []
    for r in v[~v["hypothesis"].isin(["H6a", "H6b"])].itertuples():
        t = r.estimate / _error(r)
        rows.append({"hypothesis": r.hypothesis, "t_here": t, "weeks_here": r.weeks, "weeks_new": weeks,
                     "chance_to_pass": stats.power(t, r.weeks, weeks)})
    return pd.DataFrame(rows)


def together(research: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    """Both samples side by side: how far the holdout is from the research sample, and their average weighted by
    precision. The research sample shaped the tests, so the average flatters them."""
    rows = []
    for a, b in zip(research.itertuples(), holdout.itertuples(), strict=True):
        if a.hypothesis == "H6b":
            continue
        se = np.array([_error(a), _error(b)])
        both = np.average([a.estimate, b.estimate], weights=1 / se**2)
        rows.append({"hypothesis": a.hypothesis, "what": a.what, "unit": a.unit, "research": a.estimate,
                     "holdout": b.estimate, "t_of_the_change": (b.estimate - a.estimate) / np.hypot(*se), "both": both,
                     "t_of_both": both * np.sqrt((1 / se**2).sum())})
    return pd.DataFrame(rows)


def _verdict(value: float, sign: int, passed: bool) -> str:
    return "holds" if passed else "right sign, not proven" if sign * value > 0 else "wrong sign"


def verdicts(t: dict[str, pd.DataFrame], years: pd.DataFrame) -> pd.DataFrame:
    """One line per hypothesis: estimate, one-sided test at 5%, and the p-value from the placebo where there is one."""
    rows = []
    chance = t["placebo"].set_index("hypothesis")["p_placebo"]

    def by_t(name, what, value, unit, stat, sign, weeks):
        p = stats.one_sided(stat, sign)
        rows.append({"hypothesis": name, "what": what, "estimate": value, "unit": unit, "t": stat, "p": p,
                     "p_placebo": chance.get(name), "weeks": int(weeks), "verdict": _verdict(value, sign, p < LEVEL)})

    def by_interval(name, what, r, unit, value):
        rows.append({"hypothesis": name, "what": what, "estimate": value, "unit": unit, "lo90": r.lo90, "hi90": r.hi90,
                     "p_placebo": chance.get(name), "weeks": int(r.weeks), "verdict": _verdict(value, 1, r.lo90 > 0)})

    w = t["where"].set_index(["weeks_ahead", "model", "variable"])
    n = t["when"].set_index(["strategy", "measure"])
    r = w.loc[(HORIZON, "main", "crowding")]
    by_t("H1", "crowded markets earn less, at equal momentum", r.slope_bp, "bp in four weeks", r.t, -1, r.weeks)
    r = n.loc[("momentum and value", "crowding")]
    by_t("H2", "a crowded strategy earns less", r.slope_pp, "pp in four weeks", r.t, -1, r.weeks)
    r = t["money"].set_index("book").loc["momentum, leaning"]
    by_interval("H3", "momentum that leans against the crowd beats momentum after costs", r, "Sharpe ratio", r.change)
    r = w.loc[(HORIZON, "with the past quarter", "crowding")]
    by_t("H4", "positions say more than the price move of the past quarter", r.slope_bp, "bp in four weeks", r.t, -1,
         r.weeks)
    r = t["risk"].set_index(["book", "measure"]).loc[("momentum", "crowding")]
    by_t("H5", "a crowded book is more volatile over the next four weeks", r.slope_pct, "% of volatility", r.t, 1,
         r.weeks)
    for rival in ("average of all", "average of the sector"):
        r = t["ties"].set_index("guess").loc[rival]
        by_interval("H6a", f"the Ising field explains positions better than the {rival}", r, "pp of the squared spins",
                    r.field_better_by)
    top, last = years["largest_eigenvalue"].max(), years.iloc[-1]
    holds = last["largest_eigenvalue"] > last["placebo_95"] and top < 1
    rows.append({"hypothesis": "H6b", "what": "the ties are real, but the crowd does not hold itself up",
                 "estimate": top, "unit": "largest eigenvalue", "verdict": "holds" if holds else "does not hold"})
    r = n.loc[("momentum and value", "field")]
    by_t("H6c", "a strategy crowded by the Ising field earns less", r.slope_pp, "pp in four weeks", r.t, -1, r.weeks)
    columns = ["hypothesis", "what", "estimate", "unit", "t", "lo90", "hi90", "p", "p_placebo", "weeks", "verdict"]
    return pd.DataFrame(rows)[columns]


def robustness(p: Panel, end: str, start: str, folder: Path) -> pd.DataFrame:
    """H1, H2, H3 and H6c under other choices: traders, delay, markets, years."""
    rows = []

    def add(name, panel, begin=start, markets=None):
        w = where(panel, begin, markets).set_index(["weeks_ahead", "model", "variable"])
        w = w.loc[(HORIZON, "main", "crowding")]
        m = money(panel, begin, markets)[0].set_index("book").loc["momentum, leaning"]
        row = {"version": name, "H1_bp": w.slope_bp, "H1_t": w.t, "H3_change": m.change, "H3_lo90": m.lo90,
               "H3_hi90": m.hi90, "weeks": int(w.weeks)}
        if markets is None:
            n = when(panel, begin).set_index(["strategy", "measure"]).loc["momentum and value"]
            row |= {"H2_pp": n.slope_pp["crowding"], "H2_t": n.t["crowding"], "H6c_pp": n.slope_pp["field"],
                    "H6c_t": n.t["field"]}
        rows.append(row)

    add("main", p)
    managed = load(end, "managed", folder)
    first = managed.crowding.dropna(how="all").index[0]
    add("managed money only", managed)
    add("all speculators, in the years with managed money", p, max(pd.Timestamp(start), first))
    for weeks in (1, 3):
        add(f"positions known {weeks} week{'s' * (weeks > 1)} later", load(end, "legacy", folder, delay=weeks))
    for sector in dict.fromkeys(MARKETS[m].sector for m in TRADED):
        add(f"without {sector}", p, markets=[m for m in TRADED if MARKETS[m].sector != sector])
    return pd.DataFrame(rows)


def compute(sample: str, folder: Path = DATA) -> dict[str, pd.DataFrame]:
    """Every table of one sample."""
    s = SAMPLES[sample]
    p = load(s.end, folder=folder)
    years = p.ising[p.ising["year"] >= pd.Timestamp(s.start).year].reset_index(drop=True)
    last = int(years["year"].iloc[-1])
    past = p.all_spins[p.all_spins.index.year < last].dropna(how="all").to_numpy()
    chance = ising.placebo(past, years["penalty"].iloc[-1], PLACEBO, SEED)
    years.loc[years.index[-1], ["placebo_median", "placebo_95"]] = np.quantile(chance, [0.5, 0.95])
    names = list(p.all_spins)
    books_, weekly = money(p, s.start)
    weekly["crowd_index"] = crowd_index(p.spin.where(p.crowding.notna()))
    tables = {"where": where(p, s.start), "when": when(p, s.start), "money": books_, "risk": risk(p, s.start),
              "ties": ties(p, s.start), "ising": years, "placebo": placebo(p, s.start),
              "couplings": pd.DataFrame(p.couplings[last], names, names).rename_axis("market").reset_index(),
              "next_moves": next_moves(p, s.start), "index_exploratory": index_test(p, s.start),
              "robustness": robustness(p, s.end, s.start, folder),
              "weekly": weekly.rename_axis("day").reset_index()}
    tables["verdicts"] = verdicts(tables, years)
    if sample == "research":
        tables["power"] = power(tables["verdicts"], HOLDOUT_WEEKS)
    return tables


def run(sample: str, force: bool = False, reason: str = "", folder: Path = DATA) -> Path:
    guard.require_unscored(sample, force)
    tables = compute(sample, folder)
    research = RESULTS / "research" / "verdicts.csv"
    if sample == "holdout" and research.exists():
        tables["both_samples"] = together(pd.read_csv(research), tables["verdicts"])
    out = RESULTS / sample
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    guard.mark_scored(sample, note=reason)
    return out
