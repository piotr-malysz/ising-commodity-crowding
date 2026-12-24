import numpy as np
import pandas as pd
import pytest

from isingcrowd import data
from isingcrowd.config import MARKETS, PRICES_FROM, PRICES_TO, REPORTS_FROM, REPORTS_TO, TRADED
from isingcrowd.data import path


def write_snapshots(folder, end="2019-12-31", crowd_cost=0.0, seed=11):
    """Random markets under the names of the real files. Speculators' positions wander; with ``crowd_cost`` a market
    loses that many volatilities a week when their lean is one standard deviation above zero."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(REPORTS_FROM, end, freq="W-TUE")
    lean = {}
    for m in MARKETS:
        x = np.zeros(len(weeks))
        for t in range(1, len(weeks)):
            x[t] = 0.93 * x[t - 1] + 0.05 * rng.standard_normal()
        lean[m] = np.clip(x, -0.9, 0.9)
    rows = [{"report": d.date(), "code": MARKETS[m].code, "open_interest": 100000,
             "long": round(50000 * (1 + lean[m][k])), "short": round(50000 * (1 - lean[m][k]))}
            for k, d in enumerate(weeks) for m in MARKETS]
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(path("cftc_legacy", REPORTS_FROM, REPORTS_TO, folder), index=False)
    table[pd.to_datetime(table["report"]) >= "2006-06-13"].to_csv(
        path("cftc_managed", REPORTS_FROM, REPORTS_TO, folder), index=False)
    days = pd.bdate_range("2000-06-01", end)
    for m in TRADED:
        known = pd.Series(lean[m] / lean[m].std(), weeks + pd.Timedelta(days=6)).reindex(days, method="ffill").fillna(0)
        daily = 0.012 * (rng.standard_normal(len(days)) - crowd_cost / np.sqrt(5) * known.shift(1).fillna(0).to_numpy())
        close = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(daily))}, index=days.rename("Date"))
        close.to_csv(path(MARKETS[m].ticker, PRICES_FROM, PRICES_TO, folder))


@pytest.fixture(scope="session")
def quiet(tmp_path_factory):
    """Positions that say nothing about returns."""
    folder = tmp_path_factory.mktemp("quiet")
    write_snapshots(folder)
    return folder


@pytest.fixture(scope="session")
def costly(tmp_path_factory):
    """Crowded markets that lose money."""
    folder = tmp_path_factory.mktemp("costly")
    write_snapshots(folder, crowd_cost=0.25)
    return folder


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test asked for a download")

    monkeypatch.setattr(data, "download_reports", refuse)
    monkeypatch.setattr(data, "download_prices", refuse)
