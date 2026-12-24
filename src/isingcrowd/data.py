"""Speculators' positions from the CFTC and front futures prices from Yahoo Finance, kept as snapshots."""
import hashlib
import json
import logging
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from .config import DATA, MARKETS, PRICES_FROM, PRICES_TO, REPORTS_FROM, REPORTS_TO, TRADED

log = logging.getLogger(__name__)
CFTC = "https://publicreporting.cftc.gov/resource/{resource}.json?"
# futures only: the report from 1986 with its non-commercial traders, and the finer one from 2006 with managed money
REPORTS = {
    "legacy": ("6dca-aqww", "noncomm_positions_long_all", "noncomm_positions_short_all"),
    "managed": ("72hh-3qpy", "m_money_positions_long_all", "m_money_positions_short_all"),
}


def download_reports(kind: str, start: str, end: str) -> pd.DataFrame:
    """Long, short and open interest of one group of traders, one row a market and report."""
    resource, long, short = REPORTS[kind]
    day, code, page, rows = "report_date_as_yyyy_mm_dd", "cftc_contract_market_code", 20000, []
    codes = ",".join(f"'{m.code}'" for m in MARKETS.values())
    while True:
        query = {"$select": f"{day},{code},open_interest_all,{long},{short}", "$order": f"{day},{code}",
                 "$where": f"{code} in({codes}) and {day} between '{start}' and '{end}'",
                 "$limit": page, "$offset": len(rows)}
        with urllib.request.urlopen(CFTC.format(resource=resource) + urllib.parse.urlencode(query),
                                    timeout=180) as answer:
            batch = json.load(answer)
        rows += batch
        if len(batch) < page:
            break
    table = pd.DataFrame(rows).rename(columns={day: "report", code: "code", "open_interest_all": "open_interest",
                                               long: "long", short: "short"})
    table["report"] = pd.to_datetime(table["report"]).dt.date
    return table.drop_duplicates(["report", "code"], keep="last")[["report", "code", "open_interest", "long", "short"]]


def download_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    after = (pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat()
    frame = yf.Ticker(ticker).history(start=start, end=after, auto_adjust=False)
    if frame.empty:
        raise ValueError(f"No data returned for {ticker} between {start} and {end}")
    frame.index = frame.index.tz_localize(None).normalize().rename("Date")
    return frame[["Close"]]


def path(name: str, start: str, end: str, folder: Path) -> Path:
    return Path(folder) / f"{name.replace('=', '_')}_{start}_{end}.csv"


def snapshot(file: Path, download) -> Path:
    """The file, downloaded on first use."""
    if not file.exists():
        log.info("Downloading %s", file)
        frame = download()
        file.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(file, index=frame.index.name == "Date")
    return file


def read_reports(file: Path) -> pd.DataFrame:
    table = pd.read_csv(file, dtype={"code": str}, parse_dates=["report"])
    table["market"] = table["code"].map({m.code: key for key, m in MARKETS.items()})
    return table


def reports(kind: str, end: str, folder: Path = DATA) -> pd.DataFrame:
    """One report type with nothing after ``end``: a run on the research sample cannot see the holdout."""
    table = read_reports(snapshot(path(f"cftc_{kind}", REPORTS_FROM, REPORTS_TO, folder),
                                  lambda: download_reports(kind, REPORTS_FROM, REPORTS_TO)))
    return table[table["report"] <= pd.Timestamp(end)]


def closes(end: str, folder: Path = DATA) -> pd.DataFrame:
    """Closes of the front contracts, nothing after ``end``. Weekends and prices at or below zero are left out."""
    columns = {}
    for market in TRADED:
        ticker = MARKETS[market].ticker
        file = snapshot(path(ticker, PRICES_FROM, PRICES_TO, folder),
                        lambda t=ticker: download_prices(t, PRICES_FROM, PRICES_TO))
        close = pd.read_csv(file, index_col="Date", parse_dates=True)["Close"].loc[:end].dropna()
        columns[market] = close[(close > 0) & (close.index.dayofweek < 5)]
    return pd.DataFrame(columns)


def snapshots(folder: Path = DATA) -> pd.DataFrame:
    """Every file the study reads: source, first and last day, rows and SHA-256. Downloads what is missing."""
    for kind in REPORTS:
        reports(kind, REPORTS_TO, folder)
    closes(PRICES_TO, folder)
    files = [(f"cftc_{kind}", "CFTC", path(f"cftc_{kind}", REPORTS_FROM, REPORTS_TO, folder)) for kind in REPORTS]
    files += [(MARKETS[m].ticker, "Yahoo Finance", path(MARKETS[m].ticker, PRICES_FROM, PRICES_TO, folder))
              for m in TRADED]
    rows = []
    for name, source, file in files:
        days = pd.read_csv(file, usecols=[0], parse_dates=[0]).iloc[:, 0]
        rows.append({"series": name, "source": source, "first": days.min().date(), "last": days.max().date(),
                     "rows": len(days), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
    return pd.DataFrame(rows)
