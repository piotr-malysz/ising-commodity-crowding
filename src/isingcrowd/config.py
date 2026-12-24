"""Markets, samples and the settings of the study."""
from dataclasses import dataclass
from pathlib import Path

DATA, RESULTS, FIGURES = Path("data"), Path("results"), Path("figures")
PRICES_FROM, PRICES_TO = "2000-06-01", "2026-12-23"
REPORTS_FROM, REPORTS_TO = "1992-10-01", "2026-12-08"      # weekly reports, up to the last one dated on a Tuesday

EVERY_MONTH = "FGHJKMNQUVXZ"


@dataclass(frozen=True)
class Market:
    name: str
    sector: str
    code: str                       # the CFTC's contract market code
    ticker: str | None = None       # Yahoo's front contract; None: no price history there, positions only
    months: str = ""                # delivery months of that contract


MARKETS = {
    "CL": Market("WTI crude oil", "energy", "067651", "CL=F", EVERY_MONTH),
    "HO": Market("heating oil", "energy", "022651", "HO=F", EVERY_MONTH),
    "RB": Market("gasoline", "energy", "111659", "RB=F", EVERY_MONTH),
    "NG": Market("natural gas", "energy", "023651", "NG=F", EVERY_MONTH),
    "GC": Market("gold", "metals", "088691", "GC=F", "GJMQVZ"),
    "SI": Market("silver", "metals", "084691", "SI=F", "HKNUZ"),
    "HG": Market("copper", "metals", "085692", "HG=F", EVERY_MONTH),
    "PL": Market("platinum", "metals", "076651", "PL=F", "FJNV"),
    "PA": Market("palladium", "metals", "075651", "PA=F", "HMUZ"),
    "ZC": Market("corn", "grains", "002602", "ZC=F", "HKNUZ"),
    "ZW": Market("Chicago wheat", "grains", "001602", "ZW=F", "HKNUZ"),
    "KE": Market("Kansas wheat", "grains", "001612", "KE=F", "HKNUZ"),
    "MW": Market("Minneapolis wheat", "grains", "001626"),
    "ZS": Market("soybeans", "grains", "005602", "ZS=F", "FHKNQUX"),
    "ZM": Market("soybean meal", "grains", "026603", "ZM=F", "FHKNQUVZ"),
    "ZL": Market("soybean oil", "grains", "007601", "ZL=F", "FHKNQUVZ"),
    "SB": Market("sugar", "softs", "080732", "SB=F", "HKNV"),
    "KC": Market("coffee", "softs", "083731", "KC=F", "HKNUZ"),
    "CC": Market("cocoa", "softs", "073732"),
    "CT": Market("cotton", "softs", "033661", "CT=F", "HKNVZ"),
    "LE": Market("live cattle", "livestock", "057642", "LE=F", "GJMQVZ"),
    "GF": Market("feeder cattle", "livestock", "061641", "GF=F", "FHJKQUVX"),
    "HE": Market("lean hogs", "livestock", "054642", "HE=F", "GJKMNQVZ"),
}
TRADED = [m for m, x in MARKETS.items() if x.ticker]


@dataclass(frozen=True)
class Sample:
    start: str
    end: str


SAMPLES = {"research": Sample("2001-01-01", "2019-12-31"), "holdout": Sample("2020-01-01", PRICES_TO)}
SCORE_ONCE = ("holdout",)

# The crowd
YEAR, THREE_YEARS = 52, 156         # weeks
MIN_YEAR, MIN_THREE_YEARS = 50, 104
FIRST_YEAR = 2001                   # couplings are fitted each January on all earlier reports
PENALTIES = (0.03, 0.1, 0.2, 0.3, 0.5, 1.0)     # on the couplings; the best one over the earlier years is used

# Books
HORIZON = 4                         # weeks
TARGET = 0.10                       # volatility a year
HALFLIFE = 60                       # trading days, volatility of a position
MIN_MARKETS = 12
COST_BP = {"energy": 6.0, "metals": 6.0, "grains": 8.0, "softs": 10.0, "livestock": 8.0}   # of notional traded
ROLLS = {"energy": 12, "metals": 6, "grains": 5, "softs": 5, "livestock": 6}               # a year, two trades each

# Tests
LEVEL = 0.05
BLOCK, DRAWS, SEED = 26, 5000, 1    # weeks in a bootstrap block
PLACEBO = 300                       # draws with the positions of other markets
HOLDOUT_WEEKS = 360                 # for the power of the tests, set before the holdout was scored
