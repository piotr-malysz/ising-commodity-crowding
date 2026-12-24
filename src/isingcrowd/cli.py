"""Command line: isingcrowd data | run --sample research|holdout | after | figures | now."""
import argparse
import logging
import sys

import pandas as pd

from . import data, guard, study
from .config import RESULTS, SAMPLES


def _data(args) -> None:
    table = data.snapshots(args.data)
    known = RESULTS / "data.csv"
    if known.exists():
        old = pd.read_csv(known).set_index("series")["sha256"]
        table["as_committed"] = table["series"].map(old).eq(table["sha256"])
    print(table.assign(sha256=table["sha256"].str[:12]).to_string(index=False))
    if not known.exists():
        RESULTS.mkdir(exist_ok=True)
        table.to_csv(known, index=False)


def _run(args) -> None:
    folder = study.run(args.sample, args.force, args.reason, args.data)
    print(pd.read_csv(folder / "verdicts.csv").drop(columns="what").round(3).to_string(index=False))
    print(f"\ntables: {folder}/")


def _after(args) -> None:
    from . import after
    folder = after.run(args.data)
    print(pd.read_csv(folder / "controls.csv").round(2).to_string(index=False))
    print(f"\ntables: {folder}/")


def _figures(args) -> None:
    from . import figures
    for path in figures.study_figures(args.data):
        print(path)


def _now(args) -> None:
    from . import now
    print(now.report(args.data))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="isingcrowd", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", type=data.Path, default=data.DATA, help="folder with the snapshots (default: data)")
    sub.add_parser("data", parents=[shared], help="download the snapshots and compare them with results/data.csv"
                   ).set_defaults(func=_data)
    r = sub.add_parser("run", parents=[shared], help="H1 to H6 on one sample; the holdout is scored once")
    r.add_argument("--sample", choices=list(SAMPLES), required=True)
    r.add_argument("--force", action="store_true", help="score the holdout again; the rerun is recorded")
    r.add_argument("--reason", default="", help="note for the record of a rerun")
    r.set_defaults(func=_run)
    sub.add_parser("after", parents=[shared], help="after the holdout: where the change of sign comes from"
                   ).set_defaults(func=_after)
    sub.add_parser("figures", parents=[shared], help="the figures, from the tables").set_defaults(func=_figures)
    sub.add_parser("now", parents=[shared], help="where the crowd stands in the latest report").set_defaults(func=_now)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    try:
        args.func(args)
    except (guard.AlreadyScored, guard.NotScored) as refusal:
        print(refusal, file=sys.stderr)
        return 1
    return 0
