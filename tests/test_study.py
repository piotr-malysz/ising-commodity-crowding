import dataclasses

import numpy as np
import pandas as pd
import pytest

from isingcrowd import cli, now, study
from isingcrowd.config import PRICES_FROM, PRICES_TO, REPORTS_FROM, REPORTS_TO, SAMPLES
from isingcrowd.data import path, read_reports, snapshots

START = SAMPLES["research"].start


@pytest.fixture(scope="module")
def flat(quiet):
    return study.load("2019-12-31", folder=quiet)


@pytest.fixture(scope="module")
def planted(costly):
    return study.load("2019-12-31", folder=costly)


def crowding_of(table):
    return table.set_index(["weeks_ahead", "model", "variable"]).loc[(4, "main", "crowding")]


def test_a_planted_cost_of_crowding_is_found_in_every_test(planted):
    assert crowding_of(study.where(planted, START)).t < -4
    books = study.money(planted, START)[0].set_index("book")
    assert books.loc["momentum, leaning", "lo90"] > 0
    assert books.loc["against the crowd", "sharpe"] > 0.8


def test_positions_without_a_message_are_not_mistaken_for_one(flat):
    assert abs(crowding_of(study.where(flat, START)).t) < 2.5
    when = study.when(flat, START).set_index(["strategy", "measure"])
    assert abs(when.loc[("momentum and value", "crowding"), "t"]) < 2.5
    ties = study.ties(flat, START).set_index("guess")
    assert ties.loc["field", "explained_pct"] < 2


def test_nothing_after_the_end_of_the_sample_is_read(quiet, tmp_path):
    for f in quiet.iterdir():
        table = pd.read_csv(f, dtype={"code": str})
        day = pd.to_datetime(table.iloc[:, 0])
        table.loc[day > "2015-12-31", table.columns[-1]] = 1.0
        table.to_csv(tmp_path / f.name, index=False)
    a, b = (study.load("2015-12-31", folder=f) for f in (quiet, tmp_path))
    for name in ("week", "vol", "crowding", "field"):
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))
    assert a.days[-1] <= pd.Timestamp("2015-12-31")


def test_a_later_start_leaves_out_earlier_weeks(flat):
    _, weekly = study.money(flat, "2015-01-01")
    assert weekly.index[0] >= pd.Timestamp("2015-01-01")
    assert (crowding_of(study.where(flat, "2015-01-01")).weeks < 265)


def test_books_are_paid_only_for_whole_weeks(flat):
    _, weekly = study.money(flat, START)
    assert weekly.index[-1] == flat.days[-2]


def test_delay_holds_the_positions_back(flat, quiet):
    late = study.load("2019-12-31", folder=quiet, delay=1)
    pd.testing.assert_frame_equal(late.crowding.iloc[1:], flat.crowding.shift(1).iloc[1:])


def test_the_placebo_centres_on_zero_and_the_verdicts_have_every_hypothesis(planted):
    chance = study.placebo(planted, START, draws=12).set_index("hypothesis")
    assert abs(chance.loc["H1", "placebo_mean"]) < 1.5
    assert chance.loc["H1", "p_placebo"] == 0
    years = planted.ising.copy()
    years["placebo_95"] = 0.1
    tables = {"where": study.where(planted, START), "when": study.when(planted, START), "risk":
              study.risk(planted, START), "ties": study.ties(planted, START), "money": study.money(planted, START)[0],
              "placebo": chance.reset_index()}
    v = study.verdicts(tables, years)
    assert v["hypothesis"].tolist() == ["H1", "H2", "H3", "H4", "H5", "H6a", "H6a", "H6b", "H6c"]
    assert v.loc[0, "verdict"] == "holds"
    assert study.power(v, 360)["chance_to_pass"].between(0, 1).all()
    both = study.together(v, v)
    assert both["hypothesis"].tolist() == ["H1", "H2", "H3", "H4", "H5", "H6a", "H6a", "H6c"]
    assert np.allclose(both["both"], both["research"])
    assert np.allclose(both["t_of_the_change"], 0)
    assert np.isclose(both.loc[0, "t_of_both"], np.sqrt(2) * v.loc[0, "t"])


def test_the_crowd_index_runs_from_0_to_100():
    spins = pd.DataFrame([[1.0, 1.0], [-1.0, -1.0], [0.0, np.nan]])
    assert study.crowd_index(spins).tolist() == [100, 0, 50]


def test_the_command_line_writes_the_tables_of_the_research_sample(quiet, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(study, "PLACEBO", 3)
    monkeypatch.setattr(study.placebo, "__defaults__", (3,))
    monkeypatch.setattr(study, "robustness", lambda *a: pd.DataFrame({"version": ["main"]}))
    assert cli.main(["run", "--sample", "research", "--data", str(quiet)]) == 0
    written = {p.stem for p in (tmp_path / "results" / "research").iterdir()}
    assert {"verdicts", "where", "when", "money", "risk", "ties", "ising", "placebo", "couplings", "weekly", "power"
            } <= written
    assert "H6c" in capsys.readouterr().out
    assert cli.main(["figures", "--data", str(quiet)]) == 0
    assert len(list((tmp_path / "figures").glob("*.png"))) == 3


def test_the_snapshots_are_listed_with_their_hashes(quiet):
    table = snapshots(quiet)
    assert len(table) == 23
    assert table["sha256"].str.len().eq(64).all()


def test_todays_table_lists_every_market(quiet):
    reports = read_reports(path("cftc_legacy", REPORTS_FROM, REPORTS_TO, quiet))
    rows, day, index, mode = now.table(reports)
    assert len(rows) == 23
    assert rows["spin"].is_monotonic_decreasing
    assert day == pd.Timestamp("2019-12-31")
    assert 0 <= index <= 100
    assert 0 <= mode < 1


def test_the_panel_can_be_given_other_positions(flat):
    other = dataclasses.replace(flat, crowding=-flat.crowding)
    assert np.isclose(crowding_of(study.where(other, START)).slope_bp, -crowding_of(study.where(flat, START)).slope_bp,
                      rtol=0.05)


def test_file_names_carry_the_dates(tmp_path):
    assert path("CL=F", PRICES_FROM, PRICES_TO, tmp_path).name == f"CL_F_{PRICES_FROM}_{PRICES_TO}.csv"
