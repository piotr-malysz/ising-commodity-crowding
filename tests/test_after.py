import numpy as np
import pandas as pd
import pytest

from isingcrowd import after, cli, figures, guard, study
from isingcrowd.config import SAMPLES, Sample

START = SAMPLES["research"].start


@pytest.fixture(scope="module")
def panel(costly):
    return study.load("2019-12-31", folder=costly)


@pytest.fixture(scope="module")
def inputs(panel):
    return after.inputs(panel, START)


def test_with_the_controls_of_h1_the_slope_is_the_one_of_h1(panel, inputs):
    last = after.controls(*inputs).set_index("controls").loc["all three, as in H1"]
    h1 = study.where(panel, START).set_index(["weeks_ahead", "model", "variable"]).loc[(4, "main", "crowding")]
    assert np.isclose(last["slope_bp"], h1["slope_bp"])
    assert np.isclose(last["t"], h1["t"])


def test_the_years_add_up_to_the_slope(inputs):
    years = after.by_year(*inputs)
    slope = after.controls(*inputs)["slope_bp"].iloc[-1]
    assert np.isclose(np.average(years["slope_bp"], weights=years["weeks"]), slope)


def test_the_markets_average_to_the_slope_without_controls(inputs):
    assert np.isclose(after.by_market(*inputs)["slope_bp"].mean(), after.controls(*inputs)["slope_bp"].iloc[0])


def test_a_cost_of_crowding_shows_in_the_thirds(inputs):
    table = after.thirds(*inputs)
    assert table["third"].tolist() == ["most crowded", "middle", "least crowded"]
    assert table["return_bp"].is_monotonic_increasing


def test_nothing_is_shown_before_the_holdout_is_scored(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(study, "load", lambda *a, **k: pytest.fail("read the data"))
    assert cli.main(["after"]) == 1
    assert "has not been scored" in capsys.readouterr().err


def test_both_samples_are_written_and_drawn(quiet, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(after, "SAMPLES", {"research": Sample("2001-01-01", "2012-12-31"),
                                           "holdout": Sample("2013-01-01", "2019-12-31")})
    guard.mark_scored("holdout")
    assert cli.main(["after", "--data", str(quiet)]) == 0
    assert "all three, as in H1" in capsys.readouterr().out
    tables = {p.stem: pd.read_csv(p) for p in (tmp_path / "results" / "after").iterdir()}
    assert set(tables) == {"controls", "by_year", "by_market", "thirds"}
    assert all(set(t["sample"]) == {"research", "holdout"} for t in tables.values())
    assert tables["by_year"]["year"].is_unique
    for sample in SAMPLES:
        (tmp_path / "results" / sample).mkdir()
        pd.DataFrame({"hypothesis": ["H1"], "estimate": [1.0]}).to_csv(
            tmp_path / "results" / sample / "verdicts.csv", index=False)
    assert figures.years(tables["by_year"]).exists()
