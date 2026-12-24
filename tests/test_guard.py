import pytest

from isingcrowd import cli, guard
from isingcrowd.config import RESULTS


def test_the_holdout_is_scored_once(tmp_path):
    guard.require_unscored("holdout", results=tmp_path)
    guard.mark_scored("holdout", tmp_path)
    with pytest.raises(guard.AlreadyScored):
        guard.require_unscored("holdout", results=tmp_path)
    guard.require_unscored("holdout", force=True, results=tmp_path)
    guard.mark_scored("holdout", tmp_path, note="rerun")
    assert len(guard.marker("holdout", tmp_path).read_text().splitlines()) == 2


def test_the_command_refuses_a_second_run_with_a_message(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("isingcrowd.study.compute", lambda *a, **k: pytest.fail("read the data"))
    guard.mark_scored("holdout", RESULTS)
    assert cli.main(["run", "--sample", "holdout"]) == 1
    assert "scored already" in capsys.readouterr().err


def test_the_research_sample_can_be_rerun(tmp_path):
    guard.mark_scored("research", tmp_path)
    guard.require_unscored("research", results=tmp_path)
    assert not guard.marker("research", tmp_path).exists()
