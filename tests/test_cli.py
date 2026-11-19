import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lyrics_aligner import alignments, cli
from lyrics_aligner.dataset import Dataset

runner = CliRunner()


def test_score(ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "Dataset", lambda: ds)
    # scoring needs no models, so it mustn't import torch
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "lyrics_aligner.align", None)
    runs = tmp_path / "runs"
    # each fixture track has one line, starting at 1.0
    alignments.save("far", {"a1": [(4.0, 5.0)], "b2": [None]}, runs)
    alignments.save("close", {"a1": [(1.1, 2.0)], "b2": [(1.3, 2.0)]}, runs)

    result = runner.invoke(cli.app, ["score", "--dir", str(runs)])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        r"| Run     | Within 0.2s | 0.5s   | 1s     | 5s     | Median \|d\| | Mean \|d\| |",
        r"|---------|-------------|--------|--------|--------|--------------|------------|",
        r"| `close` | 50.0%       | 100.0% | 100.0% | 100.0% | 0.20s        | 0.20s      |",
        r"| `far`   | 0.0%        | 0.0%   | 0.0%   | 50.0%  | 3.00s        | 3.00s      |",
    ]
    # no audio was extracted
    assert not ds.cache.exists()


def test_score_no_runs(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "Dataset", lambda: ds)
    result = runner.invoke(cli.app, ["score", "--dir", str(tmp_path / "none")])
    assert result.exit_code == 1
    assert "No runs" in result.output
