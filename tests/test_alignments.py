import json
import subprocess
from pathlib import Path

import pytest

from lyrics_aligner import alignments
from lyrics_aligner.dataset import Line, Track


def track(*starts: float) -> Track:
    lines = [Line(s, s + 1, "la") for s in starts]
    return Track("t", "Title", ["Artist"], 60.0, lines)


def test_score() -> None:
    tracks = {"t": track(10, 20, 30, 40, 50)}
    # off by 0.05, 0.4, 0.7 and 6; the last line is untimed
    spans: list[alignments.Span | None] = [
        (9.95, 11),
        (20.4, 21),
        (29.3, 31),
        (46, 47),
        None,
    ]
    s = alignments.score(tracks, {"t": spans})
    assert s.lines == 5
    assert s.predicted == 0.8
    assert s.within == pytest.approx({0.2: 0.2, 0.5: 0.4, 1.0: 0.6, 5.0: 0.6})
    assert s.median == pytest.approx(0.55)
    assert s.mean == pytest.approx((0.05 + 0.4 + 0.7 + 6) / 4)


def test_save_and_load(tmp_path: Path) -> None:
    timings = {"t": [(1.0, 2.5), None]}
    path = alignments.save("mms_fa-x", timings, tmp_path, aligner="mms_fa")
    assert path == tmp_path / "mms_fa-x.json"
    assert alignments.load_all(tmp_path) == {"mms_fa-x": timings}


def test_save_records_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(alignments, "commit", lambda: "f" * 40)
    path = alignments.save("r", {}, tmp_path, aligner="sylla", device="cpu")
    meta = json.loads(path.read_text())
    assert list(meta) == ["aligner", "device", "commit", "created", "tracks"]
    assert meta["commit"] == "f" * 40


def test_commit() -> None:
    sha = alignments.commit()
    assert sha is None or len(sha) == 40  # None if the tests run outside git


@pytest.mark.parametrize(
    "error", [FileNotFoundError("git"), subprocess.CalledProcessError(128, "git")]
)
def test_commit_outside_git(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def run(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(subprocess, "run", run)
    assert alignments.commit() is None


def test_loads_committed_runs() -> None:
    # runs saved before the commit, revision and device were recorded still load
    runs = alignments.load_all(Path(__file__).parents[1] / "alignments")
    assert "mms_fa-htdemucs" in runs
    assert all(len(tracks) == 55 for tracks in runs.values())


def test_run_name() -> None:
    assert alignments.run_name("mms_fa", "htdemucs") == "mms_fa-htdemucs"
    assert alignments.run_name("sylla", "original", 1.0) == "sylla-star1-original"
    name = alignments.run_name("sylla", "htdemucs_ft", 0.75, star_words=True)
    assert name == "sylla-star0.75-words-htdemucs_ft"
