from pathlib import Path

import pytest

from lyrics_aligner import alignments
from lyrics_aligner.dataset import Line, Track


def track(*starts: float) -> Track:
    lines = [Line(s, s + 1, "la") for s in starts]
    return Track("t", "Title", ["Artist"], 60.0, lines)


def test_score() -> None:
    tracks = {"t": track(10, 20, 30, 40)}
    # early by 0.05 (hit), late by 0.4 (hit), early by 0.2 (miss), untimed
    s = alignments.score(tracks, {"t": [(9.95, 11), (20.4, 21), (29.8, 31), None]})
    assert s.lines == 4
    assert s.in_window == 0.5
    assert s.predicted == 0.75
    assert s.median == pytest.approx(0.2)
    assert s.mean == pytest.approx((0.05 + 0.4 + 0.2) / 3)


def test_save_and_load(tmp_path: Path) -> None:
    timings = {"t": [(1.0, 2.5), None]}
    path = alignments.save("mms_fa-x", timings, tmp_path, aligner="mms_fa")
    assert path == tmp_path / "mms_fa-x.json"
    assert alignments.load_all(tmp_path) == {"mms_fa-x": timings}
