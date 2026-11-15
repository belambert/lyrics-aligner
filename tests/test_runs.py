from pathlib import Path

import pytest

from lyrics_aligner.align import Span
from lyrics_aligner.bench import runs
from lyrics_aligner.bench.dataset import Line, Track


def track(*starts: float) -> Track:
    lines = [Line(s, s + 1, "la") for s in starts]
    return Track("t", "Title", ["Artist"], 60.0, lines)


def test_score() -> None:
    tracks = {"t": track(10, 20, 30, 40, 50)}
    # off by 0.05, 0.4, 0.7 and 6; the last line is untimed
    spans: list[Span | None] = [
        (9.95, 11),
        (20.4, 21),
        (29.3, 31),
        (46, 47),
        None,
    ]
    s = runs.score(tracks, {"t": spans})
    assert s.lines == 5
    assert s.predicted == 0.8
    assert s.within == pytest.approx({0.2: 0.2, 0.5: 0.4, 1.0: 0.6, 5.0: 0.6})
    assert s.median == pytest.approx(0.55)
    assert s.mean == pytest.approx((0.05 + 0.4 + 0.7 + 6) / 4)


def test_save_and_load(tmp_path: Path) -> None:
    timings = {"t": [(1.0, 2.5), None]}
    path = runs.save("mms_fa-x", timings, tmp_path, aligner="mms_fa")
    assert path == tmp_path / "mms_fa-x.json"
    assert runs.load_all(tmp_path) == {"mms_fa-x": timings}
