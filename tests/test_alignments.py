from pathlib import Path

import pytest

from lyrics_aligner import alignments
from lyrics_aligner.config import AlignConfig, Star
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
    path = alignments.save("mms_fa-x", timings, tmp_path, model="mms_fa")
    assert path == tmp_path / "mms_fa-x.json"
    assert alignments.load_all(tmp_path) == {"mms_fa-x": timings}


def test_run_name() -> None:
    assert alignments.run_name("mms_fa", "htdemucs") == "mms_fa-htdemucs"
    config = AlignConfig(Star.lines)
    assert alignments.run_name("sylla", "original", config) == "sylla-star1-original"
    config = AlignConfig(Star.words, star_cost=0.75)
    name = alignments.run_name("sylla", "htdemucs_ft", config)
    assert name == "sylla-star0.75-words-htdemucs_ft"


def test_config_name() -> None:
    assert AlignConfig().name == ""
    assert AlignConfig(Star.none, star_cost=2.0).name == ""
    assert AlignConfig(Star.lines, star_cost=0.5).name == "star0.5"
    assert AlignConfig(Star.words).name == "star1-words"
