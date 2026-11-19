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


def test_save_and_load_words(tmp_path: Path) -> None:
    timings: alignments.Timings = {"t": [(1.0, 2.5), None], "u": [(3.0, 4.0)]}
    words: alignments.WordTimings = {
        "t": [[(1.0, 1.5), (1.6, 2.5)], []],
        "u": [[(3.0, 4.0)]],
    }
    path = alignments.save("w", timings, tmp_path, words=words, aligner="mms_fa")
    alignments.save("old", timings, tmp_path)  # a run saved without words

    # lines load as before, and words only for the runs that have them
    assert alignments.load_all(tmp_path) == {"old": timings, "w": timings}
    assert alignments.load_words(tmp_path) == {"w": words}
    # still one track per line, lines first
    rows = path.read_text().splitlines()
    assert len(rows) == 7
    assert rows[1].startswith('  "t": [[1.0, 2.5], null]')
    assert rows[4].startswith('  "t": [[[1.0, 1.5], [1.6, 2.5]], []]')


def test_run_name() -> None:
    assert alignments.run_name("mms_fa", "htdemucs") == "mms_fa-htdemucs"
    assert alignments.run_name("sylla", "original", 1.0) == "sylla-star1-original"
    name = alignments.run_name("sylla", "htdemucs_ft", 0.75, star_words=True)
    assert name == "sylla-star0.75-words-htdemucs_ft"
