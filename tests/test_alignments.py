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


def test_run_name() -> None:
    assert alignments.run_name("mms_fa", "htdemucs") == "mms_fa-htdemucs"
    assert alignments.run_name("sylla", "original", 1.0) == "sylla-star1-original"
    name = alignments.run_name("sylla", "htdemucs_ft", 0.75, star_words=True)
    assert name == "sylla-star0.75-words-htdemucs_ft"


def score(*within: float, median: float, mean: float) -> alignments.Score:
    return alignments.Score(
        100, 1.0, dict(zip(alignments.WITHIN, within)), median, mean
    )


def test_table() -> None:
    scores = {
        "mms_fa-original": score(0.551, 0.787, 0.865, 0.932, median=0.17, mean=1.52),
        "sylla-star1-words-original": score(
            0.717, 0.908, 0.961, 0.988, median=0.12, mean=0.43
        ),
        # ties on 0.2s, so 0.5s decides
        "sylla-original": score(0.717, 0.9, 0.949, 0.988, median=0.12, mean=0.44),
    }
    assert alignments.table(scores) == "\n".join(
        [
            r"| Run                          | Within 0.2s | 0.5s  | 1s    | 5s    | Median \|d\| | Mean \|d\| |",
            r"|------------------------------|-------------|-------|-------|-------|--------------|------------|",
            r"| `sylla-star1-words-original` | 71.7%       | 90.8% | 96.1% | 98.8% | 0.12s        | 0.43s      |",
            r"| `sylla-original`             | 71.7%       | 90.0% | 94.9% | 98.8% | 0.12s        | 0.44s      |",
            r"| `mms_fa-original`            | 55.1%       | 78.7% | 86.5% | 93.2% | 0.17s        | 1.52s      |",
        ]
    )


def test_table_breaks_ties_by_name() -> None:
    same = score(1, 1, 1, 1, median=0, mean=0)
    rows = alignments.table({"b": same, "a": same}).splitlines()[2:]
    assert [r.split()[1] for r in rows] == ["`a`", "`b`"]
