from pathlib import Path

import pytest

from lyrics_aligner import alignments, cli
from lyrics_aligner.dataset import Line, Track


def track(*starts: float, id: str = "t") -> Track:
    lines = [Line(s, s + 1, "la") for s in starts]
    return Track(id, f"Title {id}", ["Artist"], 60.0, lines)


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
    assert s.worst == pytest.approx(6)
    # the ends are off by 0, 0, 0 and 6
    assert s.end_within == pytest.approx({0.2: 0.6, 0.5: 0.6, 1.0: 0.6, 5.0: 0.6})
    assert s.end_median == pytest.approx(0)
    assert s.end_mean == pytest.approx(1.5)


def test_score_str() -> None:
    s = alignments.score({"t": track(10, 20)}, {"t": [(10.1, 11.5), None]})
    assert str(s) == (
        "2 lines, 50.0% predicted; within 0.2s 50.0%, 0.5s 50.0%, 1s 50.0%, "
        "5s 50.0%; median |d| 0.10s, mean |d| 0.10s\n"
        "  ends: within 0.2s 0.0%, 0.5s 50.0%, 1s 50.0%, 5s 50.0%; "
        "median |d| 0.50s, mean |d| 0.50s"
    )


def test_by_track() -> None:
    tracks = {id: track(10, 20, id=id) for id in ["ok", "bad", "untimed"]}
    timings: dict[str, list[alignments.Span | None]] = {
        "ok": [(10.1, 11), (20, 21)],
        "bad": [(13, 14), (20, 21)],
        "untimed": [None, None],
    }
    scores = alignments.by_track(tracks, timings)
    assert [id for id, _ in scores] == ["untimed", "bad", "ok"]
    assert scores[0][1].predicted == 0
    assert scores[1][1].worst == pytest.approx(3)
    assert scores[1][1].median == pytest.approx(1.5)
    assert scores[2][1] == alignments.score(tracks, {"ok": timings["ok"]})


def test_echo_worst(capsys: pytest.CaptureFixture[str]) -> None:
    tracks = {id: track(10, 20, id=id) for id in ["ok", "bad"]}
    timings: dict[str, list[alignments.Span | None]] = {
        "ok": [(10.1, 11), (20, 21)],
        "bad": [(13, 14.5), (20, 21)],
    }
    cli.echo_worst(tracks, timings, 1)
    assert capsys.readouterr().out.splitlines() == [
        "Worst tracks, by start |d|:",
        "     max  median    mean  end median  track",
        "   3.00s   1.50s   1.50s       1.75s  Artist - Title bad",
    ]
    cli.echo_worst(tracks, timings, 0)
    assert capsys.readouterr().out == ""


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
