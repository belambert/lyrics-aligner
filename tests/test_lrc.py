from pathlib import Path

from lyrics_aligner.lrc import lrc, stamp
from lyrics_aligner.songs import Song

SONG = Song(
    Path("a.flac"), "Chat noir", "Louis Chedid", "", 175.75, "x" * 22, "FR9W12242378"
)


def test_stamp() -> None:
    assert stamp(14.084) == "00:14.08"
    assert stamp(59.996) == "01:00.00"
    assert stamp(125.5) == "02:05.50"


def test_lrc() -> None:
    lines = ["Un", "[Refrain]", "", "", "...", "Deux"]
    spans = [(1.0, 2.0), (3.0, 4.5), None, None, None, (6.0, 7.25)]
    assert lrc(SONG, lines, spans, "lyrics-aligner (sylla)").splitlines() == [
        f"[id:{'x' * 22}]",
        "[isrc:FR9W12242378]",
        "[ti:Chat noir]",
        "[ar:Louis Chedid]",
        "[length:175.75]",
        "[re:lyrics-aligner (sylla)]",
        "[00:01.00] Un",
        "[00:03.00] [Refrain]",
        "[00:04.50]",  # one end time for the stanza break, though two lines are blank
        "[00:06.00] Deux",
        "[00:07.25]",
    ]
