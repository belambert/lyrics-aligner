import hashlib

import numpy as np
import pytest

from lyrics_transcriber import lrc
from lyrics_transcriber.audio import closest
from lyrics_transcriber.lrclib import solve_challenge
from lyrics_transcriber.spotify import Track, parse_ref
from lyrics_transcriber.sync import (
    SR,
    Line,
    group,
    normalize,
    trim_strays,
    viterbi,
    voiced,
)

TRACK = Track("abc", "Song", "Artist", "Album", 201.5)


@pytest.mark.parametrize(
    "ref, expected",
    [
        (
            "https://open.spotify.com/album/1A2GTWGtFfWp7KSQTwWOyo?si=x",
            ("album", "1A2GTWGtFfWp7KSQTwWOyo"),
        ),
        (
            "https://open.spotify.com/intl-de/track/4uLU6hMCjMI75M1A2tKUQC",
            ("track", "4uLU6hMCjMI75M1A2tKUQC"),
        ),
        (
            "spotify:playlist:37i9dQZF1DXcBWIGoYBM5M",
            ("playlist", "37i9dQZF1DXcBWIGoYBM5M"),
        ),
        ("4uLU6hMCjMI75M1A2tKUQC", (None, "4uLU6hMCjMI75M1A2tKUQC")),
    ],
)
def test_parse_ref(ref, expected):
    assert parse_ref(ref) == expected


def test_parse_ref_rejects_junk():
    with pytest.raises(ValueError):
        parse_ref("not a ref")


def test_solve_challenge():
    prefix, target = "abc", "00FF" + "F" * 60
    nonce = solve_challenge(prefix, target)
    assert hashlib.sha256(f"{prefix}{nonce}".encode()).digest() <= bytes.fromhex(target)


def test_normalize():
    assert normalize("Café, don’t STOP!") == "cafedon'tstop"


def test_viterbi_finds_token_spans():
    # 0 = blank; tokens 1, 1, 2 with a forced blank between the repeated 1s
    best = [0, 1, 1, 0, 1, 0, 2, 2, 0]
    emis = np.full((len(best), 3), -10.0)
    emis[np.arange(len(best)), best] = 0.0
    assert viterbi(emis, np.array([1, 1, 2])) == [(1, 2), (4, 4), (6, 7)]


def test_trim_strays():
    # a letter latched onto noise 10s before the rest of the line
    spans = [(0, 1, 0.0), (500, 501, 0.0), (505, 506, 0.0)]
    assert trim_strays(spans) == spans[1:]
    # a pause mid-line, with several letters on both sides, is kept
    pause = [(0, 1, 0.0), (2, 3, 0.0), (500, 501, 0.0), (505, 506, 0.0)]
    assert trim_strays(pause) == pause


def test_group_breaks_lines():
    text = "Hello there I'm here. now in Paris Then I go later"
    words = [Line(i, i + 0.5, w) for i, w in enumerate(text.split())]
    mask = np.ones(11 * SR // 320, dtype=bool)
    mask[int(9.6 * 50) : 10 * 50] = False  # silence before "later"
    assert [l.text for l in group(words, mask)] == [
        "Hello there I'm here.",
        "now in Paris",
        "Then I go",
        "later",
    ]


def test_voiced_ignores_bleed():
    loud, quiet = np.ones(SR), np.full(SR, 1e-3)  # 0dB vs -60dB
    mask = voiced(np.r_[quiet, loud, quiet], 3 * SR // 320)
    assert not mask[:30].any() and mask[60:90].all() and not mask[-30:].any()


def test_lrc_roundtrip(tmp_path):
    lines = [
        Line(1.0, 3.0, "first line"),
        Line(3.5, 5.0, "second"),
        Line(12.0, 14.0, "after gap"),
    ]
    path = tmp_path / "x.lrc"
    lrc.write(path, TRACK, lines, "aligned")

    track, plain, synced = lrc.read(path)
    assert track == TRACK
    assert plain == "first line\nsecond\n\nafter gap"
    assert synced.splitlines() == [
        "[00:01.00] first line",
        "[00:03.50] second",
        "[00:05.00]",
        "[00:12.00] after gap",
        "[00:14.00]",
    ]


def test_stamp_rounds_minutes():
    assert lrc.stamp(59.999) == "[01:00.00]"


def test_closest_rejects_other_versions():
    results = [{"duration": 250}, {"duration": None}, {"duration": 241}]
    assert closest(results, 242.6, 2.0) == {"duration": 241}
    assert closest(results, 230.0, 2.0) is None
