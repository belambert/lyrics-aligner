from pathlib import Path

import pytest
import torch

from lyrics_aligner.align import (
    ALIGNERS,
    FRAME,
    SR,
    Ctc,
    SyllaBg,
    align,
    ascii_words,
    viterbi,
)
from lyrics_aligner.cli import Aligner

SEC = FRAME / SR


@pytest.mark.parametrize(
    "text, want",
    [
        ("Ça me prend", ["ca", "me", "prend"]),
        ("It’s a cœur, l'ŒIL!", ["it's", "a", "coeur", "l'oeil"]),
        ("Straße 42", ["strasse"]),
        ("...", []),
    ],
)
def test_ascii_words(text: str, want: list[str]) -> None:
    assert ascii_words(text) == want


def emissions(heard: dict[int, int], frames: int = 30, labels: int = 3) -> torch.Tensor:
    """Emissions where each heard frame clearly has its token, and blank the rest."""
    emis = torch.full((frames, labels), -10.0)
    for f in range(frames):
        emis[f, heard.get(f, 0)] = 0.0
    return emis.log_softmax(-1)


def test_align() -> None:
    emis = emissions({10: 1, 11: 1, 13: 2, 14: 2, 20: 2, 22: 1})
    times = align(emis, [[[1, 2]], [], [[2], [1]]])
    assert times[1] is None
    assert times[0] == pytest.approx((10 * SEC, 15 * SEC))
    assert times[2] == pytest.approx((20 * SEC, 23 * SEC))


def test_align_with_sep_and_star() -> None:
    # 3 is the separator; frames 0-9 are singing that's in no line
    emis = emissions({9: 3, 10: 1, 12: 3, 13: 2, 14: 3}, labels=4)
    emis[:9] = torch.tensor([-5.0, -5.0, -5.0, -5.0])
    times = align(emis, [[[1], [2]]], sep=3, star=1.0)
    assert times[0] == pytest.approx((10 * SEC, 14 * SEC))


def test_align_with_star_between_words() -> None:
    # frames 13-19 are singing between the words that's in neither
    emis = emissions({10: 1, 20: 2}, labels=3)
    emis[13:20] = torch.tensor([-5.0, -5.0, -5.0])
    times = align(emis, [[[1], [2]]], star=1.0, star_words=True)
    assert times[0] == pytest.approx((10 * SEC, 21 * SEC))


def test_viterbi_with_ties() -> None:
    # torchaudio's forced_align puts the leading 3 at frame 10 and "a" at 13 here
    emis = emissions({10: 1, 20: 2})
    emis[13:20] = -5.0
    emis = torch.cat([emis, torch.full((30, 1), -1.0)], 1)
    frames = viterbi(emis, [3, 1, 3, 2, 3], [False] * 5).tolist()
    assert frames.index(1) == 10
    assert frames.index(3) == 20


def test_viterbi_skips_optional_tokens() -> None:
    # "a" and "b" are back to back, so the optional 3 between them takes no frames
    emis = emissions({10: 1, 11: 2})
    emis = torch.cat([emis, torch.full((30, 1), -1.0)], 1)
    assert viterbi(emis, [1, 3, 2], [False, True, False]).tolist() == (
        [-1] * 10 + [0, 2] + [-1] * 18
    )


def test_align_no_letters() -> None:
    assert align(torch.zeros(5, 2), [[], []]) == [None, None]


def test_cli_lists_every_aligner() -> None:
    assert set(Aligner) == set(ALIGNERS)


class Fake(Ctc):
    name = "fake"
    labels = {"-": 0, "a": 1}

    def __init__(self) -> None:
        super().__init__("cpu")
        self.runs = 0

    def emissions(self, wav: torch.Tensor) -> torch.Tensor:
        self.runs += 1
        return emissions({10: 1}, labels=2)

    def words(self, line: str) -> list[list[int]]:
        return [[1]]


def test_caches_emissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lyrics_aligner.align.load", lambda path: torch.zeros(1))
    m, cache = Fake(), tmp_path / "e/t.pt"

    first = m(Path("t.flac"), ["a"], cache)
    assert cache.exists()
    assert m(Path("t.flac"), ["a"], cache) == first == [(10 * SEC, 11 * SEC)]
    assert m.runs == 1


def test_sylla_bg_times_parentheses_with_background_head() -> None:
    m = SyllaBg.__new__(SyllaBg)  # skips downloading the vocabulary
    m.labels = {"<blank>": 0, "|": 1, "a": 2, "h": 3, "o": 4}
    assert m.words("Oh (ah-ah) oh (ah") == [[4, 3], [7, 8], [7, 8], [4, 3], [7, 8]]
