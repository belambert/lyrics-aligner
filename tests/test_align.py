from pathlib import Path

import pytest
import torch

from lyrics_aligner.align import ALIGNERS, FRAME, SR, Ctc, align, ascii_words
from lyrics_aligner.bench.cli import Aligner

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


def test_aligns_a_waveform(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_load(path: Path) -> torch.Tensor:
        raise AssertionError("a waveform shouldn't be loaded")

    monkeypatch.setattr("lyrics_aligner.align.load", no_load)
    assert Fake()(torch.zeros(SR), ["a"]) == [(10 * SEC, 11 * SEC)]
