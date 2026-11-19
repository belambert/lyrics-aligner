from pathlib import Path

import pytest
import torch

from lyrics_aligner.cli import Aligner
from lyrics_aligner.models import ALIGNERS, FRAME, SR, Ctc, ascii_words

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
        return [[1]] if line else []


def test_caches_emissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lyrics_aligner.models.load", lambda path: torch.zeros(1))
    m, cache = Fake(), tmp_path / "e/t.pt"

    first = m(Path("t.flac"), ["a", ""], cache)
    assert cache.exists()
    assert m(Path("t.flac"), ["a", ""], cache) == first
    assert m.runs == 1
    # lines and their words in seconds; a line with no letters has neither
    assert first == ([(10 * SEC, 11 * SEC), None], [[(10 * SEC, 11 * SEC)], []])
