from pathlib import Path

import pytest
import torch

from lyrics_aligner.cli import Aligner
from lyrics_aligner.models import (
    ALIGNERS,
    FRAME,
    SR,
    Ctc,
    MmsFa,
    Sylla,
    W2vBert,
    ascii_words,
)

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


def test_pins_model_revisions() -> None:
    for aligner in (W2vBert, Sylla):
        assert len(aligner.revision) == 40  # a full commit hash, not a branch
        int(aligner.revision, 16)
    assert MmsFa.revision.startswith("torchaudio-")
    assert "+" not in MmsFa.revision  # the same on CPU and CUDA builds


class Fake(Ctc):
    name = "fake"
    repo = "user/fake"
    revision = "abc123"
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
    monkeypatch.setattr("lyrics_aligner.models.load", lambda path: torch.zeros(1))
    m, cache = Fake(), tmp_path / "e/t.pt"

    first = m(Path("t.flac"), ["a"], cache)
    assert cache.exists()
    assert m(Path("t.flac"), ["a"], cache) == first == [(10 * SEC, 11 * SEC)]
    assert m.runs == 1


def test_emissions_key_changes_with_what_produced_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = Fake().emissions_key
    assert len(key) == 8
    assert Fake().emissions_key == key  # stable, so the cache is found again
    assert len({a("cpu").emissions_key for a in ALIGNERS.values()}) == len(ALIGNERS)

    for setting, value in [("WINDOW", 20 * SR), ("CONTEXT", 0), ("SR", 8000)]:
        with monkeypatch.context() as m:
            m.setattr(f"lyrics_aligner.models.{setting}", value)
            assert Fake().emissions_key != key, setting

    with monkeypatch.context() as m:
        m.setattr(Fake, "revision", "def456")
        assert Fake().emissions_key != key
