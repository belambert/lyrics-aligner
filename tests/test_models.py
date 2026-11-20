import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from lyrics_aligner.cli import Model
from lyrics_aligner.models import EMISSIONS, FRAME, MODELS, SR, Ctc, ascii_words, load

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


def test_cli_lists_every_model() -> None:
    assert set(Model) == set(MODELS)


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


def test_load_decodes_flac() -> None:
    buf = io.BytesIO()
    sf.write(buf, np.zeros((SR // 2, 2), dtype="float32"), SR * 2, format="FLAC")
    assert load(buf.getvalue()).shape == (SR // 4,)  # mono, resampled to SR


def test_cache_path() -> None:
    assert Fake().cache_path("vocals", "a1") == EMISSIONS / "fake/vocals/a1.pt"


def test_caches_emissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lyrics_aligner.models.load", lambda audio: torch.zeros(1))
    m, cache = Fake(), tmp_path / "e/t.pt"

    first = m.cached_emissions(b"flac", cache)
    assert cache.exists()
    assert torch.equal(m.cached_emissions(b"flac", cache), first)
    assert m.runs == 1
    assert m.align(first, ["a"]) == [(10 * SEC, 11 * SEC)]
