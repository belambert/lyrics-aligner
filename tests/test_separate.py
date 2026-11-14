from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from conftest import SR, WAV

from lyrics_aligner import separate
from lyrics_aligner.dataset import Dataset


@pytest.fixture(autouse=True)
def fake_method(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(device: str) -> separate.Separator:
        return lambda wav, sr: (wav * 0.5, sr)

    monkeypatch.setitem(separate.METHODS, "fake", load)


def test_separate(ds: Dataset) -> None:
    with pytest.raises(FileNotFoundError, match="lyrics-aligner separate fake"):
        ds.audio_path("a1", "fake")

    done = list(separate.separate(ds, "fake", ["a1"], "cpu"))
    assert done == [("a1", ds.path("a1", "fake"))]
    assert ds.sources("a1") == ["original", "fake"]
    assert ds.sources("b2") == ["original"]

    voc, sr = sf.read(ds.audio_path("a1", "fake"))
    assert sr == SR
    np.testing.assert_allclose(voc, WAV * 0.5, atol=1e-4)


def test_skips_done_tracks(ds: Dataset) -> None:
    list(separate.separate(ds, "fake", ["a1"], "cpu"))
    assert list(separate.separate(ds, "fake", ["a1", "b2"], "cpu")) == [
        ("a1", None),
        ("b2", ds.path("b2", "fake")),
    ]
    assert list(separate.separate(ds, "fake", ["a1"], "cpu", force=True)) == [
        ("a1", ds.path("a1", "fake"))
    ]


def test_vocals_model() -> None:
    sources = ["drums", "vocals"]
    specialists: Any = SimpleNamespace(
        sources=sources, models=["d", "v"], weights=[[1, 0], [0, 1]]
    )
    assert separate.vocals_model(specialists) == "v"

    mixed: Any = SimpleNamespace(
        sources=sources, models=["a", "b"], weights=[[1, 1], [1, 1]]
    )
    assert separate.vocals_model(mixed) is mixed
