from typing import Any

import pytest
from conftest import AUDIO, hf_dataset

from lyrics_aligner import dataset
from lyrics_aligner.dataset import Track


def test_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def load_dataset(repo: str, split: str) -> Any:
        assert (repo, split) == ("blambert/lrc-bench-vocals-htdemucs", "train")
        return hf_dataset(AUDIO["vocals"])

    monkeypatch.setattr(dataset.datasets, "load_dataset", load_dataset)
    ds = dataset.load("htdemucs")
    assert ds[1]["audio"]["bytes"] == AUDIO["vocals"] + b"b2"


def test_track_from_dict() -> None:
    t = Track.from_dict(hf_dataset(b"")[1])
    assert (t.id, t.duration) == ("b2", 61.5)
    assert t.lines[0].text == "hello"
