from collections.abc import Iterator
from pathlib import Path

import datasets
import pytest

from lyrics_aligner import dataset

# each audio version's audio, before the track id is added
AUDIO = {"original": bytes(range(256)) * 4, "vocals": b"just the vocals"}


@pytest.fixture(autouse=True)
def fake_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Swap in a two-track dataset with original and vocals audio.

    Yields the repos loaded so far. Autouse, so no test reaches Hugging Face or
    sees another test's cached data.
    """
    loaded: list[str] = []

    def load(repo: str) -> datasets.Dataset:
        loaded.append(repo)
        return hf_dataset(AUDIO[repo.removeprefix("user/")])

    monkeypatch.setattr(dataset, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(dataset, "AUDIO_VERSIONS", {a: f"user/{a}" for a in AUDIO})
    monkeypatch.setattr(dataset, "load", load)
    clear()
    yield loaded
    clear()


def clear() -> None:
    for f in (dataset.tracks, dataset.hf, dataset.rows):
        f.cache_clear()


def hf_dataset(audio: bytes) -> datasets.Dataset:
    """Two tracks laid out like the benchmark's datasets, with `audio` plus the id."""
    return datasets.Dataset.from_list(
        [
            {
                "spotify_track_id": id,
                "title": f"Song {id}",
                "artists": ["Someone"],
                "duration_ms": 61500,
                "lines": [{"start": 1.0, "end": 2.5, "text": "hello"}],
                "audio": {"bytes": audio + id.encode(), "path": None},
            }
            for id in ["a1", "b2"]
        ]
    )
