from pathlib import Path

import datasets
import pytest

from lyrics_aligner.dataset import Dataset

AUDIO = {"original": bytes(range(256)) * 4, "vocals": b"just the vocals"}


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    """A two-track dataset with original and vocals audio."""
    return Dataset(
        cache=tmp_path / "cache",
        audio={"original": "user/original", "vocals": "user/vocals"},
        load=lambda repo: hf_dataset(AUDIO[repo.removeprefix("user/")]),
    )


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
