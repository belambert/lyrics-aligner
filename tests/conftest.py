import datasets
import pytest

# each audio version's audio, before the track id is added
AUDIO = {"original": bytes(range(256)) * 4, "vocals": b"just the vocals"}


@pytest.fixture
def data() -> dict[str, datasets.Dataset]:
    """Two audio versions of a two-track dataset, as `dataset.load` returns them."""
    return {
        v: hf_dataset(audio).cast_column("audio", datasets.Audio(decode=False))
        for v, audio in AUDIO.items()
    }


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
