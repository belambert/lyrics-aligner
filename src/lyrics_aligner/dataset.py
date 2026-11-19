"""Load the LRC-Bench Audio dataset and its separated-vocals versions.

Each audio's dataset is only downloaded once it is first needed, and each track's
audio is extracted to `CACHE/<audio>/<id>.flac` on first use.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import datasets

from lyrics_aligner.files import atomic_write

CACHE = Path(".cache/lrc-bench")
ORIGINAL = "original"
# every kind of audio has the same tracks and lines
AUDIO = {
    ORIGINAL: "blambert/lrc-bench-audio",
    "htdemucs": "blambert/lrc-bench-vocals-htdemucs",
    "htdemucs_ft": "blambert/lrc-bench-vocals-htdemucs-ft",
}
META_COLS = ["spotify_track_id", "title", "artists", "duration_ms", "lines"]


@dataclass(frozen=True)
class Line:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Track:
    id: str
    title: str
    artists: list[str]
    duration: float
    lines: list[Line]


@cache
def tracks() -> dict[str, Track]:
    """Return the benchmark's tracks by id."""
    return {
        r["spotify_track_id"]: Track(
            r["spotify_track_id"],
            r["title"],
            r["artists"],
            r["duration_ms"] / 1000,
            [Line(**ln) for ln in r["lines"]],
        )
        for r in hf(ORIGINAL).select_columns(META_COLS)
    }


def audio_path(id: str, audio: str = ORIGINAL) -> Path:
    """Return the path of a track's `audio` as FLAC, extracting it on first use."""
    path = CACHE / audio / f"{id}.flac"
    if not path.exists():
        with atomic_write(path) as tmp:
            tmp.write_bytes(hf(audio)[rows(audio)[id]]["audio"]["bytes"])
    return path


# concurrent first calls may each load, which only wastes time: datasets caches on disk
@cache
def hf(audio: str) -> datasets.Dataset:
    """Return the `audio` dataset, with its audio left undecoded."""
    return load(AUDIO[audio]).cast_column("audio", datasets.Audio(decode=False))


@cache
def rows(audio: str) -> dict[str, int]:
    """Map each track id to its row in the `audio` dataset."""
    return {id: i for i, id in enumerate(hf(audio)["spotify_track_id"])}


def load(repo: str) -> datasets.Dataset:
    """Download a Hugging Face dataset's train split."""
    return datasets.load_dataset(repo, split="train")
