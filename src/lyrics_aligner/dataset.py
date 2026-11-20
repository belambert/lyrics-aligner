"""The LRC-Bench Audio dataset and its separated-vocals versions, from Hugging Face."""

from dataclasses import dataclass
from typing import Any, Self

import datasets

ORIGINAL = "original"
# every audio version has the same tracks and lines
AUDIO_VERSIONS = {
    ORIGINAL: "blambert/lrc-bench-audio",
    "htdemucs": "blambert/lrc-bench-vocals-htdemucs",
    "htdemucs_ft": "blambert/lrc-bench-vocals-htdemucs-ft",
}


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

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> Self:
        """Return a dataset row's track, without its audio."""
        return cls(
            row["spotify_track_id"],
            row["title"],
            row["artists"],
            row["duration_ms"] / 1000,
            [Line(**ln) for ln in row["lines"]],
        )


def load(audio_version: str = ORIGINAL) -> datasets.Dataset:
    """Load an audio version's dataset, with each row's audio left as FLAC bytes."""
    ds = datasets.load_dataset(AUDIO_VERSIONS[audio_version], split="train")
    return ds.cast_column("audio", datasets.Audio(decode=False))
