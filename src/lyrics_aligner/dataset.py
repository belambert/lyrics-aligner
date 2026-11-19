"""Load the LRC-Bench Audio dataset and its separated-vocals versions."""

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import datasets

from lyrics_aligner.files import atomic_write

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


def load(repo: str) -> datasets.Dataset:
    """Download a Hugging Face dataset's train split."""
    return datasets.load_dataset(repo, split="train")


class Dataset:
    """The benchmark's tracks, with each audio extracted to `cache/<audio>/`.

    An audio's dataset is only downloaded once it is first needed. The cache
    also holds each model's emissions; this class decides where everything goes.
    """

    def __init__(
        self,
        cache: Path = Path(".cache/lrc-bench"),
        audio: Mapping[str, str] = AUDIO,
        load: Callable[[str], datasets.Dataset] = load,
    ) -> None:
        self.cache = cache
        self.audio = audio
        self._load = load
        self._data: dict[str, tuple[datasets.Dataset, dict[str, int]]] = {}
        self._lock = threading.Lock()

        self.tracks = {
            r["spotify_track_id"]: Track(
                r["spotify_track_id"],
                r["title"],
                r["artists"],
                r["duration_ms"] / 1000,
                [Line(**ln) for ln in r["lines"]],
            )
            for r in self._rows(ORIGINAL)[0].select_columns(META_COLS)
        }

    def audio_path(self, id: str, audio: str = ORIGINAL) -> Path:
        """Return the path of a track's `audio` as FLAC, extracting it on first use."""
        path = self.cache / audio / f"{id}.flac"
        if path.exists():
            return path

        data, rows = self._rows(audio)
        with atomic_write(path) as tmp:
            tmp.write_bytes(data[rows[id]]["audio"]["bytes"])
        return path

    def emissions_path(self, model: str, audio: str, id: str) -> Path:
        """Return where a model's emissions for a track's `audio` are cached."""
        return self.cache / "emissions" / model / audio / f"{id}.pt"

    def _rows(self, audio: str) -> tuple[datasets.Dataset, dict[str, int]]:
        """Return the `audio` dataset, undecoded, and each track's row in it."""
        with self._lock:
            if audio not in self._data:
                data = self._load(self.audio[audio]).cast_column(
                    "audio", datasets.Audio(decode=False)
                )
                ids = data["spotify_track_id"]
                self._data[audio] = data, {id: i for i, id in enumerate(ids)}
            return self._data[audio]
