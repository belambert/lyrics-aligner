"""Load the LRC-Bench Audio dataset and its separated-vocals versions."""

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pyarrow.dataset as pads
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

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


def download(repo: str) -> Path:
    """Download a Hugging Face dataset's parquet shards, returning its local directory."""
    dir = snapshot_download(
        repo, repo_type="dataset", allow_patterns=["data/*.parquet"]
    )
    return Path(dir)


class Dataset:
    """The benchmark's tracks, with each audio extracted to `cache/<audio>/`.

    An audio's dataset is only downloaded once it is first needed. The cache
    also holds each model's emissions; this class decides where everything goes.
    """

    def __init__(
        self,
        cache: Path = Path(".cache/lrc-bench"),
        audio: Mapping[str, str] = AUDIO,
        download: Callable[[str], Path] = download,
    ) -> None:
        self.cache = cache
        self.audio = audio
        self._download = download
        self._shards: dict[str, dict[str, Path]] = {ORIGINAL: {}}
        self._lock = threading.Lock()
        self.tracks: dict[str, Track] = {}

        for f in self._files(ORIGINAL):
            for r in pq.read_table(f, columns=META_COLS).to_pylist():
                lines = [Line(**ln) for ln in r["lines"]]
                t = Track(
                    r["spotify_track_id"],
                    r["title"],
                    r["artists"],
                    r["duration_ms"] / 1000,
                    lines,
                )
                self.tracks[t.id] = t
                self._shards[ORIGINAL][t.id] = f

    def audio_path(self, id: str, audio: str = ORIGINAL) -> Path:
        """Return the path of a track's `audio` as FLAC, extracting it on first use."""
        path = self.cache / audio / f"{id}.flac"
        if path.exists():
            return path

        rows = pads.dataset(self._shards_of(audio)[id]).to_table(
            columns=["audio"], filter=pads.field("spotify_track_id") == id
        )
        data = rows.column("audio")[0].as_py()["bytes"]
        with atomic_write(path) as tmp:
            tmp.write_bytes(data)
        return path

    def emissions_path(self, model: str, audio: str, id: str) -> Path:
        """Return where a model's emissions for a track's `audio` are cached."""
        return self.cache / "emissions" / model / audio / f"{id}.pt"

    def _shards_of(self, audio: str) -> dict[str, Path]:
        """Map each track to the parquet file holding its `audio`."""
        with self._lock:
            if audio not in self._shards:
                self._shards[audio] = {
                    id: f
                    for f in self._files(audio)
                    for id in pq.read_table(f, columns=["spotify_track_id"])
                    .column(0)
                    .to_pylist()
                }
            return self._shards[audio]

    def _files(self, audio: str) -> list[Path]:
        return sorted(self._download(self.audio[audio]).glob("data/*.parquet"))
