"""Load the LRC-Bench Audio dataset and its separated-vocals versions."""

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pyarrow.dataset as pads
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

ORIGINAL = "original"
# every source is the same tracks and lines, with different audio
SOURCES = {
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
    """The benchmark's tracks, with each source's audio extracted to `cache/<source>/`.

    A source's dataset is only downloaded once its audio is first needed. The cache
    also holds each aligner's emissions; this class decides where everything goes.
    """

    def __init__(
        self,
        cache: Path = Path(".cache/lrc-bench"),
        sources: Mapping[str, str] = SOURCES,
        download: Callable[[str], Path] = download,
    ) -> None:
        self.cache = cache
        self.sources = sources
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

    def audio_path(self, id: str, source: str = ORIGINAL) -> Path:
        """Return the path of a track's FLAC audio from `source`, extracting it on first use."""
        path = self.cache / source / f"{id}.flac"
        if path.exists():
            return path

        rows = pads.dataset(self._shards_of(source)[id]).to_table(
            columns=["audio"], filter=pads.field("spotify_track_id") == id
        )
        audio = rows.column("audio")[0].as_py()["bytes"]

        # write then rename so concurrent readers never see a partial file
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(audio)
        tmp.replace(path)
        return path

    def emissions_path(self, aligner: str, key: str, source: str, id: str) -> Path:
        """Return where an aligner's emissions for a track's `source` audio are cached.

        `key` stands for what produced them, such as the model revision and windowing,
        so emissions made under other settings are never reused.
        """
        return self.cache / "emissions" / aligner / key / source / f"{id}.pt"

    def _shards_of(self, source: str) -> dict[str, Path]:
        """Map each track to the parquet file holding its audio from `source`."""
        with self._lock:
            if source not in self._shards:
                self._shards[source] = {
                    id: f
                    for f in self._files(source)
                    for id in pq.read_table(f, columns=["spotify_track_id"])
                    .column(0)
                    .to_pylist()
                }
            return self._shards[source]

    def _files(self, source: str) -> list[Path]:
        return sorted(self._download(self.sources[source]).glob("data/*.parquet"))
