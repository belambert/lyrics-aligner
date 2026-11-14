"""Load the LRC-Bench Audio dataset."""

from dataclasses import dataclass
from pathlib import Path

import pyarrow.dataset as pads
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO = "blambert/lrc-bench-audio"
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


class Dataset:
    """The benchmark's tracks, with each track's audio extracted to disk on demand."""

    def __init__(
        self, root: Path | None = None, cache: Path = Path(".cache/lrc-bench-audio")
    ) -> None:
        self.root = root or Path(
            snapshot_download(
                REPO, repo_type="dataset", allow_patterns=["data/*.parquet"]
            )
        )
        self.cache = cache
        self.tracks: dict[str, Track] = {}
        self._shard: dict[str, Path] = {}

        for f in sorted(self.root.glob("data/*.parquet")):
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
                self._shard[t.id] = f

    def audio_path(self, id: str) -> Path:
        """Return the path of a track's FLAC recording, extracting it if needed."""
        path = self.cache / f"{id}.flac"
        if path.exists():
            return path

        rows = pads.dataset(self._shard[id]).to_table(
            columns=["audio"], filter=pads.field("spotify_track_id") == id
        )
        self.cache.mkdir(parents=True, exist_ok=True)

        # write then rename so concurrent requests never see a partial file
        tmp = path.with_suffix(f".{id}.tmp")
        tmp.write_bytes(rows.column("audio")[0].as_py()["bytes"])
        tmp.replace(path)
        return path
