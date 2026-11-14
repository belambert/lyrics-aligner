"""Load the LRC-Bench Audio dataset."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pyarrow.dataset as pads
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO = "blambert/lrc-bench-audio"
ORIGINAL = "original"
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
    """The benchmark's tracks, with each version of their audio cached under `cache/<source>/`."""

    def __init__(
        self, root: Path | None = None, cache: Path = Path(".cache/lrc-bench")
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

    def audio_path(self, id: str, source: str = ORIGINAL) -> Path:
        """Return the path of a track's audio from `source`, such as a separation method.

        The original recording is extracted on first use; other sources must
        already have been made, e.g. with `lyrics-aligner separate`.
        """
        path = self.path(id, source)
        if path.exists():
            return path
        if source != ORIGINAL:
            raise FileNotFoundError(f"{path} (run `lyrics-aligner separate {source}`)")

        rows = pads.dataset(self._shard[id]).to_table(
            columns=["audio"], filter=pads.field("spotify_track_id") == id
        )
        write_atomic(
            path, lambda p: p.write_bytes(rows.column("audio")[0].as_py()["bytes"])
        )
        return path

    def path(self, id: str, source: str) -> Path:
        """Return where a track's audio from `source` is stored, whether or not it exists."""
        return self.cache / source / f"{id}.flac"

    def sources(self, id: str) -> list[str]:
        """List the sources a track's audio is available from."""
        made = self.cache.glob(f"*/{id}.flac")
        return [ORIGINAL] + sorted(
            p.parent.name for p in made if p.parent.name != ORIGINAL
        )


def write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """Write a file via a temporary one, so readers never see it half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    write(tmp)
    tmp.replace(path)
