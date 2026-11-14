"""Save, load and score aligners' line timings."""

import json
import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from lyrics_aligner.dataset import Track

DIR = Path("alignments")
EARLY, LATE = 0.1, 0.5  # a start this far before or after the reference is a hit

Span = tuple[float, float]
# track id -> each line's (start, end), or None where it wasn't timed
Timings = Mapping[str, list[Span | None]]


@dataclass(frozen=True)
class Score:
    lines: int
    in_window: float  # share of all reference lines, the benchmark's main metric
    predicted: float
    median: float  # of |error| over predicted lines, in seconds
    mean: float

    def __str__(self) -> str:
        return (
            f"{self.in_window:.1%} of {self.lines} lines in window, "
            f"{self.predicted:.1%} predicted, "
            f"median |d| {self.median:.2f}s, mean |d| {self.mean:.2f}s"
        )


def score(tracks: Mapping[str, Track], timings: Timings) -> Score:
    """Score predicted line starts against the reference, as the benchmark defines it."""
    errs = [
        p[0] - ref.start
        for id, spans in timings.items()
        for ref, p in zip(tracks[id].lines, spans, strict=True)
        if p is not None
    ]
    n = sum(len(tracks[id].lines) for id in timings)
    abs_errs = [abs(d) for d in errs] or [float("nan")]
    return Score(
        lines=n,
        in_window=sum(-EARLY <= d <= LATE for d in errs) / n,
        predicted=len(errs) / n,
        median=statistics.median(abs_errs),
        mean=statistics.mean(abs_errs),
    )


def save(name: str, timings: Timings, dir: Path = DIR, **meta: object) -> Path:
    """Write an alignment run to `dir/<name>.json`; it holds timings only, no lyrics."""
    path = dir / f"{name}.json"
    dir.mkdir(parents=True, exist_ok=True)
    data = {**meta, "created": datetime.now().isoformat(timespec="seconds")}

    # one track per line keeps the file small and its diffs readable
    head = json.dumps(data)[:-1]
    rows = ",\n".join(
        f"  {json.dumps(id)}: {json.dumps(s)}" for id, s in timings.items()
    )
    path.write_text(f'{head}, "tracks": {{\n{rows}\n}}}}\n')
    return path


def load_all(dir: Path = DIR) -> dict[str, dict[str, list[Span | None]]]:
    """Return every saved run's timings, by run name."""
    runs = {}
    for f in sorted(dir.glob("*.json")):
        tracks = json.loads(f.read_text())["tracks"]
        runs[f.stem] = {
            id: [tuple(s) if s else None for s in spans] for id, spans in tracks.items()
        }
    return runs
