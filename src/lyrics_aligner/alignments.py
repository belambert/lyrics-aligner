"""Save, load and score aligners' line timings."""

import json
import statistics
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from lyrics_aligner.dataset import Track

DIR = Path("alignments")
WITHIN = (0.2, 0.5, 1.0, 5.0)  # error thresholds in seconds

Span = tuple[float, float]
# track id -> each line's (start, end), or None where it wasn't timed
Timings = Mapping[str, list[Span | None]]


@dataclass(frozen=True)
class Score:
    lines: int
    predicted: float
    within: dict[float, float]  # threshold -> share of all lines timed this close
    median: float  # of |error| over predicted lines, in seconds
    mean: float

    def __str__(self) -> str:
        within = ", ".join(f"{t:g}s {v:.1%}" for t, v in self.within.items())
        return (
            f"{self.lines} lines, {self.predicted:.1%} predicted; within {within}; "
            f"median |d| {self.median:.2f}s, mean |d| {self.mean:.2f}s"
        )


def score(tracks: Mapping[str, Track], timings: Timings) -> Score:
    """Score predicted line starts against the reference starts."""
    errs = [
        abs(p[0] - ref.start)
        for id, spans in timings.items()
        for ref, p in zip(tracks[id].lines, spans, strict=True)
        if p is not None
    ]
    n = sum(len(tracks[id].lines) for id in timings)
    return Score(
        lines=n,
        predicted=len(errs) / n,
        within={t: sum(d <= t for d in errs) / n for t in WITHIN},
        median=statistics.median(errs or [float("nan")]),
        mean=statistics.mean(errs or [float("nan")]),
    )


def run_name(
    aligner: str, source: str, star: float | None = None, star_words: bool = False
) -> str:
    """Name a run `<aligner>[-star<C>[-words]]-<source>`, as its file is named."""
    parts = [aligner]
    if star is not None:
        parts.append(f"star{star:g}")
        if star_words:
            parts.append("words")
    parts.append(source)
    return "-".join(parts)


def commit() -> str | None:
    """Return the git commit this code is at, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def save(name: str, timings: Timings, dir: Path = DIR, **meta: object) -> Path:
    """Write an alignment run to `dir/<name>.json`; it holds timings only, no lyrics.

    Besides `meta`, the run records the code's git commit and when it was created.
    """
    path = dir / f"{name}.json"
    dir.mkdir(parents=True, exist_ok=True)
    created = datetime.now().isoformat(timespec="seconds")
    data = {**meta, "commit": commit(), "created": created}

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
