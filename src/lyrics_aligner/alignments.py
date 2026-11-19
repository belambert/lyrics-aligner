"""Save, load and score aligners' line timings."""

import json
import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from lyrics_aligner.dataset import Track

DIR = Path("alignments")
WITHIN = (0.2, 0.5, 1.0, 5.0)  # error thresholds in seconds
NAN = float("nan")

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
    worst: float  # the largest |error|
    # the same for line ends
    end_within: dict[float, float]
    end_median: float
    end_mean: float

    def __str__(self) -> str:
        within = ", ".join(f"{t:g}s {v:.1%}" for t, v in self.within.items())
        end_within = ", ".join(f"{t:g}s {v:.1%}" for t, v in self.end_within.items())
        return (
            f"{self.lines} lines, {self.predicted:.1%} predicted; within {within}; "
            f"median |d| {self.median:.2f}s, mean |d| {self.mean:.2f}s\n"
            f"  ends: within {end_within}; "
            f"median |d| {self.end_median:.2f}s, mean |d| {self.end_mean:.2f}s"
        )


def score(tracks: Mapping[str, Track], timings: Timings) -> Score:
    """Score predicted line starts and ends against the reference."""
    pairs = [
        (ref, p)
        for id, spans in timings.items()
        for ref, p in zip(tracks[id].lines, spans, strict=True)
        if p is not None
    ]
    starts = [abs(p[0] - ref.start) for ref, p in pairs]
    ends = [abs(p[1] - ref.end) for ref, p in pairs]
    n = sum(len(tracks[id].lines) for id in timings)
    return Score(
        lines=n,
        predicted=len(pairs) / n,
        within=_within(starts, n),
        median=statistics.median(starts or [NAN]),
        mean=statistics.mean(starts or [NAN]),
        worst=max(starts, default=NAN),
        end_within=_within(ends, n),
        end_median=statistics.median(ends or [NAN]),
        end_mean=statistics.mean(ends or [NAN]),
    )


def _within(errs: list[float], n: int) -> dict[float, float]:
    return {t: sum(d <= t for d in errs) / n for t in WITHIN}


def by_track(tracks: Mapping[str, Track], timings: Timings) -> list[tuple[str, Score]]:
    """Score each track on its own, the one with the worst start error first.

    Tracks with no lines timed at all come first.
    """
    scores = [(id, score(tracks, {id: spans})) for id, spans in timings.items()]
    return sorted(
        scores,
        key=lambda s: math.inf if math.isnan(s[1].worst) else s[1].worst,
        reverse=True,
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
