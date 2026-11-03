"""Read and write LRC files, carrying the track metadata needed to publish them."""

import re
from pathlib import Path

from .spotify import Track
from .sync import Line

GAP = 4.0  # seconds of silence after a line before it's marked with a blank line
TAGS = {"id": "id", "ti": "title", "ar": "artist", "al": "album", "length": "duration"}
TIME_RE = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\](.*)$")
TAG_RE = re.compile(r"^\[(\w+):(.*)\]$")


def stamp(t: float) -> str:
    m, s = divmod(round(t * 100), 6000)
    return f"[{m:02d}:{s / 100:05.2f}]"


def synced(lines: list[Line]) -> str:
    """Format lines as LRC, with blank lines marking long instrumental gaps."""
    out = []
    for line, nxt in zip(lines, lines[1:] + [None]):
        out.append(f"{stamp(line.start)} {line.text}")
        if nxt is None or nxt.start - line.end > GAP:
            out.append(stamp(line.end))
    return "\n".join(out)


def write(path: Path, track: Track, lines: list[Line], source: str) -> None:
    """Write an LRC file whose header holds the track metadata and how it was made."""
    header = [
        f"[id:{track.id}]",
        f"[ti:{track.title}]",
        f"[ar:{track.artist}]",
        f"[al:{track.album}]",
        f"[length:{track.duration:.2f}]",
        f"[re:lyrics-transcriber ({source})]",
    ]
    # scores are for review only; LRC readers ignore unknown tags
    worst = sorted(lines, key=lambda l: l.score)[:3]
    header += [
        f"[#:low score {l.score:.2f} at {stamp(l.start)} {l.text}]" for l in worst
    ]
    path.write_text("\n".join(header) + "\n" + synced(lines) + "\n")


def read(path: Path) -> tuple[Track, str, str]:
    """Return the track, plain lyrics and synced lyrics from an LRC file."""
    meta: dict[str, str] = {}
    body, texts = [], []
    for raw in path.read_text().splitlines():
        if t := TIME_RE.match(raw.strip()):
            body.append(raw.strip())
            texts.append(t[3].strip())
        elif (m := TAG_RE.match(raw.strip())) and m[1] in TAGS:
            meta[TAGS[m[1]]] = m[2].strip()

    duration = float(meta.pop("duration"))
    track = Track(**meta, duration=duration)  # type: ignore[arg-type]
    # blank timed lines mark gaps, which become stanza breaks in the plain lyrics
    plain = re.sub(r"\n{3,}", "\n\n", "\n".join(texts)).strip()
    return track, plain, "\n".join(body)
