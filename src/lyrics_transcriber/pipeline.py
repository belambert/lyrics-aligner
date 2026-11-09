"""Process one track: check LRCLIB, fetch audio, time the lyrics, write an LRC file."""

import re
from pathlib import Path

from spt_dl import Client

from . import lrc
from .lrclib import LRCLib
from .spotify import Track
from .sync import AlignError, Syncer

SECTION_RE = re.compile(
    r"^\s*[\[(](verse|chorus|bridge|intro|outro|hook|pre-chorus|refrain)\b.*[\])]\s*$",
    re.I,
)


def lrc_path(out: Path, track: Track) -> Path:
    safe = re.sub(r'[\\/:*?"<>|]', "_", track.name)
    return out / f"{safe}.lrc"


def process(
    track: Track,
    syncer: Syncer,
    lrclib: LRCLib,
    recorder: Client,
    out: Path,
    cache: Path,
    force: bool = False,
) -> str:
    """Create an LRC file for the track, returning a short status message."""
    path = lrc_path(out, track)
    if path.exists() and not force:
        return f"already done: {path}"

    record = lrclib.get(track)
    if record and record["syncedLyrics"] and not force:
        return "skipped: LRCLIB already has synced lyrics"
    if record and record["instrumental"]:
        return "skipped: instrumental"

    vocals = syncer.vocals(recorder.record(track.id, cache))
    lines, source = None, "transcribed"
    if record and record["plainLyrics"]:
        text = [
            l
            for l in record["plainLyrics"].splitlines()
            if l.strip() and not SECTION_RE.match(l)
        ]
        try:
            lines, source = syncer.align(vocals, text), "aligned"
        except AlignError:
            pass  # e.g. only symbols left once section markers are gone
    lines = lines or syncer.transcribe(vocals)

    lrc.write(path, track, lines, source)
    return f"{source}: {path}"
