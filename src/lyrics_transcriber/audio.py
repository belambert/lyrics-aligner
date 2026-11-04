"""Find, download and decode track audio."""

import re
import subprocess
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import yt_dlp

from .spotify import Track

CANDIDATES = 5  # YouTube Music results, each needing a lookup for its duration
FALLBACK = 10  # regular YouTube results, which come with durations
# YouTube videos are often other recordings of the same length; skip obvious ones
OTHER_VERSION = re.compile(
    r"\b(live|concert|olympia|cover|karaok[eé]|remix|acoustic|instrumental|"
    r"version|archive|ina|reprise|tribute|piano)\b",
    re.I,
)
OPTS = {"quiet": True, "no_warnings": True, "noprogress": True}


class NoMatchError(Exception):
    pass


def download(
    track: Track, dir: Path, max_drift: float = 2.0, videos: bool = False
) -> Path:
    """Download the YouTube Music song closest in length to the track.

    Timings come from this audio, so a version whose length differs from Spotify's
    (an extra intro, a radio edit) would shift every line; those are rejected. With
    videos, regular YouTube is tried when YouTube Music has no match; that finds
    more songs, but sometimes a live or cover recording of the same length.
    """
    out = dir / f"{track.id}.m4a"
    if out.exists():
        return out

    music = f"https://music.youtube.com/search?q={quote_plus(track.name)}#songs"
    pick = lambda results: closest(results, track.duration, max_drift)
    best = pick(search(music, CANDIDATES, full=True))
    if not best and videos:
        found = search(f"ytsearch{FALLBACK}:{track.name}", FALLBACK)
        best = pick([v for v in found if not OTHER_VERSION.search(v["title"])])
    if not best:
        raise NoMatchError(
            f"no YouTube song within {max_drift}s of {track.duration:.0f}s"
        )

    dl_opts = OPTS | {"format": "bestaudio[ext=m4a]/bestaudio", "outtmpl": str(out)}
    with yt_dlp.YoutubeDL(dl_opts) as ydl:
        ydl.download([best["url"]])
    return out


def search(query: str, n: int, full: bool = False) -> list[dict]:
    """Return the top n results for a search URL or ytsearch query."""
    with yt_dlp.YoutubeDL(OPTS | {"extract_flat": True, "playlistend": n}) as ydl:
        entries = ydl.extract_info(query, download=False)["entries"][:n]
    if not full:
        return entries

    # flat YouTube Music results don't include durations
    with yt_dlp.YoutubeDL(OPTS) as ydl:
        return [
            ydl.extract_info(e["url"], download=False) | {"url": e["url"]}
            for e in entries
        ]


def closest(results: list[dict], duration: float, max_drift: float) -> dict | None:
    """Pick the result nearest in length, if any is within max_drift seconds."""
    timed = [r for r in results if r.get("duration")]
    best = min(timed, key=lambda r: abs(r["duration"] - duration), default=None)
    return best if best and abs(best["duration"] - duration) <= max_drift else None


def load(path: Path, sr: int, channels: int = 1) -> np.ndarray:
    """Decode audio with ffmpeg into a float32 array of shape (channels, samples)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le"]
    cmd += ["-ac", str(channels), "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels).T.copy()
