"""Find, download and decode track audio."""

import subprocess
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import yt_dlp

from .spotify import Track

CANDIDATES = 5


class NoMatchError(Exception):
    pass


def download(track: Track, dir: Path, max_drift: float = 2.0) -> Path:
    """Download the YouTube Music song closest in length to the track.

    Timings come from this audio, so a version whose length differs from Spotify's
    (an extra intro, a radio edit) would shift every line; those are rejected.
    """
    out = dir / f"{track.id}.m4a"
    if out.exists():
        return out

    url = f"https://music.youtube.com/search?q={quote_plus(track.name)}#songs"
    opts = {"quiet": True, "no_warnings": True, "noprogress": True}
    with yt_dlp.YoutubeDL(
        opts | {"extract_flat": True, "playlistend": CANDIDATES}
    ) as ydl:
        entries = ydl.extract_info(url, download=False)["entries"]

    # flat search results don't include durations
    with yt_dlp.YoutubeDL(opts) as ydl:
        infos = [ydl.extract_info(e["url"], download=False) for e in entries]
    best = min(infos, key=lambda i: abs(i["duration"] - track.duration), default=None)
    if not best or abs(best["duration"] - track.duration) > max_drift:
        raise NoMatchError(
            f"no YouTube Music song within {max_drift}s of {track.duration:.0f}s"
        )

    dl_opts = opts | {"format": "bestaudio[ext=m4a]/bestaudio", "outtmpl": str(out)}
    with yt_dlp.YoutubeDL(dl_opts) as ydl:
        ydl.download([best["webpage_url"]])
    return out


def load(path: Path, sr: int, channels: int = 1) -> np.ndarray:
    """Decode audio with ffmpeg into a float32 array of shape (channels, samples)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le"]
    cmd += ["-ac", str(channels), "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels).T.copy()
