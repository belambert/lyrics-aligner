"""Look songs' lyrics up on LRCLIB."""

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError

from lyrics_aligner.songs import Song

LRCLIB = "https://lrclib.net/api/get"
AGENT = "lyrics-aligner"
STAMP = re.compile(r"^(\[\d+:\d+(?:\.\d+)?\])+ ?", re.M)  # LRC line timestamps


@dataclass(frozen=True)
class Lyrics:
    plain: str  # empty when LRCLIB has none
    instrumental: bool


def lyrics(song: Song) -> Lyrics | None:
    """Return LRCLIB's lyrics for a song, or None if it doesn't know it.

    Where LRCLIB only has synced lyrics, their text is used, without the timings.
    """
    # album is left out, since tags often name another release of the same recording
    query = {
        "track_name": song.title,
        "artist_name": song.artist,
        "duration": round(song.duration),
    }
    try:
        found = fetch(f"{LRCLIB}?{urllib.parse.urlencode(query)}")
    except HTTPError as e:
        if e.code == 404:
            return None
        raise
    plain = found.get("plainLyrics") or STAMP.sub("", found.get("syncedLyrics") or "")
    return Lyrics(plain, bool(found.get("instrumental")))


def fetch(url: str) -> Any:
    """GET a URL and parse its JSON."""
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)
