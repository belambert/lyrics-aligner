"""Look songs up on LRCLIB for their lyrics, and on Spotify for their track ids."""

import base64
import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from functools import cache
from typing import Any
from urllib.error import HTTPError

from lyrics_aligner.songs import Song

LRCLIB = "https://lrclib.net/api/get"
SPOTIFY_TOKEN = "https://accounts.spotify.com/api/token"
SPOTIFY_SEARCH = "https://api.spotify.com/v1/search"
AGENT = "lyrics-aligner"
MAX_GAP = 3.0  # seconds a match's length may differ from the song's


@dataclass(frozen=True)
class Lyrics:
    plain: str  # empty when LRCLIB has none
    synced: bool  # LRCLIB already has timings
    instrumental: bool


def lyrics(song: Song) -> Lyrics | None:
    """Return LRCLIB's lyrics for a song, or None if it doesn't know it."""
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
    return Lyrics(
        found.get("plainLyrics") or "",
        bool(found.get("syncedLyrics")),
        bool(found.get("instrumental")),
    )


def spotify_id(song: Song) -> str | None:
    """Search Spotify for a song's track id, or None without credentials or a match.

    Needs `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` from a Spotify app.
    """
    if not (
        os.environ.get("SPOTIFY_CLIENT_ID") and os.environ.get("SPOTIFY_CLIENT_SECRET")
    ):
        return None

    query = {
        "q": f"track:{song.title} artist:{song.artist}",
        "type": "track",
        "limit": 10,
    }
    url = f"{SPOTIFY_SEARCH}?{urllib.parse.urlencode(query)}"
    items = fetch(url, Authorization=f"Bearer {spotify_token()}")["tracks"]["items"]
    gaps = {t["id"]: abs(t["duration_ms"] / 1000 - song.duration) for t in items}
    best = min(gaps, key=gaps.__getitem__, default=None)
    return best if best and gaps[best] <= MAX_GAP else None


@cache
def spotify_token() -> str:
    """Return an app access token, by the client credentials flow."""
    auth = f"{os.environ['SPOTIFY_CLIENT_ID']}:{os.environ['SPOTIFY_CLIENT_SECRET']}"
    req = urllib.request.Request(
        SPOTIFY_TOKEN,
        data=b"grant_type=client_credentials",
        headers={"Authorization": f"Basic {base64.b64encode(auth.encode()).decode()}"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        token: str = json.load(r)["access_token"]
    return token


def fetch(url: str, **headers: str) -> Any:
    """GET a URL and parse its JSON."""
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, **headers})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)
