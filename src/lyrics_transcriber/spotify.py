"""Resolve Spotify tracks, albums and playlists into track metadata."""

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass

import httpx

API = "https://api.spotify.com/v1"
KINDS = ("track", "album", "playlist")
REF_RE = re.compile(
    r"(?:spotify:|open\.spotify\.com/(?:intl-\w+/)?)(track|album|playlist)[:/](\w+)"
)


@dataclass
class Track:
    id: str
    title: str
    artist: str
    album: str
    duration: float  # seconds

    @property
    def name(self) -> str:
        return f"{self.artist} - {self.title}"


def parse_ref(ref: str) -> tuple[str | None, str]:
    """Split a Spotify URL, URI or bare ID into (kind, id); kind is None for bare IDs."""
    if m := REF_RE.search(ref):
        return m[1], m[2]
    if re.fullmatch(r"\w{22}", ref):
        return None, ref
    raise ValueError(f"not a Spotify URL, URI or ID: {ref}")


class Spotify:
    def __init__(self, client_id: str | None = None, client_secret: str | None = None):
        client_id = client_id or os.environ["SPOTIFY_CLIENT_ID"]
        client_secret = client_secret or os.environ["SPOTIFY_CLIENT_SECRET"]
        r = httpx.post(
            "https://accounts.spotify.com/api/token",
            data={"grant_type": "client_credentials"},
            auth=(client_id, client_secret),
        )
        r.raise_for_status()
        self.http = httpx.Client(
            base_url=API,
            headers={"Authorization": f"Bearer {r.json()['access_token']}"},
            timeout=30,
        )

    def tracks(self, ref: str) -> list[Track]:
        """Return the tracks for a track, album or playlist reference."""
        kind, id = parse_ref(ref)
        if kind:
            return list(getattr(self, f"_{kind}")(id))

        # bare IDs don't say what they are, so try each kind
        for kind in KINDS:
            try:
                return list(getattr(self, f"_{kind}")(id))
            except httpx.HTTPStatusError as e:
                if e.response.status_code not in (400, 404):
                    raise
        raise ValueError(f"no Spotify track, album or playlist with ID {id}")

    def _get(self, url: str, **params) -> dict:
        r = self.http.get(url, params=params)
        r.raise_for_status()
        return r.json()

    def _pages(self, url: str, **params) -> Iterator[dict]:
        page = self._get(url, **params)
        while True:
            yield from page["items"]
            if not page.get("next"):
                return
            page = self._get(page["next"])

    def _track(self, id: str) -> Iterator[Track]:
        t = self._get(f"/tracks/{id}")
        yield _to_track(t, t["album"]["name"])

    def _album(self, id: str) -> Iterator[Track]:
        album = self._get(f"/albums/{id}")
        for t in self._pages(f"/albums/{id}/tracks", limit=50):
            yield _to_track(t, album["name"])

    def _playlist(self, id: str) -> Iterator[Track]:
        for item in self._pages(f"/playlists/{id}/tracks", limit=100):
            t = item.get("track")
            # skip podcast episodes and unavailable/local tracks
            if t and t.get("type") == "track" and t.get("id"):
                yield _to_track(t, t["album"]["name"])


def _to_track(t: dict, album: str) -> Track:
    return Track(
        id=t["id"],
        title=t["name"],
        artist=", ".join(a["name"] for a in t["artists"]),
        album=album,
        duration=t["duration_ms"] / 1000,
    )
