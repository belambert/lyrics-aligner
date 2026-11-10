"""Resolve Spotify tracks, albums and playlists into track metadata."""

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass

import httpx

from . import auth

API = "https://api.spotify.com/v1"
KINDS = ("track", "album", "playlist")
RETRIES = 6  # for rate limits
MAX_WAIT = 120  # seconds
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
    def __init__(self):
        self.http = httpx.Client(
            base_url=API,
            headers={"Authorization": f"Bearer {auth.access_token()}"},
            timeout=30,
        )

    def me(self) -> dict:
        return self._get("/me")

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
        # httpx replaces a URL's query string with `params` even when it's empty,
        # which would strip the offset from Spotify's "next" page links
        for _ in range(RETRIES):
            r = self.http.get(url, params=params or None)
            wait = float(r.headers.get("Retry-After", 5))
            # a long ban isn't worth sitting through; fail and let the user retry
            if r.status_code != 429 or wait > MAX_WAIT:
                break
            time.sleep(wait)
        if r.status_code == 429:
            raise RuntimeError(
                f"Spotify is rate-limiting this app; try again in {wait / 3600:.1f} hours"
            )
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
        try:
            yield from self._playlist_items(id)
        except httpx.HTTPStatusError as e:
            if e.response.status_code not in (403, 404):
                raise
            raise PermissionError(
                f"Spotify won't share playlist {id}: new Spotify apps can only read "
                "playlists the logged-in user owns (run `login` if you haven't). "
                "Copy its tracks into a playlist of your own and use that instead."
            ) from e

    def _playlist_items(self, id: str) -> Iterator[Track]:
        for entry in self._pages(f"/playlists/{id}/items", limit=50):
            # newer responses call the track "item"; older ones called it "track"
            t = entry.get("item") or entry.get("track")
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
