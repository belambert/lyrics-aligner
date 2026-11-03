"""LRCLIB client: look up existing lyrics and publish new ones."""

import hashlib
import itertools
import time
from importlib.metadata import version

import httpx

from .spotify import Track

API = "https://lrclib.net/api"
RETRIES = 6  # for rate limits and transient server errors
USER_AGENT = (
    f"lyrics-transcriber v{version('lyrics-transcriber')} "
    "(https://github.com/belambert/lyrics-transcriber)"
)


class LRCLib:
    def __init__(self):
        self.http = httpx.Client(
            base_url=API, headers={"User-Agent": USER_AGENT}, timeout=30
        )

    def get(self, track: Track) -> dict | None:
        """Return the LRCLIB record matching the track, or None if there isn't one."""
        r = self._request(
            "GET",
            "/get",
            params={
                "track_name": track.title,
                "artist_name": track.artist,
                "album_name": track.album,
                "duration": round(track.duration),
            },
        )
        return None if r.status_code == 404 else r.json()

    def publish(self, track: Track, plain: str, synced: str) -> None:
        """Publish lyrics for a track, solving LRCLIB's proof-of-work challenge first."""
        challenge = self._request("POST", "/request-challenge").json()
        nonce = solve_challenge(challenge["prefix"], challenge["target"])
        self._request(
            "POST",
            "/publish",
            headers={"X-Publish-Token": f"{challenge['prefix']}:{nonce}"},
            json={
                "trackName": track.title,
                "artistName": track.artist,
                "albumName": track.album,
                "duration": round(track.duration),
                "plainLyrics": plain,
                "syncedLyrics": synced,
            },
        )

    def _request(self, method: str, url: str, **kw) -> httpx.Response:
        for attempt in range(RETRIES):
            r = self.http.request(method, url, **kw)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 5)))
            elif r.status_code in (502, 503, 504) and attempt < RETRIES - 1:
                time.sleep(2**attempt)
            else:
                break

        if r.status_code != 404:
            r.raise_for_status()
        # LRCLIB asks clients to space out requests
        time.sleep(0.3)
        return r


def solve_challenge(prefix: str, target: str) -> str:
    """Find a nonce whose sha256(prefix + nonce) is at most the target."""
    goal = bytes.fromhex(target)
    for nonce in itertools.count():
        if hashlib.sha256(f"{prefix}{nonce}".encode()).digest() <= goal:
            return str(nonce)
    raise AssertionError("unreachable")
