from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest

from lyrics_aligner import lookup
from lyrics_aligner.lookup import Lyrics
from lyrics_aligner.songs import Song

SONG = Song(Path("a.flac"), "Chat noir", "Louis Chedid", "Album", 175.75, None)


def test_lyrics(monkeypatch: pytest.MonkeyPatch) -> None:
    urls = []

    def fetch(url: str) -> Any:
        urls.append(url)
        return {"plainLyrics": "Un\nDeux", "syncedLyrics": None, "instrumental": False}

    monkeypatch.setattr(lookup, "fetch", fetch)
    assert lookup.lyrics(SONG) == Lyrics("Un\nDeux", False, False)
    assert urls == [
        f"{lookup.LRCLIB}?track_name=Chat+noir&artist_name=Louis+Chedid&duration=176"
    ]


def test_lyrics_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    def fetch(url: str) -> Any:
        raise HTTPError(url, 404, "Not Found", None, None)  # type: ignore[arg-type]

    monkeypatch.setattr(lookup, "fetch", fetch)
    assert lookup.lyrics(SONG) is None


def test_spotify_id_needs_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)
    assert lookup.spotify_id(SONG) is None
