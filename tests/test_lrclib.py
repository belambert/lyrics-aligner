from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest

from lyrics_aligner import lrclib
from lyrics_aligner.lrclib import Lyrics
from lyrics_aligner.songs import Song

SONG = Song(Path("a.flac"), "Chat noir", "Louis Chedid", "Album", 175.75, None)


def test_lyrics(monkeypatch: pytest.MonkeyPatch) -> None:
    urls = []

    def fetch(url: str) -> Any:
        urls.append(url)
        return {"plainLyrics": "Un\nDeux", "syncedLyrics": None, "instrumental": False}

    monkeypatch.setattr(lrclib, "fetch", fetch)
    assert lrclib.lyrics(SONG) == Lyrics("Un\nDeux", False)
    assert urls == [
        f"{lrclib.LRCLIB}?track_name=Chat+noir&artist_name=Louis+Chedid&duration=176"
    ]


def test_lyrics_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    def fetch(url: str) -> Any:
        raise HTTPError(url, 404, "Not Found", None, None)  # type: ignore[arg-type]

    monkeypatch.setattr(lrclib, "fetch", fetch)
    assert lrclib.lyrics(SONG) is None


def test_lyrics_from_synced(monkeypatch: pytest.MonkeyPatch) -> None:
    synced = "[00:01.00] Un\n[00:02.50]\n[00:03.00][00:09.00] Deux"
    found = {"plainLyrics": None, "syncedLyrics": synced, "instrumental": False}
    monkeypatch.setattr(lrclib, "fetch", lambda url: found)
    assert lrclib.lyrics(SONG) == Lyrics("Un\n\nDeux", False)
