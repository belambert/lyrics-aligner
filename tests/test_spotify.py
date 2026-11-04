import httpx
import pytest

from lyrics_transcriber import spotify


def fake_spotify(monkeypatch, handler) -> spotify.Spotify:
    monkeypatch.setattr(spotify.auth, "access_token", lambda: "tok")
    s = spotify.Spotify()
    s.http = httpx.Client(base_url=spotify.API, transport=httpx.MockTransport(handler))
    return s


def track(i: int) -> dict:
    return {
        "id": f"t{i}",
        "name": f"Song {i}",
        "type": "track",
        "duration_ms": 1000,
        "artists": [{"name": "A"}, {"name": "B"}],
        "album": {"name": "Album"},
    }


def test_playlist_follows_next_links(monkeypatch):
    def handler(req: httpx.Request) -> httpx.Response:
        offset = int(req.url.params.get("offset", 0))
        nxt = f"{spotify.API}/playlists/p/items?offset={offset + 2}&limit=2"
        return httpx.Response(
            200,
            json={
                "items": [{"item": track(offset)}, {"track": track(offset + 1)}],
                "next": nxt if offset < 2 else None,
            },
        )

    tracks = fake_spotify(monkeypatch, handler).tracks("spotify:playlist:p")
    assert [t.id for t in tracks] == ["t0", "t1", "t2", "t3"]
    assert tracks[0].artist == "A, B"


def test_unreadable_playlist_explains_why(monkeypatch):
    s = fake_spotify(monkeypatch, lambda req: httpx.Response(403))
    with pytest.raises(PermissionError, match="owns"):
        s.tracks("spotify:playlist:p")
