import json
import time
from urllib.parse import parse_qs, urlparse

import pytest

from lyrics_transcriber import auth


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Point token storage at a temp dir and record calls to Spotify's token endpoint."""
    monkeypatch.setattr(auth, "TOKEN_FILE", tmp_path / "token.json")
    monkeypatch.setattr(auth, "PENDING_FILE", tmp_path / "state")
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "id")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "secret")
    calls = []

    def token(data):
        calls.append(data)
        return {
            "access_token": f"tok{len(calls)}",
            "refresh_token": "r1",
            "expires_in": 3600,
        }

    monkeypatch.setattr(auth, "_token", token)
    return calls


def test_app_token_without_login(fake):
    assert auth.access_token() == "tok1"
    assert fake == [{"grant_type": "client_credentials"}]


def test_login_round_trip(fake):
    state = parse_qs(urlparse(auth.login_url()).query)["state"][0]
    auth.finish_login(f"http://127.0.0.1:8888/callback?code=abc&state={state}")

    assert fake[0]["code"] == "abc"
    assert auth.TOKEN_FILE.stat().st_mode & 0o777 == 0o600
    assert not auth.PENDING_FILE.exists()
    assert auth.access_token() == "tok1"  # saved token is still fresh


def test_login_rejects_stale_url(fake):
    auth.login_url()
    with pytest.raises(ValueError, match="latest login"):
        auth.finish_login("http://127.0.0.1:8888/callback?code=abc&state=old")


def test_expired_token_is_refreshed(fake):
    auth.TOKEN_FILE.write_text(
        json.dumps(
            {"access_token": "old", "refresh_token": "r0", "expires_at": time.time()}
        )
    )
    assert auth.access_token() == "tok1"
    assert fake == [{"grant_type": "refresh_token", "refresh_token": "r0"}]
