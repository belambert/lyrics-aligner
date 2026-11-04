"""Spotify authentication: app-only tokens, or a saved user login for playlists."""

import json
import os
import secrets
import time
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

ACCOUNTS = "https://accounts.spotify.com"
SCOPES = "playlist-read-private playlist-read-collaborative"
DEFAULT_REDIRECT = "http://127.0.0.1:8888/callback"
STATE_DIR = Path.home() / ".cache" / "lyrics-transcriber"
TOKEN_FILE = STATE_DIR / "spotify-token.json"
PENDING_FILE = STATE_DIR / "spotify-login-state"


def credentials() -> tuple[str, str]:
    return os.environ["SPOTIFY_CLIENT_ID"], os.environ["SPOTIFY_CLIENT_SECRET"]


def redirect_uri() -> str:
    return os.environ.get("SPOTIFY_REDIRECT_URI", DEFAULT_REDIRECT)


def access_token() -> str:
    """Return a user token if logged in (refreshing it if needed), else an app token."""
    if not TOKEN_FILE.exists():
        return _token({"grant_type": "client_credentials"})["access_token"]

    saved = json.loads(TOKEN_FILE.read_text())
    if saved["expires_at"] < time.time() + 60:
        fresh = _token(
            {"grant_type": "refresh_token", "refresh_token": saved["refresh_token"]}
        )
        # Spotify only sometimes rotates the refresh token
        saved = _save(
            fresh
            | {"refresh_token": fresh.get("refresh_token") or saved["refresh_token"]}
        )
    return saved["access_token"]


def login_url() -> str:
    """Start a login, returning the URL to approve in a browser."""
    # login finishes in a second command, so remember which attempt this is
    state = secrets.token_urlsafe(16)
    PENDING_FILE.parent.mkdir(parents=True, exist_ok=True)
    PENDING_FILE.write_text(state)
    params = {
        "client_id": credentials()[0],
        "response_type": "code",
        "redirect_uri": redirect_uri(),
        "scope": SCOPES,
        "state": state,
    }
    return f"{ACCOUNTS}/authorize?{urlencode(params)}"


def finish_login(redirected: str) -> None:
    """Exchange the code in the URL the browser landed on for a saved user token."""
    query = parse_qs(urlparse(redirected.strip()).query)
    if "error" in query:
        raise ValueError(f"Spotify login failed: {query['error'][0]}")
    pending = PENDING_FILE.read_text() if PENDING_FILE.exists() else None
    if query.get("state") != [pending]:
        raise ValueError("that URL isn't from the latest login attempt; start again")

    data = {"grant_type": "authorization_code", "redirect_uri": redirect_uri()}
    _save(_token(data | {"code": query["code"][0]}))
    PENDING_FILE.unlink()


def logout() -> bool:
    if not TOKEN_FILE.exists():
        return False
    TOKEN_FILE.unlink()
    return True


def _token(data: dict) -> dict:
    r = httpx.post(f"{ACCOUNTS}/api/token", data=data, auth=credentials())
    r.raise_for_status()
    return r.json()


def _save(token: dict) -> dict:
    saved = {
        "access_token": token["access_token"],
        "refresh_token": token["refresh_token"],
        "expires_at": time.time() + token["expires_in"],
    }
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    # the refresh token grants ongoing access to the account, so keep it private
    TOKEN_FILE.touch(mode=0o600)
    TOKEN_FILE.write_text(json.dumps(saved))
    return saved
