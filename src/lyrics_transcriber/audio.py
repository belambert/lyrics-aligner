"""Download and decode track audio from Spotify."""

import subprocess
from pathlib import Path

import numpy as np
from librespot.audio.decoders import AudioQuality, VorbisOnlyAudioQuality
from librespot.core import Session
from librespot.metadata import TrackId
from librespot.structure import FeederException

from . import auth
from .spotify import Track

CREDENTIALS = auth.STATE_DIR / "spotify-credentials.json"

_session: Session | None = None


class UnavailableError(Exception):
    """The track has no audio this account can play."""


def download(track: Track, dir: Path) -> Path:
    """Download the track's audio from Spotify as an Ogg Vorbis file.

    This is the exact audio Spotify plays, so there's no length check: any
    other edit of the song could shift every timestamp, and this can't be one.
    """
    out = dir / f"{track.id}.ogg"
    if out.exists():
        return out

    # log in outside the try: a missing password is a config error, not an
    # unplayable track, and must not become UnavailableError below
    session = _login()
    try:
        # low quality: the AP issues keys for it on any account, and timing
        # only needs the vocals, which end up 16kHz mono anyway
        stream = session.content_feeder().load(
            TrackId.from_base62(track.id),
            VorbisOnlyAudioQuality(AudioQuality.NORMAL),
            False,
            None,
        )
    except (FeederException, RuntimeError) as e:
        # load() raises these only for availability problems: a track with no
        # files for this account (unavailable, region-restricted) or a
        # restricted file; anything else is a real error and propagates
        raise UnavailableError(f"no Spotify audio for this account: {e}") from e

    # read() with no size drains the stream; the 0xa7-byte Spotify file
    # header it starts after is already skipped by load()
    out.write_bytes(stream.input_stream.stream().read())
    return out


def load(path: Path, sr: int, channels: int = 1) -> np.ndarray:
    """Decode audio with ffmpeg into a float32 array of shape (channels, samples)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le"]
    cmd += ["-ac", str(channels), "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels).T.copy()


def _login() -> Session:
    """Log into Spotify once per run, preferring the saved login."""
    global _session
    if _session is not None:
        return _session

    conf = (
        Session.Configuration.Builder()
        .set_cache_enabled(False)  # else chunks would cache under the working dir
        .set_stored_credential_file(str(CREDENTIALS))
        .build()
    )

    saved = Session.Builder(conf).stored_file()
    if saved.login_credentials is None:
        # missing or unreadable; do a fresh login below
        CREDENTIALS.unlink(missing_ok=True)
    else:
        try:
            _session = saved.create()
            return _session
        except Session.SpotifyAuthenticationException:
            # Spotify invalidated the saved login; a fresh login below replaces it
            CREDENTIALS.unlink()

    CREDENTIALS.parent.mkdir(parents=True, exist_ok=True)
    # Spotify blocks password logins from unofficial clients, so the first
    # login is a browser approval: this prints a link, the approval lands on
    # a local callback server, and the reusable login it yields is saved
    print("Audio downloads need a one-time Spotify login.")
    _session = (
        Session.Builder(conf)
        .oauth(lambda url: print(f"Open this link and approve access:\n\n  {url}\n"))
        .create()
    )
    # the saved login grants ongoing access to the account, so keep it private
    CREDENTIALS.chmod(0o600)
    print(f"Logged in as {_session.username()}; the login is saved for next time.")
    return _session
