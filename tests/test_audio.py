from types import SimpleNamespace

import pytest
from librespot.metadata import TrackId
from librespot.structure import FeederException

from lyrics_transcriber import audio
from lyrics_transcriber.spotify import Track

TRACK = Track("4uLU6hMCjMI75M1A2tKUQC", "Song", "Artist", "Album", 201.5)


def fake_session(data: bytes, seen: list | None = None) -> object:
    def load(playable_id, *_):
        if seen is not None:
            seen.append(playable_id.hex_id())
        stream = SimpleNamespace(read=lambda: data)
        return SimpleNamespace(input_stream=SimpleNamespace(stream=lambda: stream))

    return SimpleNamespace(content_feeder=lambda: SimpleNamespace(load=load))


def test_download_writes_ogg(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(audio, "_session", fake_session(b"vorbis bytes", seen))

    path = audio.download(TRACK, tmp_path)

    assert path == tmp_path / f"{TRACK.id}.ogg"
    assert path.read_bytes() == b"vorbis bytes"
    assert seen == [TrackId.from_base62(TRACK.id).hex_id()]


def test_download_reuses_cached_file(tmp_path, monkeypatch):
    (tmp_path / f"{TRACK.id}.ogg").write_bytes(b"old")
    monkeypatch.setattr(audio, "_session", None)  # must not log in

    assert audio.download(TRACK, tmp_path).read_bytes() == b"old"


@pytest.mark.parametrize(
    "error",
    [FeederException("Cannot find suitable audio file"), RuntimeError("restricted")],
)
def test_download_wraps_unavailable(tmp_path, monkeypatch, error):
    def load(*_):
        raise error

    session = SimpleNamespace(content_feeder=lambda: SimpleNamespace(load=load))
    monkeypatch.setattr(audio, "_session", session)

    with pytest.raises(audio.UnavailableError):
        audio.download(TRACK, tmp_path)


def test_download_leaves_real_errors_alone(tmp_path, monkeypatch):
    def load(*_):
        raise OSError("cdn unreachable")

    session = SimpleNamespace(content_feeder=lambda: SimpleNamespace(load=load))
    monkeypatch.setattr(audio, "_session", session)

    with pytest.raises(OSError):
        audio.download(TRACK, tmp_path)


def test_download_leaves_login_errors_alone(tmp_path, monkeypatch):
    # a config error like missing credentials must surface as itself, not
    # become UnavailableError and get skipped as an unplayable track
    def login():
        raise RuntimeError("no credentials")

    monkeypatch.setattr(audio, "_login", login)

    with pytest.raises(RuntimeError):
        audio.download(TRACK, tmp_path)
