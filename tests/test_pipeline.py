from pathlib import Path
from types import SimpleNamespace

import numpy as np
from spt_dl import Client, Unavailable
from typer.testing import CliRunner

from lyrics_aligner import cli, pipeline
from lyrics_aligner.spotify import Track
from lyrics_aligner.sync import Line

ID = "4uLU6hMCjMI75M1A2tKUQC"
TRACK = Track(ID, "Song", "Artist", "Album", 201.5)


class FakeSyncer:
    path: Path | None = None

    def vocals(self, path):
        self.path = path
        return np.zeros(1)

    def align(self, vocals, lines):
        self.lines = lines
        return [Line(1.0, 2.0, "hello")]


def test_process_uses_recording(tmp_path):
    # a cache hit never touches Spotify or audio devices, so this runs anywhere
    flac = tmp_path / f"{ID}.flac"
    flac.touch()
    record = {
        "syncedLyrics": None,
        "instrumental": False,
        "plainLyrics": "[Chorus]\nhello\n\nworld",
    }
    syncer, lrclib = FakeSyncer(), SimpleNamespace(get=lambda track: record)

    msg = pipeline.process(TRACK, syncer, lrclib, Client(), tmp_path, tmp_path)

    assert syncer.path == flac
    assert syncer.lines == ["hello", "world"]
    assert msg.startswith("aligned:")


def test_process_skips_without_plain_lyrics(tmp_path):
    syncer, lrclib = FakeSyncer(), SimpleNamespace(get=lambda track: None)

    msg = pipeline.process(TRACK, syncer, lrclib, Client(), tmp_path, tmp_path)

    assert syncer.path is None  # nothing was recorded
    assert msg == "skipped: LRCLIB has no plain lyrics to align"


def test_process_cmd_skips_unavailable(tmp_path, monkeypatch):
    def fail(*args):
        raise Unavailable("gone")

    fake = SimpleNamespace(tracks=lambda ref: [TRACK])
    monkeypatch.setattr(cli, "Spotify", lambda: fake)
    monkeypatch.setattr(cli, "LRCLib", lambda: None)
    monkeypatch.setattr(cli, "Syncer", lambda: None)
    monkeypatch.setattr(cli, "process", fail)

    args = ["process", ID, "--out", str(tmp_path), "--cache", str(tmp_path)]
    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 0
    assert "skipped: gone" in result.output
