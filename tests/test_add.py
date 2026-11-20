import subprocess
from pathlib import Path

import mutagen
import numpy as np
import pytest
import soundfile as sf
import torch
from typer.testing import CliRunner

from lyrics_aligner import cli, lrclib, models, songs
from lyrics_aligner.lrclib import Lyrics
from lyrics_aligner.models import Ctc

ID = "3uVXrgObuBcBMUOsvwQtob"


def flac(path: Path, **tags: str) -> Path:
    """Write a second of silence, tagged."""
    sf.write(path, np.zeros(16_000, dtype="float32"), 16_000, format="FLAC")
    f = mutagen.File(path)
    f.update(tags)
    f.save()
    return path


def test_read(tmp_path: Path) -> None:
    path = flac(tmp_path / f"{ID}.flac", title="Chat noir", artist="Louis Chedid")
    song = songs.read(path)
    assert (song.title, song.artist, song.album, song.spotify_id) == (
        "Chat noir",
        "Louis Chedid",
        "",
        ID,
    )
    assert song.duration == pytest.approx(1.0)
    assert songs.read(flac(tmp_path / "Chat noir.flac")).spotify_id is None


class Fake(Ctc):
    """Hears each line's single letter one frame after the last."""

    name = "fake"
    labels = {"-": 0, "a": 1}

    def emissions(self, wav: torch.Tensor) -> torch.Tensor:
        e = torch.full((50, 2), -10.0)
        e[:, 0] = 0.0
        e[[10, 20], 1], e[[10, 20], 0] = 0.0, -10.0
        return e.log_softmax(-1)

    def words(self, line: str) -> list[list[int]]:
        return [[1]] if line.strip() else []


def test_add(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    music, repo = tmp_path / "music", tmp_path / "lrc-lyrics"
    music.mkdir()
    (repo / "lyrics").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for k, v in {"user.name": "T", "user.email": "t@example.com"}.items():
        subprocess.run(["git", "-C", str(repo), "config", k, v], check=True)

    synced = ID.replace("Q", "R")
    flac(music / f"{ID}.flac", title="A", artist="X")
    flac(music / "B.flac", title="B", artist="X")
    flac(music / f"{synced}.flac", title="C", artist="X")
    found = {"A": Lyrics("a\n\na\n", False, False), "C": Lyrics("", True, False)}
    monkeypatch.setattr(lrclib, "lyrics", lambda song: found.get(song.title))
    monkeypatch.setitem(models.MODELS, "sylla", Fake)

    monkeypatch.chdir(tmp_path)  # relative paths, as typed in a shell
    result = CliRunner().invoke(
        cli.app, ["add", "music", "--repo", "lrc-lyrics", "--device", "cpu"]
    )
    assert result.exit_code == 0, result.output
    assert "Skipped B.flac: its name isn't a Spotify track id" in result.output
    assert f"Skipped {synced}.flac: LRCLIB already has timings" in result.output

    lines = (repo / "lyrics" / f"{ID}.lrc").read_text().splitlines()
    assert lines[:3] == [f"[id:{ID}]", "[ti:A]", "[ar:X]"]
    assert lines[-4:] == ["[00:00.20] a", "[00:00.22]", "[00:00.40] a", "[00:00.42]"]
    log = subprocess.run(
        ["git", "-C", str(repo), "log", "--format=%s"], capture_output=True, text=True
    )
    assert log.stdout == "feat: add timed lyrics for 1 song\n"

    again = CliRunner().invoke(cli.app, ["add", str(music), "--repo", str(repo)])
    assert f"Skipped {ID}.flac: already in the repo as {ID}.lrc" in again.output
