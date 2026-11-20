import subprocess
from pathlib import Path

import mutagen
import numpy as np
import pytest
import soundfile as sf
import torch
from typer.testing import CliRunner

from lyrics_aligner import cli, lookup, models, songs
from lyrics_aligner.lookup import Lyrics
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
    path = flac(
        tmp_path / "a.flac",
        title="Chat noir",
        artist="Louis Chedid",
        comment=f"https://open.spotify.com/track/{ID}",
    )
    song = songs.read(path)
    assert (song.title, song.artist, song.album, song.spotify_id) == (
        "Chat noir",
        "Louis Chedid",
        "",
        ID,
    )
    assert song.duration == pytest.approx(1.0)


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

    spotify = f"spotify:track:{ID}"
    flac(music / "a.flac", title="A", artist="X", comment=spotify)
    flac(music / "b.flac", title="B", artist="X")  # no Spotify id
    flac(music / "c.flac", title="C", artist="X", comment=spotify.replace("Q", "R"))
    found = {"A": Lyrics("a\n\na\n", False, False), "C": Lyrics("", True, False)}
    monkeypatch.setattr(lookup, "lyrics", lambda song: found.get(song.title))
    monkeypatch.setattr(lookup, "spotify_id", lambda song: None)
    monkeypatch.setitem(models.MODELS, "sylla", Fake)

    result = CliRunner().invoke(
        cli.app, ["add", str(music), "--repo", str(repo), "--device", "cpu"]
    )
    assert result.exit_code == 0, result.output
    assert "Skipped b.flac: no Spotify id" in result.output
    assert "Skipped c.flac: LRCLIB already has timings" in result.output

    lines = (repo / "lyrics" / f"{ID}.lrc").read_text().splitlines()
    assert lines[:3] == [f"[id:{ID}]", "[ti:A]", "[ar:X]"]
    assert lines[-4:] == ["[00:00.20] a", "[00:00.22]", "[00:00.40] a", "[00:00.42]"]
    log = subprocess.run(
        ["git", "-C", str(repo), "log", "--format=%s"], capture_output=True, text=True
    )
    assert log.stdout == "feat: add timed lyrics for 1 song\n"

    again = CliRunner().invoke(cli.app, ["add", str(music), "--repo", str(repo)])
    assert f"Skipped a.flac: already in the repo as {ID}.lrc" in again.output
