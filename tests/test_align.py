from pathlib import Path

import mutagen
import numpy as np
import pytest
import soundfile as sf
import torch
from typer.testing import CliRunner, Result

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

    untagged = songs.read(flac(tmp_path / "Chat noir.flac"))
    assert untagged.spotify_id is None
    assert untagged.duration == pytest.approx(1.0)


@pytest.mark.parametrize(
    "tag, isrc",
    [
        ("FR9W12242378", "FR9W12242378"),
        ("fr-9w1-22-42378", "FR9W12242378"),
        ("?", None),
    ],
)
def test_read_isrc(tmp_path: Path, tag: str, isrc: str | None) -> None:
    assert songs.read(flac(tmp_path / "a.flac", isrc=tag)).isrc == isrc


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


@pytest.fixture(autouse=True)
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(models.MODELS, "sylla", Fake)


def align(*args: str | Path) -> Result:
    return CliRunner().invoke(cli.app, ["align", *map(str, args), "--device", "cpu"])


TIMED = ["[00:00.20] a", "[00:00.22]", "[00:00.40] a", "[00:00.42]"]


def test_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("A", "B", "C"):
        flac(tmp_path / f"{name}.flac", title=name, artist="X")
    flac(tmp_path / "untagged.flac")
    found = {"A": Lyrics("a\n\na\n", False), "C": Lyrics("a", True)}
    monkeypatch.setattr(lrclib, "lyrics", lambda song: found.get(song.title))

    result = align(tmp_path)
    assert result.exit_code == 0, result.output
    assert "Skipped B.flac: not on LRCLIB" in result.output
    assert "Skipped C.flac: no lyrics" in result.output
    assert "Skipped untagged.flac: no title or artist tag" in result.output
    assert [p.name for p in tmp_path.glob("*.lrc")] == ["A.lrc"]

    lines = (tmp_path / "A.lrc").read_text().splitlines()
    assert lines[:2] == ["[ti:A]", "[ar:X]"]  # no id, since the name isn't one
    assert lines[-4:] == TIMED


def test_own_lyrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lrclib, "lyrics", lambda song: pytest.fail("looked up"))
    song, text = flac(tmp_path / "song.flac"), tmp_path / "song.txt"
    text.write_text("a\n\na\n")
    dest = tmp_path / "song.lrc"

    result = align(song, "--lyrics", text)
    assert result.exit_code == 0, result.output
    assert dest.read_text().splitlines()[-4:] == TIMED

    dest.write_text("by hand")
    assert "already exists" in align(song, "--lyrics", text).output
    assert dest.read_text() == "by hand"
    align(song, "--lyrics", text, "--overwrite")
    assert dest.read_text().splitlines()[-4:] == TIMED


def test_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    music, out = tmp_path / "music", tmp_path / "new" / "lrc"
    for disc in ("1", "2"):  # same name in two subfolders
        (music / disc).mkdir(parents=True)
        flac(music / disc / "01.flac", title=disc, artist="X")
    monkeypatch.setattr(lrclib, "lyrics", lambda song: Lyrics("a\n\na", False))

    result = align(music, "--out", out)
    assert result.exit_code == 0, result.output
    assert "[ti:1]" in (out / "1" / "01.lrc").read_text()
    assert "[ti:2]" in (out / "2" / "01.lrc").read_text()
    assert not list(music.rglob("*.lrc"))

    align(music / "1" / "01.flac", "--out", out)
    assert (out / "01.lrc").exists()


def test_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    music, repo = tmp_path / "music", tmp_path / "lrc-lyrics"
    music.mkdir()
    repo.mkdir()
    flac(music / f"{ID}.flac", title="A", artist="X", isrc="FR9W12242378")
    flac(music / f"{ID[::-1]}.flac", title="B", artist="X")
    flac(music / "c.flac", title="C", artist="X")
    monkeypatch.setattr(lrclib, "lyrics", lambda song: Lyrics("a\n\na", False))

    result = align(music, "--repo", repo)
    assert result.exit_code == 0, result.output
    assert "Skipped c.flac: no ISRC tag or Spotify id" in result.output
    lyrics = repo / "lyrics"
    assert sorted(repo.rglob("*.lrc")) == [
        lyrics / "isrc" / "FR9W12242378.lrc",
        lyrics / "spotify" / f"{ID[::-1]}.lrc",
    ]


def test_bad_args(tmp_path: Path) -> None:
    text = tmp_path / "song.txt"
    text.write_text("a")
    assert align(text).exit_code == 2  # not audio
    assert align(tmp_path, "--lyrics", text).exit_code == 2
    assert align(tmp_path, "--out", tmp_path, "--repo", tmp_path).exit_code == 2
