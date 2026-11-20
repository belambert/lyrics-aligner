"""Read the songs in a folder of audio files, each named by its Spotify track id."""

import re
from dataclasses import dataclass
from pathlib import Path

import mutagen

# formats both mutagen and soundfile read
EXTENSIONS = {".flac", ".mp3", ".ogg", ".opus", ".wav"}
SPOTIFY_ID = re.compile(r"[0-9A-Za-z]{22}")


@dataclass(frozen=True)
class Song:
    path: Path
    title: str
    artist: str
    album: str
    duration: float
    spotify_id: str | None


def find(folder: Path) -> list[Path]:
    """Return the audio files in `folder` and its subfolders."""
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)


def read(path: Path) -> Song:
    """Read a song's tags and length; its Spotify id is None unless its name is one."""
    easy = mutagen.File(path, easy=True)
    tags = dict(easy.tags or {}) if easy else {}

    def tag(key: str) -> str:
        return str(tags.get(key, [""])[0]).strip()

    return Song(
        path,
        tag("title"),
        tag("artist"),
        tag("album"),
        easy.info.length if easy else 0.0,
        path.stem if SPOTIFY_ID.fullmatch(path.stem) else None,
    )
