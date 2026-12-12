"""Find songs' audio files, and read their tags and Spotify track ids."""

import re
from dataclasses import dataclass
from pathlib import Path

import mutagen

# formats both mutagen and soundfile read
EXTENSIONS = {".flac", ".mp3", ".ogg", ".opus", ".wav"}
SPOTIFY_ID = re.compile(r"[0-9A-Za-z]{22}")
ISRC = re.compile(r"[A-Z]{2}[A-Z0-9]{3}[0-9]{7}")


@dataclass(frozen=True)
class Song:
    path: Path
    title: str
    artist: str
    album: str
    duration: float
    spotify_id: str | None
    isrc: str | None = None  # the same on every release, unlike the Spotify id


def find(folder: Path) -> list[Path]:
    """Return the audio files in `folder` and its subfolders."""
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)


def read(path: Path) -> Song:
    """Read a song's tags and length; its Spotify id is None unless its name is one."""
    easy = mutagen.File(path, easy=True)
    # compared to None, since a file without tags is falsy
    tags = dict(easy.tags or {}) if easy is not None else {}

    def tag(key: str) -> str:
        return str(tags.get(key, [""])[0]).strip()

    isrc = tag("isrc").upper().replace("-", "")
    return Song(
        path,
        tag("title"),
        tag("artist"),
        tag("album"),
        easy.info.length if easy is not None else 0.0,
        path.stem if SPOTIFY_ID.fullmatch(path.stem) else None,
        isrc if ISRC.fullmatch(isrc) else None,
    )
