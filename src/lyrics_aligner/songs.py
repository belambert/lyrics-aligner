"""Read the songs in a folder of audio files: their tags, length and Spotify track id."""

import re
from dataclasses import dataclass
from pathlib import Path

import mutagen

# formats both mutagen and soundfile read
EXTENSIONS = {".flac", ".mp3", ".ogg", ".opus", ".wav"}
SPOTIFY_ID = re.compile(
    r"(?:open\.spotify\.com/track/|spotify:track:)([0-9A-Za-z]{22})"
)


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
    """Read a song's tags and length.

    The Spotify id comes from any tag holding a Spotify track link or URI, as
    downloaders such as spotDL write.
    """
    raw = mutagen.File(path)
    easy = mutagen.File(path, easy=True)
    tags = dict(easy.tags or {}) if easy else {}

    def tag(key: str) -> str:
        return str(tags.get(key, [""])[0]).strip()

    text = " ".join(map(str, raw.tags.values())) if raw and raw.tags else ""
    m = SPOTIFY_ID.search(text)
    return Song(
        path,
        tag("title"),
        tag("artist"),
        tag("album"),
        raw.info.length if raw else 0.0,
        m[1] if m else None,
    )
