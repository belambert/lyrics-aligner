"""Write timed lyrics as LRC, in the layout of the lrc-lyrics repo."""

from lyrics_aligner.alignments import Span
from lyrics_aligner.songs import Song


def lrc(
    song: Song, id: str, lines: list[str], spans: list[Span | None], by: str
) -> str:
    """Return a song's lyrics as LRC, tagged with its Spotify `id` and who timed it.

    Each timed line gets its start. A blank line, between stanzas, gets the end of
    the line before it, and so does the end of the last line. Lines that couldn't
    be timed, like `...`, are left out.
    """
    tags = {
        "id": id,
        "ti": song.title,
        "ar": song.artist,
        "al": song.album,
        "length": f"{song.duration:.2f}",
        "re": by,
    }
    out = [f"[{k}:{v}]" for k, v in tags.items() if v]

    end, gap = None, False  # gap: the last line written is a bare end time
    for line, span in zip(lines, spans, strict=True):
        if span is not None:
            out.append(f"[{stamp(span[0])}] {line.strip()}")
            end, gap = span[1], False
        elif not line.strip() and end is not None and not gap:
            out.append(f"[{stamp(end)}]")
            gap = True
    if end is not None and not gap:
        out.append(f"[{stamp(end)}]")
    return "\n".join(out) + "\n"


def stamp(t: float) -> str:
    """Format seconds as LRC's `mm:ss.xx`."""
    m, cs = divmod(round(t * 100), 6000)
    return f"{m:02d}:{cs / 100:05.2f}"
