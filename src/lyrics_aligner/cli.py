"""Command-line interface."""

import time
import webbrowser
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from lyrics_aligner import alignments, dataset, lrc, lrclib, songs
from lyrics_aligner.config import AlignConfig, Star
from lyrics_aligner.dataset import AUDIO_VERSIONS, Track
from lyrics_aligner.files import atomic_write
from lyrics_aligner.inspect import make_server

if TYPE_CHECKING:
    import datasets
    import torch

    from lyrics_aligner.models import Ctc

app = typer.Typer(no_args_is_help=True)
AudioVersion = StrEnum("AudioVersion", {a: a for a in AUDIO_VERSIONS})  # type: ignore[misc]
# keep in step with models.MODELS, which is slow to import
Model = StrEnum("Model", {m: m for m in ("mms_fa", "w2v_bert", "sylla")})  # type: ignore[misc]


@app.callback()
def main() -> None:
    """Align lyrics to audio: experiments on LRC-Bench Audio, and your own songs."""


# command options, named so the signatures read as a list of settings
ModelOpt = Annotated[Model, typer.Option(help="Model to align with.")]
AudioVersionOpt = Annotated[
    AudioVersion, typer.Option(help="Version of the audio to align against.")
]
StarOpt = Annotated[
    Star, typer.Option(help="Add an optional garbage token between lines or words.")
]
StarCostOpt = Annotated[
    float, typer.Option(help="The garbage token's cost per frame.", min=0)
]
LimitOpt = Annotated[int | None, typer.Option(help="Only align this many tracks.")]
SaveOpt = Annotated[
    bool, typer.Option(help="Save the timings to alignments/<run>.json.")
]
DeviceOpt = Annotated[str | None, typer.Option(help="cpu, mps or cuda.")]
CacheOpt = Annotated[
    bool, typer.Option(help="Reuse the model's per-frame probabilities.")
]


@app.command()
def benchmark(
    model: ModelOpt = Model["mms_fa"],
    audio_version: AudioVersionOpt = AudioVersion["htdemucs"],
    star: StarOpt = Star.none,
    star_cost: StarCostOpt = 1.0,
    limit: LimitOpt = None,
    save: SaveOpt = True,
    device: DeviceOpt = None,
    cache: CacheOpt = True,
) -> None:
    """Time every benchmark track's lyric lines, then save and score them."""
    if limit is not None and save:
        # the partial run would replace the full one saved under the same name
        raise typer.BadParameter("needs --no-save", param_hint="--limit")

    # torch is slow to import, so only commands that need it load it
    from lyrics_aligner.models import MODELS, pick_device

    config = AlignConfig(star, star_cost)
    ctc = MODELS[model.value](device or pick_device(), config)
    ds = dataset.load(audio_version.value)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    tracks = [Track.from_dict(row) for row in ds.remove_columns("audio")]
    emissions = compute_emission_probs(ctc, ds, audio_version.value, cache)
    timings = align_tracks(ctc, tracks, emissions)

    name = alignments.run_name(ctc.name, audio_version.value, config)
    if save:
        path = alignments.save(
            name, timings, model=ctc.name, audio=audio_version.value, **asdict(config)
        )
        typer.echo(f"Saved {path}")
    typer.echo(f"{name}: {alignments.score({t.id: t for t in tracks}, timings)}")


@app.command()
def inspect(
    port: Annotated[int, typer.Option(help="Port to serve on.")] = 8000,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open a browser.")
    ] = True,
) -> None:
    """Check timings by ear: play tracks with the reference or a run highlighted."""
    srv = make_server({v: dataset.load(v) for v in dataset.AUDIO_VERSIONS}, port=port)
    url = f"http://127.0.0.1:{srv.server_port}/"
    typer.echo(f"Serving {url} (Ctrl-C to stop)")
    if open_browser:
        webbrowser.open(url)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


PathArg = Annotated[
    Path, typer.Argument(help="Audio file, or folder of them.", exists=True)
]
LyricsOpt = Annotated[
    Path | None,
    typer.Option(
        help="Text file of the lyrics, for a single audio file, instead of LRCLIB's.",
        exists=True,
        dir_okay=False,
    ),
]
OutOpt = Annotated[
    Path | None,
    typer.Option(help="Folder to write to, not next to the audio.", file_okay=False),
]
RepoOpt = Annotated[
    Path | None,
    typer.Option(
        help="Checkout of lrc-lyrics to write to, named by ISRC or Spotify id.",
        exists=True,
        file_okay=False,
    ),
]
OverwriteOpt = Annotated[bool, typer.Option(help="Replace existing .lrc files.")]


@app.command()
def align(
    path: PathArg,
    lyrics: LyricsOpt = None,
    out: OutOpt = None,
    repo: RepoOpt = None,
    model: ModelOpt = Model["sylla"],
    star: StarOpt = Star.words,
    star_cost: StarCostOpt = 1.0,
    device: DeviceOpt = None,
    overwrite: OverwriteOpt = False,
) -> None:
    """Time the lyrics of a song, or a folder of them, and write LRC files.

    Each .lrc goes next to its audio file, or under --out or --repo. Lyrics come
    from LRCLIB, found by the file's title and artist tags, unless given with --lyrics.
    """
    if path.is_file() and path.suffix.lower() not in songs.EXTENSIONS:
        known = ", ".join(sorted(songs.EXTENSIONS))
        raise typer.BadParameter(f"not one of {known}", param_hint="PATH")
    if lyrics and path.is_dir():
        raise typer.BadParameter("needs a single audio file", param_hint="--lyrics")
    if out and repo:
        raise typer.BadParameter("can't be used with --out", param_hint="--repo")

    from lyrics_aligner.models import MODELS, pick_device

    config = AlignConfig(star, star_cost)
    ctc = MODELS[model.value](device or pick_device(), config)
    by = f"lyrics-aligner ({'-'.join(p for p in (ctc.name, config.name) if p)})"
    text = lyrics.read_text(encoding="utf-8") if lyrics else None

    # subfolders are kept under `out`, since songs in two may share a name
    root = path.parent if path.is_file() else path
    for audio in [path] if path.is_file() else songs.find(path):
        song = songs.read(audio)
        if repo:
            if (dest := repo_path(repo, song)) is None:
                typer.echo(f"Skipped {audio.name}: no ISRC tag or Spotify id")
                continue
        else:
            dest = (out / audio.relative_to(root) if out else audio).with_suffix(".lrc")
        lines = prepare(song, dest, text, overwrite)
        if isinstance(lines, str):
            typer.echo(f"Skipped {audio.name}: {lines}")
            continue

        spans = ctc.align(ctc.cached_emissions(audio.read_bytes(), None), lines)
        with atomic_write(dest) as tmp:
            tmp.write_text(lrc.lrc(song, lines, spans, by), encoding="utf-8")
        typer.echo(f"Wrote {dest}")


def compute_emission_probs(
    model: "Ctc", ds: "datasets.Dataset", audio_version: str, cache: bool
) -> dict[str, "torch.Tensor"]:
    """Return the emissions of each track in `ds`, printing progress.

    With `cache`, emissions are read from the cache, or computed and saved there.
    """
    emissions = {}
    start = time.monotonic()
    for i, row in enumerate(ds, 1):
        track = Track.from_dict(row)
        saved = model.cache_path(audio_version, track.id) if cache else None
        emissions[track.id] = model.cached_emissions(row["audio"]["bytes"], saved)

        elapsed = time.monotonic() - start
        artists = ", ".join(track.artists)
        typer.echo(f"[{i}/{len(ds)}] {artists} - {track.title} ({elapsed:.0f}s)")
    return emissions


def align_tracks(
    model: "Ctc", tracks: list[Track], emissions: dict[str, "torch.Tensor"]
) -> dict[str, list[alignments.Span | None]]:
    """Time each track's lines in its emissions."""
    start = time.monotonic()
    timings = {
        t.id: model.align(emissions[t.id], [line.text for line in t.lines])
        for t in tracks
    }
    typer.echo(f"Aligned {len(tracks)} tracks ({time.monotonic() - start:.0f}s)")
    return timings


def repo_path(repo: Path, song: songs.Song) -> Path | None:
    """Return where lrc-lyrics keeps a song's file, or None if it has no id to name it by."""
    # Spotify can report different track ids for one recording, so ISRC comes first
    if song.isrc:
        return repo / "lyrics" / "isrc" / f"{song.isrc}.lrc"
    if song.spotify_id:
        return repo / "lyrics" / "spotify" / f"{song.spotify_id}.lrc"
    return None


def prepare(
    song: songs.Song, dest: Path, text: str | None, overwrite: bool
) -> list[str] | str:
    """Return a song's lyric lines, or why it's skipped.

    The lyrics are `text`, or LRCLIB's if it's None.
    """
    if text is None and not (song.title and song.artist):
        return "no title or artist tag"
    if dest.exists() and not overwrite:
        return f"{dest} already exists"

    if text is None:
        found = lrclib.lyrics(song)
        if found is None:
            return "not on LRCLIB"
        text = "" if found.instrumental else found.plain
    if not text.strip():
        return "no lyrics"
    return text.splitlines()
