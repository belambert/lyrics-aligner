"""Command-line interface."""

import subprocess
import time
import webbrowser
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from lyrics_aligner import alignments, dataset, lookup, lrc, songs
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


# align's options, named so its signature reads as a list of settings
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
def align(
    model: ModelOpt = Model["mms_fa"],
    audio_version: AudioVersionOpt = AudioVersion["htdemucs"],
    star: StarOpt = Star.none,
    star_cost: StarCostOpt = 1.0,
    limit: LimitOpt = None,
    save: SaveOpt = True,
    device: DeviceOpt = None,
    cache: CacheOpt = True,
) -> None:
    """Time every track's lyric lines, then save and score them."""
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


FolderArg = Annotated[
    Path,
    typer.Argument(help="Folder of audio files.", exists=True, file_okay=False),
]
RepoOpt = Annotated[
    Path, typer.Option(help="Checkout of the lrc-lyrics repo to add the lyrics to.")
]
OverwriteOpt = Annotated[
    bool, typer.Option(help="Replace lyrics the repo already has.")
]
CommitOpt = Annotated[bool, typer.Option(help="Commit the new lyrics to the repo.")]


@app.command()
def add(
    folder: FolderArg,
    repo: RepoOpt,
    model: ModelOpt = Model["sylla"],
    star: StarOpt = Star.words,
    star_cost: StarCostOpt = 1.0,
    device: DeviceOpt = None,
    overwrite: OverwriteOpt = False,
    commit: CommitOpt = True,
) -> None:
    """Time a folder of songs' lyrics from LRCLIB and add them to lrc-lyrics.

    Songs need title and artist tags, and a Spotify track id: from a tag holding
    a Spotify link, or else from a Spotify search when `SPOTIFY_CLIENT_ID` and
    `SPOTIFY_CLIENT_SECRET` are set. Songs LRCLIB already has timings for are
    skipped. New files are committed, not pushed.
    """
    out = repo / "lyrics"
    if not out.is_dir():
        raise typer.BadParameter(f"no lyrics/ folder in {repo}", param_hint="--repo")

    from lyrics_aligner.models import MODELS, pick_device

    config = AlignConfig(star, star_cost)
    ctc = MODELS[model.value](device or pick_device(), config)
    by = f"lyrics-aligner ({'-'.join(p for p in (ctc.name, config.name) if p)})"

    added = []
    for path in songs.find(folder):
        found = prepare(path, out, overwrite)
        if isinstance(found, str):
            typer.echo(f"Skipped {path.name}: {found}")
            continue

        song, id, lines = found
        spans = ctc.align(ctc.cached_emissions(path.read_bytes(), None), lines)
        dest = out / f"{id}.lrc"
        with atomic_write(dest) as tmp:
            tmp.write_text(lrc.lrc(song, id, lines, spans, by))
        added.append(dest)
        typer.echo(f"Added {dest.name}: {song.artist} - {song.title}")

    if commit and added:
        plural = "s" if len(added) > 1 else ""
        message = f"feat: add timed lyrics for {len(added)} song{plural}"
        git(repo, "add", *map(str, added))
        git(repo, "commit", "-m", message)
        typer.echo(f"Committed {len(added)} file{plural} to {repo}; push to publish")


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


def prepare(
    path: Path, out: Path, overwrite: bool
) -> tuple[songs.Song, str, list[str]] | str:
    """Return a song, its Spotify id and lyric lines, or why it's skipped."""
    song = songs.read(path)
    if not (song.title and song.artist):
        return "no title or artist tag"

    id = song.spotify_id or lookup.spotify_id(song)
    if not id:
        return "no Spotify id (tag one, or set Spotify credentials to search)"
    if (out / f"{id}.lrc").exists() and not overwrite:
        return f"already in the repo as {id}.lrc"

    found = lookup.lyrics(song)
    if found is None:
        return "not on LRCLIB"
    if found.synced:
        return "LRCLIB already has timings"
    if found.instrumental or not found.plain.strip():
        return "no lyrics on LRCLIB"
    return song, id, found.plain.splitlines()


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True)
