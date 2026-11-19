"""Command-line interface."""

import time
import webbrowser
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from lyrics_aligner import alignments
from lyrics_aligner.dataset import SOURCES, Dataset
from lyrics_aligner.player import make_server

app = typer.Typer(no_args_is_help=True)
Source = StrEnum("Source", {s: s for s in SOURCES})  # type: ignore[misc]
# keep in step with align.ALIGNERS, which is slow to import
Aligner = StrEnum("Aligner", {a: a for a in ("mms_fa", "w2v_bert", "sylla")})  # type: ignore[misc]


@app.callback()
def main() -> None:
    """Experiment with lyrics forced alignment on LRC-Bench Audio."""


@app.command()
def inspect(
    port: Annotated[int, typer.Option(help="Port to serve on.")] = 8000,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open a browser.")
    ] = True,
) -> None:
    """Check timings by ear: play tracks with the reference or a run highlighted."""
    srv = make_server(Dataset(), port=port)
    url = f"http://127.0.0.1:{srv.server_port}/"
    typer.echo(f"Serving {url} (Ctrl-C to stop)")
    if open_browser:
        webbrowser.open(url)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


@app.command()
def score(
    dir: Annotated[
        Path, typer.Option(help="Folder of saved runs to score.")
    ] = alignments.DIR,
) -> None:
    """Score every saved run and print the README's Markdown results table."""
    runs = alignments.load_all(dir)
    if not runs:
        typer.echo(f"No runs in {dir}/", err=True)
        raise typer.Exit(1)
    ds = Dataset()  # reference lines only; no audio is extracted
    scores = {name: alignments.score(ds.tracks, t) for name, t in runs.items()}
    typer.echo(alignments.table(scores))


@app.command()
def align(
    aligner: Annotated[Aligner, typer.Option(help="Model to align with.")] = Aligner[
        "mms_fa"
    ],
    source: Annotated[Source, typer.Option(help="Audio to align against.")] = Source[
        "htdemucs"
    ],
    star: Annotated[
        float | None,
        typer.Option(
            help="Add a garbage token between lines with this cost per frame."
        ),
    ] = None,
    star_words: Annotated[
        bool, typer.Option(help="Put the garbage token between words instead.")
    ] = False,
    limit: Annotated[
        int | None, typer.Option(help="Only align this many tracks, without saving.")
    ] = None,
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda.")] = None,
    cache: Annotated[
        bool, typer.Option(help="Reuse the model's per-frame probabilities.")
    ] = True,
) -> None:
    """Time every track's lyric lines, then save and score them."""
    # torch is slow to import, so only commands that need it load it
    from lyrics_aligner.align import ALIGNERS, pick_device

    ds = Dataset()
    model = ALIGNERS[aligner.value](device or pick_device(), star, star_words)
    tracks = dict(list(ds.tracks.items())[:limit])
    timings = {}
    t0 = time.monotonic()
    for i, (id, t) in enumerate(tracks.items(), 1):
        path = ds.audio_path(id, source.value)
        emis = ds.cache / "emissions" / model.name / source.value / f"{id}.pt"
        timings[id] = model(path, [ln.text for ln in t.lines], emis if cache else None)
        elapsed = time.monotonic() - t0
        typer.echo(
            f"[{i}/{len(tracks)}] {', '.join(t.artists)} - {t.title} ({elapsed:.0f}s)"
        )

    name = "-".join(
        [
            model.name,
            *([f"star{star:g}"] if star is not None else []),
            *(["words"] if star is not None and star_words else []),
            source.value,
        ]
    )
    if limit is None:
        path = alignments.save(
            name,
            timings,
            aligner=model.name,
            source=source.value,
            star=star,
            star_words=star_words,
        )
        typer.echo(f"Saved {path}")
    typer.echo(f"{name}: {alignments.score(ds.tracks, timings)}")
