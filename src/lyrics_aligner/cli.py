"""Command-line interface."""

import time
import webbrowser
from enum import StrEnum
from typing import Annotated

import typer

from lyrics_aligner import alignments
from lyrics_aligner.dataset import SOURCES, Dataset
from lyrics_aligner.player import make_server

app = typer.Typer(no_args_is_help=True)
Source = StrEnum("Source", {s: s for s in SOURCES})  # type: ignore[misc]


@app.callback()
def main() -> None:
    """Experiment with lyrics forced alignment on LRC-Bench Audio."""


@app.command()
def play(
    port: Annotated[int, typer.Option(help="Port to serve on.")] = 8000,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open a browser.")
    ] = True,
) -> None:
    """Play tracks with their reference lyrics highlighted in time."""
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
def align(
    source: Annotated[Source, typer.Option(help="Audio to align against.")] = Source[
        "htdemucs"
    ],
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda.")] = None,
) -> None:
    """Time every track's lyric lines with MMS_FA, then save and score them."""
    # torch is slow to import, so only commands that need it load it
    from lyrics_aligner.align import MmsFa, pick_device

    ds = Dataset()
    aligner = MmsFa(device or pick_device())
    timings = {}
    t0 = time.monotonic()
    for i, (id, t) in enumerate(ds.tracks.items(), 1):
        path = ds.audio_path(id, source.value)
        timings[id] = aligner(path, [ln.text for ln in t.lines])
        elapsed = time.monotonic() - t0
        typer.echo(
            f"[{i}/{len(ds.tracks)}] {', '.join(t.artists)} - {t.title} ({elapsed:.0f}s)"
        )

    name = f"{aligner.name}-{source.value}"
    path = alignments.save(name, timings, aligner=aligner.name, source=source.value)
    typer.echo(f"Saved {path}")
    typer.echo(f"{name}: {alignments.score(ds.tracks, timings)}")
