"""Command-line interface."""

import time
import webbrowser
from enum import StrEnum
from typing import Annotated

import typer

from lyrics_aligner.dataset import Dataset
from lyrics_aligner.player import make_server
from lyrics_aligner.separate import METHODS, pick_device, separate

app = typer.Typer(no_args_is_help=True)
Method = StrEnum("Method", {m: m for m in METHODS})  # type: ignore[misc]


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


@app.command("separate")
def separate_cmd(
    method: Annotated[Method, typer.Argument(help="Separation method.")],
    tracks: Annotated[
        list[str] | None, typer.Argument(help="Track IDs; all tracks by default.")
    ] = None,
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda.")] = None,
    force: Annotated[bool, typer.Option(help="Redo tracks already separated.")] = False,
) -> None:
    """Isolate the vocals of each track, for playing and aligning."""
    ds = Dataset()
    ids = tracks or list(ds.tracks)
    if unknown := set(ids) - set(ds.tracks):
        raise typer.BadParameter(f"unknown tracks: {', '.join(sorted(unknown))}")

    t0 = time.monotonic()
    done = separate(ds, method.value, ids, device or pick_device(), force)
    for i, (id, path) in enumerate(done, 1):
        t = ds.tracks[id]
        status = (
            "skipped, already done" if path is None else f"{time.monotonic() - t0:.0f}s"
        )
        typer.echo(f"[{i}/{len(ids)}] {', '.join(t.artists)} - {t.title} ({status})")
    typer.echo(f"Vocals are in {ds.cache / method.value}/")
