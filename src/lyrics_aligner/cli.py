"""Command-line interface."""

import webbrowser
from typing import Annotated

import typer

from lyrics_aligner.dataset import Dataset
from lyrics_aligner.player import make_server

app = typer.Typer(no_args_is_help=True)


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
