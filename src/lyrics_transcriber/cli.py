"""Command-line interface."""

from pathlib import Path
from typing import Annotated

import typer
from dotenv import find_dotenv, load_dotenv

from . import auth, lrc
from .audio import NoMatchError
from .lrclib import LRCLib
from .pipeline import process
from .spotify import Spotify
from .sync import Syncer

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main():
    """Create time-synced lyrics for Spotify tracks and publish them to LRCLIB."""
    # credentials can live in a .env file; variables already set take precedence
    load_dotenv(find_dotenv(usecwd=True))


@app.command("process")
def process_cmd(
    refs: Annotated[
        list[str],
        typer.Argument(help="Spotify track, album or playlist URLs, URIs or IDs."),
    ],
    out: Annotated[Path, typer.Option(help="Directory for the LRC files.")] = Path(
        "lyrics"
    ),
    cache: Annotated[Path, typer.Option(help="Directory for downloaded audio.")] = Path(
        ".cache/audio"
    ),
    force: Annotated[
        bool, typer.Option(help="Redo tracks that already have lyrics.")
    ] = False,
    videos: Annotated[
        bool,
        typer.Option(
            help="Try regular YouTube videos when YouTube Music has no match. "
            "Finds more songs, but check the results: some are live or cover versions."
        ),
    ] = False,
):
    """Create synced lyrics for every track that LRCLIB doesn't have them for."""
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    spotify, lrclib, syncer = Spotify(), LRCLib(), Syncer()

    tracks = [t for ref in refs for t in spotify.tracks(ref)]
    for i, track in enumerate(tracks, 1):
        typer.echo(f"[{i}/{len(tracks)}] {track.name}")
        try:
            typer.echo(f"  {process(track, syncer, lrclib, out, cache, force, videos)}")
        except NoMatchError as e:
            # one unmatched track shouldn't stop an album or playlist
            typer.echo(f"  skipped: {e}")


@app.command()
def publish(
    files: Annotated[list[Path], typer.Argument(help="Reviewed LRC files to upload.")],
):
    """Upload LRC files to LRCLIB, skipping tracks that have gained synced lyrics since."""
    lrclib = LRCLib()
    for path in files:
        track, plain, synced = lrc.read(path)
        record = lrclib.get(track)
        if record and record["syncedLyrics"]:
            typer.echo(f"{path}: skipped, LRCLIB already has synced lyrics")
            continue
        lrclib.publish(track, plain, synced)
        typer.echo(f"{path}: published")


@app.command()
def login(
    url: Annotated[
        str | None,
        typer.Argument(help="The address the browser landed on after approving."),
    ] = None,
):
    """Log in to Spotify as a user, which Spotify requires for reading playlists.

    Run once to get a link to approve, then again with the address the browser
    ends up on (the page itself will fail to load; that's expected).
    """
    if url is None:
        typer.echo(f"Open this link and approve access:\n\n  {auth.login_url()}\n")
        typer.echo("Then run:  lyrics-transcriber login '<address you landed on>'")
        return
    auth.finish_login(url)
    typer.echo(f"Logged in as {Spotify().me()['display_name']}")


@app.command()
def logout():
    """Forget the saved Spotify login."""
    typer.echo("Logged out" if auth.logout() else "Not logged in")
