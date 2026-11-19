"""Command-line interface."""

import time
import webbrowser
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated

import typer

from lyrics_aligner import alignments
from lyrics_aligner.dataset import SOURCES, Dataset, Track
from lyrics_aligner.inspect import make_server

if TYPE_CHECKING:
    from lyrics_aligner.models import Ctc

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


# align's options, named so its signature reads as a list of settings
AlignerOpt = Annotated[Aligner, typer.Option(help="Model to align with.")]
SourceOpt = Annotated[Source, typer.Option(help="Audio to align against.")]
StarOpt = Annotated[
    float | None,
    typer.Option(help="Add a garbage token between lines with this cost per frame."),
]
StarWordsOpt = Annotated[
    bool, typer.Option(help="Put the garbage token between words instead.")
]
LimitOpt = Annotated[int | None, typer.Option(help="Only align this many tracks.")]
SaveOpt = Annotated[
    bool, typer.Option(help="Save the timings to alignments/<run>.json.")
]
DeviceOpt = Annotated[str | None, typer.Option(help="cpu, mps or cuda.")]
CacheOpt = Annotated[
    bool, typer.Option(help="Reuse the model's per-frame probabilities.")
]
WorstOpt = Annotated[
    int, typer.Option(help="List this many tracks with the largest start errors.")
]


@app.command()
def align(
    aligner: AlignerOpt = Aligner["mms_fa"],
    source: SourceOpt = Source["htdemucs"],
    star: StarOpt = None,
    star_words: StarWordsOpt = False,
    limit: LimitOpt = None,
    save: SaveOpt = True,
    device: DeviceOpt = None,
    cache: CacheOpt = True,
    worst: WorstOpt = 5,
) -> None:
    """Time every track's lyric lines, then save and score them."""
    if star_words and star is None:
        raise typer.BadParameter("needs --star", param_hint="--star-words")
    if limit is not None and save:
        # the partial run would replace the full one saved under the same name
        raise typer.BadParameter("needs --no-save", param_hint="--limit")

    # torch is slow to import, so only commands that need it load it
    from lyrics_aligner.models import ALIGNERS, pick_device

    ds = Dataset()
    model = ALIGNERS[aligner.value](device or pick_device(), star, star_words)
    tracks = list(ds.tracks.values())[:limit]
    timings = align_tracks(ds, model, tracks, source.value, cache)

    name = alignments.run_name(model.name, source.value, star, star_words)
    if save:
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
    echo_worst(ds.tracks, timings, worst)


def echo_worst(tracks: dict[str, Track], timings: alignments.Timings, n: int) -> None:
    """Print the `n` tracks with the largest start errors, worst first."""
    if n <= 0:
        return
    typer.echo("Worst tracks, by start |d|:")
    typer.echo("     max  median    mean  end median  track")
    for id, s in alignments.by_track(tracks, timings)[:n]:
        t = tracks[id]
        typer.echo(
            f"  {s.worst:5.2f}s  {s.median:5.2f}s  {s.mean:5.2f}s  {s.end_median:9.2f}s"
            f"  {', '.join(t.artists)} - {t.title}"
        )


def align_tracks(
    ds: Dataset, model: "Ctc", tracks: list[Track], source: str, cache: bool
) -> dict[str, list[alignments.Span | None]]:
    """Time each track's lines against its audio from `source`, printing progress."""
    timings = {}
    start = time.monotonic()
    for i, track in enumerate(tracks, 1):
        audio = ds.audio_path(track.id, source)
        emissions = ds.cache / "emissions" / model.name / source / f"{track.id}.pt"
        lines = [line.text for line in track.lines]
        timings[track.id] = model(audio, lines, emissions if cache else None)

        elapsed = time.monotonic() - start
        artists = ", ".join(track.artists)
        typer.echo(f"[{i}/{len(tracks)}] {artists} - {track.title} ({elapsed:.0f}s)")
    return timings
