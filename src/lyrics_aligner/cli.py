"""Command-line interface."""

import time
import webbrowser
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated

import typer

from lyrics_aligner import alignments
from lyrics_aligner.dataset import SOURCES, Dataset, Track
from lyrics_aligner.inspect import make_server

if TYPE_CHECKING:
    import torch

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
BatchOpt = Annotated[
    int,
    typer.Option(min=1, help="Run this many 30s windows through the model at once."),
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
    batch_size: BatchOpt = 4,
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
    model = ALIGNERS[aligner.value](
        device or pick_device(), star, star_words, batch_size=batch_size
    )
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


def align_tracks(
    ds: Dataset, model: "Ctc", tracks: list[Track], source: str, cache: bool
) -> dict[str, list[alignments.Span | None]]:
    """Time each track's lines against its audio from `source`, printing progress.

    The next track's emissions are computed while this one's are searched.
    """

    def emissions(track: Track) -> "torch.Tensor":
        audio = ds.audio_path(track.id, source)
        path = ds.cache / "emissions" / model.name / source / f"{track.id}.pt"
        return model.cached_emissions(audio, path if cache else None)

    timings = {}
    start = time.monotonic()
    for i, (track, emis) in enumerate(zip(tracks, ahead(emissions, tracks)), 1):
        timings[track.id] = model.spans(emis, [line.text for line in track.lines])

        elapsed = time.monotonic() - start
        artists = ", ".join(track.artists)
        typer.echo(f"[{i}/{len(tracks)}] {artists} - {track.title} ({elapsed:.0f}s)")
    return timings


def ahead[T, R](fn: Callable[[T], R], items: Sequence[T]) -> Iterator[R]:
    """Yield `fn` of each item in order, working out the next in a thread meanwhile.

    An error in `fn` is raised when its result is due, and stops the work.
    """
    if not items:
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, items[0])
        for item in items[1:]:
            result = future.result()  # before starting the next, so errors stop it
            future = pool.submit(fn, item)
            yield result
        yield future.result()
