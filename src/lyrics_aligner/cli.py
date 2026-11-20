"""Command-line interface."""

import time
import webbrowser
from dataclasses import asdict
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated

import typer

from lyrics_aligner import alignments, dataset
from lyrics_aligner.config import AlignConfig, Star
from lyrics_aligner.dataset import AUDIO_VERSIONS, Track
from lyrics_aligner.inspect import make_server

if TYPE_CHECKING:
    import torch

    from lyrics_aligner.models import Ctc

app = typer.Typer(no_args_is_help=True)
AudioVersion = StrEnum("AudioVersion", {a: a for a in AUDIO_VERSIONS})  # type: ignore[misc]
# keep in step with models.MODELS, which is slow to import
Model = StrEnum("Model", {m: m for m in ("mms_fa", "w2v_bert", "sylla")})  # type: ignore[misc]


@app.callback()
def main() -> None:
    """Experiment with lyrics forced alignment on LRC-Bench Audio."""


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
    tracks = list(dataset.tracks().values())[:limit]
    emissions = compute_emission_probs(ctc, tracks, audio_version.value, cache)
    timings = align_tracks(ctc, tracks, emissions)

    name = alignments.run_name(ctc.name, audio_version.value, config)
    if save:
        path = alignments.save(
            name, timings, model=ctc.name, audio=audio_version.value, **asdict(config)
        )
        typer.echo(f"Saved {path}")
    typer.echo(f"{name}: {alignments.score(dataset.tracks(), timings)}")


@app.command()
def inspect(
    port: Annotated[int, typer.Option(help="Port to serve on.")] = 8000,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open a browser.")
    ] = True,
) -> None:
    """Check timings by ear: play tracks with the reference or a run highlighted."""
    dataset.tracks()  # load now, so missing access fails before serving
    srv = make_server(port=port)
    url = f"http://127.0.0.1:{srv.server_port}/"
    typer.echo(f"Serving {url} (Ctrl-C to stop)")
    if open_browser:
        webbrowser.open(url)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def compute_emission_probs(
    model: "Ctc", tracks: list[Track], audio_version: str, cache: bool
) -> dict[str, "torch.Tensor"]:
    """Return each track's emissions for `audio_version`, printing progress.

    With `cache`, emissions are read from the cache, or computed and saved there.
    """
    emissions = {}
    start = time.monotonic()
    for i, track in enumerate(tracks, 1):
        path = dataset.audio_path(track.id, audio_version)
        saved = model.cache_path(audio_version, track.id) if cache else None
        emissions[track.id] = model.cached_emissions(path, saved)

        elapsed = time.monotonic() - start
        artists = ", ".join(track.artists)
        typer.echo(f"[{i}/{len(tracks)}] {artists} - {track.title} ({elapsed:.0f}s)")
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
