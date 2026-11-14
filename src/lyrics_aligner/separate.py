"""Isolate the vocals in the benchmark recordings."""

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import soundfile as sf
import torch
from demucs.apply import BagOfModels, Model, apply_model
from demucs.audio import convert_audio
from demucs.pretrained import get_model

from lyrics_aligner.dataset import ORIGINAL, Dataset, write_atomic


class Separator(Protocol):
    def __call__(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Return the vocals of `wav` (samples × channels) and their sample rate."""
        ...


class Demucs:
    """A pretrained Demucs model, keeping only its vocal stem."""

    def __init__(self, name: str, device: str) -> None:
        self.model = vocals_model(get_model(name)).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        m = self.model
        x = convert_audio(torch.from_numpy(wav.T), sr, m.samplerate, m.audio_channels)

        # normalize like `demucs.separate`; shifts=0 disables the random time
        # shift that would make every run slightly different
        ref = x.mean(0)
        mean, std = ref.mean(), ref.std()
        out = apply_model(m, ((x - mean) / std)[None], device=self.device, shifts=0)
        voc = out[0, m.sources.index("vocals")].cpu() * std + mean
        return voc.T.numpy(), m.samplerate


def vocals_model(bag: BagOfModels) -> BagOfModels | Model:
    """Return the one model in `bag` its vocals come from, or the whole bag if they're mixed.

    Fine-tuned bags like `htdemucs_ft` hold one specialist per stem, so running
    only the vocals specialist gives the same vocals in a fraction of the time.
    """
    v = bag.sources.index("vocals")
    used = [m for m, w in zip(bag.models, bag.weights) if w[v]]
    return cast(Model, used[0]) if len(used) == 1 else bag


# each method's name is also the source its output is stored under
METHODS: dict[str, Callable[[str], Separator]] = {
    "htdemucs": lambda device: Demucs("htdemucs", device),
    "htdemucs_ft": lambda device: Demucs("htdemucs_ft", device),
}


def separate(
    ds: Dataset, method: str, ids: Iterable[str], device: str, force: bool = False
) -> Iterator[tuple[str, Path | None]]:
    """Isolate each track's vocals with `method`, yielding each track and its new file.

    Tracks already separated are skipped, with None for their file, unless `force` is set.
    """
    model: Separator | None = None
    for id in ids:
        path = ds.path(id, method)
        if path.exists() and not force:
            yield id, None
            continue

        model = model or METHODS[method](device)
        wav, sr = sf.read(ds.audio_path(id, ORIGINAL), dtype="float32", always_2d=True)
        voc, vsr = model(wav, sr)
        write_atomic(
            path, lambda p: sf.write(p, voc.clip(-1, 1), vsr, "PCM_24", format="FLAC")
        )
        yield id, path


def pick_device() -> str:
    """Return the fastest available torch device."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
