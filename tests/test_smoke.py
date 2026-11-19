"""End-to-end checks of a real aligner on real speech.

These download MMS_FA (about 1.2GB) and a 3.5s clip from torchaudio's tutorial
assets the first time, so they're skipped unless pytest is given `--slow`.
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from lyrics_aligner.align import FRAME, SR, WINDOW, MmsFa, load
from lyrics_aligner.alignments import Span

pytestmark = pytest.mark.slow

URL = (
    "https://download.pytorch.org/torchaudio/tutorial-assets/"
    "Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
)
LINES = ["I had that curiosity", "beside me at this moment"]
# where the words are, from torchaudio's forced alignment tutorial
WANT = [(0.64, 1.79), (1.87, 3.14)]
TOL = 0.25  # seconds; the models disagree by a few frames at word edges


@pytest.fixture(scope="module")
def speech() -> np.ndarray:
    """The clip's 16kHz mono samples, downloaded once into torch's hub cache."""
    path = Path(torch.hub.get_dir()) / "lyrics-aligner" / URL.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        torch.hub.download_url_to_file(URL, str(tmp), progress=False)
        tmp.replace(path)
    wav, sr = sf.read(path, dtype="float32")
    assert sr == SR and wav.ndim == 1
    return wav


@pytest.fixture(scope="module")
def mms() -> MmsFa:
    return MmsFa("cpu")


def check(times: list[Span | None], offset: float, length: float) -> None:
    """Assert the lines are timed in order, inside the audio, about where they're said."""
    assert all(t is not None for t in times), times
    spans = [t for t in times if t is not None]
    for (s, e), (ws, we) in zip(spans, WANT):
        assert 0 <= s < e <= length
        assert s - offset == pytest.approx(ws, abs=TOL)
        assert e - offset == pytest.approx(we, abs=TOL)
    assert spans[0][1] <= spans[1][0]


def test_aligns_speech(tmp_path: Path, speech: np.ndarray, mms: MmsFa) -> None:
    path, cache = tmp_path / "clip.flac", tmp_path / "emissions/clip.pt"
    sf.write(path, speech, SR)

    times = mms(path, LINES, cache)
    check(times, 0, len(speech) / SR)

    # a fresh aligner reads the cached emissions without loading the model
    again = MmsFa("cpu")
    assert again(path, LINES, cache) == times
    assert "model" not in again.__dict__


def test_aligns_across_windows(tmp_path: Path, speech: np.ndarray, mms: MmsFa) -> None:
    # the speech straddles the first window's end, with quiet noise either side
    offset = 28.0
    wav = np.random.default_rng(0).normal(0, 1e-3, 40 * SR).astype(np.float32)
    at = int(offset * SR)
    wav[at : at + len(speech)] += speech
    assert at < WINDOW < at + len(speech)
    path = tmp_path / "long.flac"
    sf.write(path, wav, SR)

    # one frame per FRAME samples, whatever the windowing
    emis = mms.emissions(load(path))
    assert abs(len(emis) - len(wav) / FRAME) <= 2

    times = mms(path, LINES)
    check(times, offset, len(wav) / SR)

    # and the lines land where they do in the clip alone, give or take a frame
    clip = tmp_path / "clip.flac"
    sf.write(clip, speech, SR)
    alone = mms(clip, LINES)
    for t, a in zip(times, alone):
        assert t is not None and a is not None
        assert np.subtract(t, offset) == pytest.approx(a, abs=1.5 * FRAME / SR)
