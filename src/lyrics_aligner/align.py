"""Time lyric lines with the MMS forced aligner (`torchaudio.pipelines.MMS_FA`)."""

import re
import unicodedata
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from torchaudio.pipelines import MMS_FA

from lyrics_aligner.alignments import Span

SR = 16_000
FRAME = 320  # samples per emission frame (20ms)
WINDOW, CONTEXT = 30 * SR, 2 * SR  # chunking keeps memory flat on long songs
# letters that NFKD doesn't reduce to a-z
SPELLINGS = str.maketrans(
    {"œ": "oe", "æ": "ae", "ß": "ss", "ø": "o", "ł": "l", "đ": "d", "’": "'"}
)


class MmsFa:
    """Meta's MMS model fine-tuned for alignment, with CTC forced alignment."""

    name = "mms_fa"

    def __init__(self, device: str) -> None:
        self.device = device
        self.model = MMS_FA.get_model().to(device).eval()
        self.labels = MMS_FA.get_dict()

    def __call__(self, path: Path, lines: list[str]) -> list[Span | None]:
        """Return each line's start and end in seconds, or None for lines with no letters."""
        return align(self.emissions(load(path)), lines, self.labels)

    @torch.inference_mode()
    def emissions(self, wav: torch.Tensor) -> torch.Tensor:
        """Return per-frame log-probabilities over the aligner's alphabet."""
        out = []
        for s in range(0, len(wav), WINDOW):
            a = max(s - CONTEXT, 0)
            e, _ = self.model(wav[a : s + WINDOW + CONTEXT][None].to(self.device))
            lo = (s - a) // FRAME
            out.append(e[0, lo : lo + WINDOW // FRAME].cpu())
        return torch.cat(out).log_softmax(-1)


def align(
    emis: torch.Tensor, lines: list[str], labels: dict[str, int]
) -> list[Span | None]:
    """Time each line by forced alignment of its letters against the emissions."""
    tokens: list[int] = []
    owner: list[int] = []  # the line each token belongs to
    for i, line in enumerate(lines):
        ids = [labels[c] for c in normalize(line)]
        tokens += ids
        owner += [i] * len(ids)
    if not tokens:
        return [None] * len(lines)

    # forced_align only runs on CPU or CUDA
    path, scores = AF.forced_align(
        emis[None].cpu(), torch.tensor([tokens], dtype=torch.int32), blank=0
    )
    spans = AF.merge_tokens(path[0], scores[0])

    # a line runs from its first letter's start to its last letter's end
    times: list[Span | None] = [None] * len(lines)
    for i, sp in zip(owner, spans):
        t0, t1 = sp.start * FRAME / SR, sp.end * FRAME / SR
        prev = times[i]
        times[i] = (prev[0] if prev else t0, t1)
    return times


def normalize(text: str) -> str:
    """Reduce text to the aligner's alphabet: lowercase a-z and apostrophes."""
    text = unicodedata.normalize("NFKD", text.lower().translate(SPELLINGS))
    return re.sub(r"[^a-z']", "", text)


def load(path: Path) -> torch.Tensor:
    """Read audio as mono at the aligner's sample rate."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    return AF.resample(torch.from_numpy(wav.mean(1)), sr, SR)


def pick_device() -> str:
    """Return the fastest available torch device."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
