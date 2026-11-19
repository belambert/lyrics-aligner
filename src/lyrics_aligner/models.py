"""CTC letter models: audio in, emissions out, and lines timed in seconds.

Each model turns audio into emissions, per-frame log-probabilities over its
alphabet, and splits a line into words of token ids. `viterbi.align` then finds
where each line is in the emissions.
"""

import json
import re
import unicodedata
from functools import cached_property
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

from lyrics_aligner.alignments import Span
from lyrics_aligner.viterbi import FrameSpan, Words, align

SR = 16_000  # sample rate the models take
FRAME = 320  # samples per emission frame (20ms)
# audio goes through a model in windows, so memory stays flat on long songs, with
# context either side so frames at a window's edge still hear their neighbors
WINDOW, CONTEXT = 30 * SR, 2 * SR
BATCH = 4  # windows per model call; fewer use less memory, with the same results
# letters that NFKD doesn't reduce to a-z
SPELLINGS = str.maketrans(
    {"œ": "oe", "æ": "ae", "ß": "ss", "ø": "o", "ł": "l", "đ": "d", "’": "'"}
)


class Ctc:
    """A CTC letter model whose emissions lyrics are force-aligned to.

    Subclasses supply `labels`, and optionally `sep`, plus `load`, `logits` and
    `words`. The network is loaded only when emissions aren't cached. Up to
    `batch_size` windows of a song go through it at once.
    """

    name: str
    labels: dict[str, int]  # letter -> token id
    sep: int | None = None  # token the model was trained to put between words

    def __init__(
        self,
        device: str,
        star: float | None = None,
        star_words: bool = False,
        batch_size: int = BATCH,
    ) -> None:
        self.device = device
        self.star, self.star_words = star, star_words
        self.batch_size = batch_size

    def __call__(
        self, path: Path, lines: list[str], cache: Path | None = None
    ) -> list[Span | None]:
        """Return each line's start and end in seconds, or None for lines with no letters.

        With `cache`, the emissions are read from that file, or saved there.
        """
        return self.spans(self.cached_emissions(path, cache), lines)

    def spans(self, emissions: torch.Tensor, lines: list[str]) -> list[Span | None]:
        """Time each line in the emissions, in seconds; None for lines with no letters."""
        words = [self.words(line) for line in lines]
        spans = align(emissions, words, self.sep, self.star, self.star_words)
        return [None if span is None else seconds(span) for span in spans]

    def cached_emissions(self, path: Path, cache: Path | None) -> torch.Tensor:
        """Return the audio's emissions, from `cache` if it exists, else computed."""
        if cache and cache.exists():
            return torch.load(cache).float()

        # half precision halves the cache, and rounding fresh ones too keeps runs alike
        emissions = self.emissions(load(path)).half()
        if cache:
            # write then rename so concurrent readers never see a partial file
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f".{cache.name}.tmp")
            torch.save(emissions, tmp)
            tmp.replace(cache)
        return emissions.float()

    @cached_property
    def model(self) -> torch.nn.Module:
        """The network, loaded on first use so cached runs skip it."""
        return self.load().to(self.device).eval()

    @torch.inference_mode()
    def emissions(self, wav: torch.Tensor) -> torch.Tensor:
        """Return per-frame log-probabilities over the model's alphabet."""
        # each window runs with context either side, then keeps only its own frames
        windows, firsts = [], []
        for start in range(0, len(wav), WINDOW):
            context_start = max(start - CONTEXT, 0)
            windows.append(wav[context_start : start + WINDOW + CONTEXT])
            firsts.append((start - context_start) // FRAME)

        # batches are padded to their longest window, so the last window, which is
        # usually short, runs on its own rather than padded to full length
        last = len(windows) - 1
        bounds = [*range(0, last, self.batch_size), last, len(windows)]
        chunks = []
        for a, b in zip(bounds, bounds[1:]):
            for logits, first in zip(self.logits(windows[a:b]), firsts[a:b]):
                chunks.append(logits[first : first + WINDOW // FRAME].float().cpu())
        return torch.cat(chunks).log_softmax(-1)

    def load(self) -> torch.nn.Module:
        """Return the network."""
        raise NotImplementedError

    def logits(self, wavs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Return each window's per-frame logits, run as one padded batch.

        Each window's logits must match running it alone: the padding has to be
        masked out, and anything normalized over time normalized per window.
        """
        raise NotImplementedError

    def words(self, line: str) -> Words:
        """Split a line into words of token ids, dropping letters the model lacks."""
        raise NotImplementedError


class MmsFa(Ctc):
    """Meta's MMS model fine-tuned for alignment (`torchaudio.pipelines.MMS_FA`)."""

    name = "mms_fa"

    @cached_property
    def labels(self) -> dict[str, int]:  # type: ignore[override]
        from torchaudio.pipelines import MMS_FA

        return MMS_FA.get_dict(star=None)

    def load(self) -> torch.nn.Module:
        from torchaudio.pipelines import MMS_FA

        # its own star column is free (log-prob 0), so we add a tunable one instead.
        # The wrapper's input layer norm would span the whole batch, so we take the
        # Wav2Vec2Model inside and normalize each window in `logits` instead.
        model: torch.nn.Module = MMS_FA.get_model(with_star=False).model
        return model

    def logits(self, wavs: list[torch.Tensor]) -> list[torch.Tensor]:
        lengths = torch.tensor([len(w) for w in wavs])
        # the convolutions have no padding, and the encoder masks frames past
        # each window's length, so zero padding doesn't reach its frames
        x = torch.nn.utils.rnn.pad_sequence(
            [F.layer_norm(w, w.shape) for w in wavs], batch_first=True
        )
        logits, frames = self.model(x.to(self.device), lengths.to(self.device))
        return [out[:n] for out, n in zip(logits, frames.tolist())]

    def words(self, line: str) -> Words:
        return [[self.labels[c] for c in word] for word in ascii_words(line)]


class W2vBert(Ctc):
    """A w2v-BERT 2.0 lyrics model trained on full music mixes."""

    name = "w2v_bert"
    repo = "mrfakename/w2v-bert-2.0-music-lyrics-ctc"

    @cached_property
    def labels(self) -> dict[str, int]:  # type: ignore[override]
        from huggingface_hub import hf_hub_download

        vocab = hf_hub_download(self.repo, "vocab.json")
        labels: dict[str, int] = json.loads(Path(vocab).read_text())
        return labels

    @cached_property
    def sep(self) -> int:  # type: ignore[override]
        return self.labels["|"]  # also absorbs ad-libs and humming, per the card

    def load(self) -> torch.nn.Module:
        from transformers import Wav2Vec2BertForCTC

        return Wav2Vec2BertForCTC.from_pretrained(self.repo)

    @cached_property
    def features(self) -> Any:
        """The model's log-mel feature extractor."""
        from transformers import AutoFeatureExtractor

        return AutoFeatureExtractor.from_pretrained(self.repo)

    def logits(self, wavs: list[torch.Tensor]) -> list[torch.Tensor]:
        # features are normalized per window, so extract them one window at a time,
        # then pad them as the extractor does, masked out of attention; the
        # conformer's convolution is causal, so right padding doesn't reach back
        feats = [
            self.features(w.numpy(), sampling_rate=SR, return_tensors="pt")
            for w in wavs
        ]
        pad = self.features.padding_value
        x = torch.nn.utils.rnn.pad_sequence(
            [f.input_features[0] for f in feats], batch_first=True, padding_value=pad
        )
        mask = torch.nn.utils.rnn.pad_sequence(
            [f.attention_mask[0] for f in feats], batch_first=True
        )
        out = self.model(
            input_features=x.to(self.device), attention_mask=mask.to(self.device)
        )
        return [o[: len(f.input_features[0])] for o, f in zip(out.logits, feats)]

    def words(self, line: str) -> Words:
        # the model writes lowercase NFKC text, without punctuation
        text = unicodedata.normalize("NFKC", line.lower()).replace("’", "'")
        words = [
            [self.labels[c] for c in word if c in self.labels]
            for word in re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)
        ]
        return [word for word in words if word]


class Sylla(W2vBert):
    """W2vBert fine-tuned on human-timed syllables; this is its lead-vocal head."""

    name = "sylla"
    repo = "radiant-lyrics/sylla-600m-v1"


ALIGNERS: dict[str, type[Ctc]] = {a.name: a for a in (MmsFa, W2vBert, Sylla)}


# Text and audio


def seconds(span: FrameSpan) -> Span:
    """Convert a span of emission frames to seconds."""
    start, end = span
    return start * FRAME / SR, end * FRAME / SR


def ascii_words(text: str) -> list[str]:
    """Reduce text to words of lowercase a-z and apostrophes."""
    text = unicodedata.normalize("NFKD", text.lower().translate(SPELLINGS))
    letters = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[a-z']+", letters)


def load(path: Path) -> torch.Tensor:
    """Read audio as mono at the aligners' sample rate."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    return AF.resample(torch.from_numpy(wav.mean(1)), sr, SR)


def pick_device() -> str:
    """Return the fastest available torch device."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
