"""CTC letter models: audio in, emissions out, and lines timed in seconds.

Each model turns audio into emissions, per-frame log-probabilities over its
alphabet, and splits a line into words of token ids. `viterbi.align` then finds
where each line is in the emissions.
"""

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF

from lyrics_aligner.alignments import Span
from lyrics_aligner.viterbi import FrameSpan, Words, align

SR = 16_000  # sample rate the models take
FRAME = 320  # samples per emission frame (20ms)
# audio goes through a model in windows, so memory stays flat on long songs, with
# context either side so frames at a window's edge still hear their neighbors
WINDOW, CONTEXT = 30 * SR, 2 * SR
# letters that NFKD doesn't reduce to a-z
SPELLINGS = str.maketrans(
    {"œ": "oe", "æ": "ae", "ß": "ss", "ø": "o", "ł": "l", "đ": "d", "’": "'"}
)


class Ctc:
    """A CTC letter model whose emissions lyrics are force-aligned to.

    Subclasses supply `repo`, `revision` and `labels`, and optionally `sep`, plus
    `load`, `logits` and `words`. The network is loaded only when emissions aren't
    cached.
    """

    name: str
    repo: str  # where the weights come from
    revision: str  # the weights' version: a commit on the Hub, or a package version
    labels: dict[str, int]  # letter -> token id
    sep: int | None = None  # token the model was trained to put between words

    def __init__(
        self, device: str, star: float | None = None, star_words: bool = False
    ) -> None:
        self.device = device
        self.star, self.star_words = star, star_words

    def __call__(
        self, path: Path, lines: list[str], cache: Path | None = None
    ) -> list[Span | None]:
        """Return each line's start and end in seconds, or None for lines with no letters.

        With `cache`, the emissions are read from that file, or saved there.
        """
        emissions = self.cached_emissions(path, cache)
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

    @property
    def emissions_key(self) -> str:
        """A short hash of everything that determines the emissions, for the cache path."""
        produced_by = [self.name, self.repo, self.revision, SR, FRAME, WINDOW, CONTEXT]
        return hashlib.sha256(json.dumps(produced_by).encode()).hexdigest()[:8]

    @cached_property
    def model(self) -> torch.nn.Module:
        """The network, loaded on first use so cached runs skip it."""
        return self.load().to(self.device).eval()

    @torch.inference_mode()
    def emissions(self, wav: torch.Tensor) -> torch.Tensor:
        """Return per-frame log-probabilities over the model's alphabet."""
        chunks = []
        for start in range(0, len(wav), WINDOW):
            # run the window with context either side, then keep only its own frames
            context_start = max(start - CONTEXT, 0)
            logits = self.logits(wav[context_start : start + WINDOW + CONTEXT])
            first = (start - context_start) // FRAME
            chunks.append(logits[first : first + WINDOW // FRAME].float().cpu())
        return torch.cat(chunks).log_softmax(-1)

    def load(self) -> torch.nn.Module:
        """Return the network."""
        raise NotImplementedError

    def logits(self, wav: torch.Tensor) -> torch.Tensor:
        """Return a window's per-frame logits."""
        raise NotImplementedError

    def words(self, line: str) -> Words:
        """Split a line into words of token ids, dropping letters the model lacks."""
        raise NotImplementedError


class MmsFa(Ctc):
    """Meta's MMS model fine-tuned for alignment (`torchaudio.pipelines.MMS_FA`)."""

    name = "mms_fa"
    repo = "torchaudio.pipelines.MMS_FA"
    # the weights ship with torchaudio, so its version (without +cpu or +cu130) pins them
    revision = f"torchaudio-{torchaudio.__version__.split('+')[0]}"

    @cached_property
    def labels(self) -> dict[str, int]:  # type: ignore[override]
        from torchaudio.pipelines import MMS_FA

        return MMS_FA.get_dict(star=None)

    def load(self) -> torch.nn.Module:
        from torchaudio.pipelines import MMS_FA

        # its own star column is free (log-prob 0), so we add a tunable one instead
        return MMS_FA.get_model(with_star=False)

    def logits(self, wav: torch.Tensor) -> torch.Tensor:
        return self.model(wav[None].to(self.device))[0][0]

    def words(self, line: str) -> Words:
        return [[self.labels[c] for c in word] for word in ascii_words(line)]


class W2vBert(Ctc):
    """A w2v-BERT 2.0 lyrics model trained on full music mixes."""

    name = "w2v_bert"
    repo = "mrfakename/w2v-bert-2.0-music-lyrics-ctc"
    revision = "1be91455793f86de803ac0707303a0998e423ce1"

    @cached_property
    def labels(self) -> dict[str, int]:  # type: ignore[override]
        from huggingface_hub import hf_hub_download

        vocab = hf_hub_download(self.repo, "vocab.json", revision=self.revision)
        labels: dict[str, int] = json.loads(Path(vocab).read_text())
        return labels

    @cached_property
    def sep(self) -> int:  # type: ignore[override]
        return self.labels["|"]  # also absorbs ad-libs and humming, per the card

    def load(self) -> torch.nn.Module:
        from transformers import Wav2Vec2BertForCTC

        return Wav2Vec2BertForCTC.from_pretrained(self.repo, revision=self.revision)

    @cached_property
    def features(self) -> Callable[..., Any]:
        """The model's log-mel feature extractor."""
        from transformers import AutoFeatureExtractor

        return AutoFeatureExtractor.from_pretrained(self.repo, revision=self.revision)

    def logits(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.features(wav.numpy(), sampling_rate=SR, return_tensors="pt")
        return self.model(**x.to(self.device)).logits[0]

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
    revision = "0a228acf0c1351ad0e2734604ee921d497d861e8"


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
