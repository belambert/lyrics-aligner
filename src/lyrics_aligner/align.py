"""Time lyric lines by CTC forced alignment of their letters to a model's emissions."""

import json
import re
import unicodedata
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torchaudio.functional as AF

SR = 16_000
FRAME = 320  # samples per emission frame (20ms)
WINDOW, CONTEXT = 30 * SR, 2 * SR  # chunking keeps memory flat on long songs
# letters that NFKD doesn't reduce to a-z
SPELLINGS = str.maketrans(
    {"œ": "oe", "æ": "ae", "ß": "ss", "ø": "o", "ł": "l", "đ": "d", "’": "'"}
)

Span = tuple[float, float]  # a line's start and end, in seconds
Words = list[list[int]]  # a line's words, each as token ids


class Ctc:
    """A CTC letter model whose emissions lyrics are force-aligned to."""

    name: str
    labels: dict[str, int]
    sep: int | None = None  # token the model was trained to put between words

    def __init__(self, device: str, star: float | None = None) -> None:
        self.device = device
        self.star = star

    def __call__(
        self, audio: Path | torch.Tensor, lines: list[str], cache: Path | None = None
    ) -> list[Span | None]:
        """Return each line's start and end in seconds, or None for lines with no letters.

        `audio` is a file, or a mono waveform at 16kHz. With `cache`, the emissions
        are read from that file, or saved there.
        """
        if cache and cache.exists():
            emis = torch.load(cache)
        else:
            # half precision halves the cache, and rounding fresh ones too keeps runs alike
            wav = load(audio) if isinstance(audio, Path) else audio
            emis = self.emissions(wav).half()
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(f".{cache.name}.tmp")
                torch.save(emis, tmp)
                tmp.replace(cache)
        words = [self.words(ln) for ln in lines]
        return align(emis.float(), words, self.sep, self.star)

    @cached_property
    def model(self) -> torch.nn.Module:
        """The network, loaded on first use so cached runs skip it."""
        return self.load().to(self.device).eval()

    @torch.inference_mode()
    def emissions(self, wav: torch.Tensor) -> torch.Tensor:
        """Return per-frame log-probabilities over the model's alphabet."""
        out = []
        for s in range(0, len(wav), WINDOW):
            a = max(s - CONTEXT, 0)
            e = self.logits(wav[a : s + WINDOW + CONTEXT])
            lo = (s - a) // FRAME
            out.append(e[lo : lo + WINDOW // FRAME].float().cpu())
        return torch.cat(out).log_softmax(-1)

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

    def __init__(self, device: str, star: float | None = None) -> None:
        from torchaudio.pipelines import MMS_FA

        super().__init__(device, star)
        self.labels = MMS_FA.get_dict(star=None)

    def load(self) -> torch.nn.Module:
        from torchaudio.pipelines import MMS_FA

        # its own star column is free (log-prob 0), so we add a tunable one instead
        return MMS_FA.get_model(with_star=False)

    def logits(self, wav: torch.Tensor) -> torch.Tensor:
        return self.model(wav[None].to(self.device))[0][0]

    def words(self, line: str) -> Words:
        return [[self.labels[c] for c in w] for w in ascii_words(line)]


class W2vBert(Ctc):
    """A w2v-BERT 2.0 lyrics model trained on full music mixes."""

    name = "w2v_bert"
    repo = "mrfakename/w2v-bert-2.0-music-lyrics-ctc"

    def __init__(self, device: str, star: float | None = None) -> None:
        from huggingface_hub import hf_hub_download

        super().__init__(device, star)
        self.labels = json.loads(
            Path(hf_hub_download(self.repo, "vocab.json")).read_text()
        )
        self.sep = self.labels["|"]  # also absorbs ad-libs and humming, per the card

    def load(self) -> torch.nn.Module:
        from transformers import Wav2Vec2BertForCTC

        return Wav2Vec2BertForCTC.from_pretrained(self.repo)

    @cached_property
    def features(self) -> Callable[..., Any]:
        """The model's log-mel feature extractor."""
        from transformers import AutoFeatureExtractor

        return AutoFeatureExtractor.from_pretrained(self.repo)

    def logits(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.features(wav.numpy(), sampling_rate=SR, return_tensors="pt")
        return self.model(**x.to(self.device)).logits[0]

    def words(self, line: str) -> Words:
        # the model writes lowercase NFKC text, without punctuation
        text = unicodedata.normalize("NFKC", line.lower()).replace("’", "'")
        words = [
            [self.labels[c] for c in w if c in self.labels]
            for w in re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)
        ]
        return [w for w in words if w]


class Sylla(W2vBert):
    """W2vBert fine-tuned on human-timed syllables; this is its lead-vocal head."""

    name = "sylla"
    repo = "radiant-lyrics/sylla-600m-v1"


ALIGNERS: dict[str, type[Ctc]] = {a.name: a for a in (MmsFa, W2vBert, Sylla)}


def align(
    emis: torch.Tensor,
    lines: list[Words],
    sep: int | None = None,
    star: float | None = None,
) -> list[Span | None]:
    """Time each line by forced alignment of its tokens to the emissions.

    `sep` goes between words and at both ends. With `star`, a garbage token whose
    log-prob is -`star` on every frame goes between lines and at both ends, so
    singing that isn't in the lyrics has somewhere to go.
    """
    if star is not None:
        emis = torch.cat([emis, torch.full((len(emis), 1), -star)], 1)
    garbage = emis.shape[1] - 1

    tokens: list[int] = []
    owner: list[int] = []  # the line each token belongs to, or -1

    def add(tok: int, line: int = -1) -> None:
        tokens.append(tok)
        owner.append(line)

    for i, words in enumerate(lines):
        if not words:
            continue
        if star is not None:
            add(garbage)
        for w in words:
            if sep is not None:
                add(sep)
            for t in w:
                add(t, i)
    if not tokens:
        return [None] * len(lines)
    if sep is not None:
        add(sep)
    if star is not None:
        add(garbage)

    # forced_align only runs on CPU or CUDA
    path, scores = AF.forced_align(
        emis[None].cpu(), torch.tensor([tokens], dtype=torch.int32), blank=0
    )
    spans = AF.merge_tokens(path[0], scores[0])

    # a line runs from its first letter's start to its last letter's end
    times: list[Span | None] = [None] * len(lines)
    for i, sp in zip(owner, spans, strict=True):
        if i < 0:
            continue
        t0, t1 = sp.start * FRAME / SR, sp.end * FRAME / SR
        prev = times[i]
        times[i] = (prev[0] if prev else t0, t1)
    return times


def ascii_words(text: str) -> list[str]:
    """Reduce text to words of lowercase a-z and apostrophes."""
    text = unicodedata.normalize("NFKD", text.lower().translate(SPELLINGS))
    return re.findall(
        r"[a-z']+", "".join(c for c in text if not unicodedata.combining(c))
    )


def load(path: Path) -> torch.Tensor:
    """Read audio as mono at the aligners' sample rate."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    return AF.resample(torch.from_numpy(wav.mean(1)), sr, SR)


def pick_device() -> str:
    """Return the fastest available torch device."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
