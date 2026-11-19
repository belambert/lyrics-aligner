"""Time lyric lines by CTC forced alignment of their letters to a model's emissions.

A model turns audio into emissions: per-frame log-probabilities over its alphabet,
with token 0 the CTC blank. Each line's words become token ids, the tokens of all
lines are joined into one sequence, and a Viterbi search finds the best path of
that sequence through the frames. A line runs from its first letter's first frame
to its last letter's last frame.
"""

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

from lyrics_aligner.alignments import Span

SR = 16_000  # sample rate the models take
FRAME = 320  # samples per emission frame (20ms)
# audio goes through a model in windows, so memory stays flat on long songs, with
# context either side so frames at a window's edge still hear their neighbors
WINDOW, CONTEXT = 30 * SR, 2 * SR
# letters that NFKD doesn't reduce to a-z
SPELLINGS = str.maketrans(
    {"œ": "oe", "æ": "ae", "ß": "ss", "ø": "o", "ł": "l", "đ": "d", "’": "'"}
)
BLANK = 0  # every model's CTC blank
NO_LINE = -1  # owner of a token that belongs to no line, like a separator

Words = list[list[int]]  # a line's words, each as token ids


# Models


class Ctc:
    """A CTC letter model whose emissions lyrics are force-aligned to.

    Subclasses supply `labels`, and optionally `sep`, plus `load`, `logits` and
    `words`. The network is loaded only when emissions aren't cached.
    """

    name: str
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
        return align(emissions, words, self.sep, self.star, self.star_words)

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
            [self.labels[c] for c in word if c in self.labels]
            for word in re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)
        ]
        return [word for word in words if word]


class Sylla(W2vBert):
    """W2vBert fine-tuned on human-timed syllables; this is its lead-vocal head."""

    name = "sylla"
    repo = "radiant-lyrics/sylla-600m-v1"


ALIGNERS: dict[str, type[Ctc]] = {a.name: a for a in (MmsFa, W2vBert, Sylla)}


# Alignment


def align(
    emissions: torch.Tensor,
    lines: list[Words],
    sep: int | None = None,
    star: float | None = None,
    star_words: bool = False,
) -> list[Span | None]:
    """Time each line by forced alignment of its tokens to the emissions.

    `sep` goes between words and at both ends. With `star`, an optional garbage token
    whose log-prob is -`star` on every frame goes between lines (or with
    `star_words`, between words) and at both ends, so singing that isn't in the
    lyrics has somewhere to go.
    """
    garbage = None
    if star is not None:
        garbage = emissions.shape[1]  # a new last column
        column = torch.full((len(emissions), 1), -star)
        emissions = torch.cat([emissions, column], 1)

    tokens, owners = token_sequence(lines, sep, garbage, star_words)
    if not tokens:
        return [None] * len(lines)
    optional = [t == garbage for t in tokens]
    frames = viterbi(emissions, tokens, optional)
    return line_spans(frames, owners, len(lines))


def token_sequence(
    lines: list[Words], sep: int | None, garbage: int | None, star_words: bool
) -> tuple[list[int], list[int]]:
    """Join the lines' tokens into one sequence for the search.

    Returns the tokens and, for each one, the index of the line it belongs to, or
    `NO_LINE` for separators and garbage. With `sep` and garbage between words,
    `[["hi"], ["yo", "yo"]]` becomes `| * h i | * y o | * y o | *`. With no letters
    at all, both lists are empty.
    """
    tokens: list[int] = []
    owners: list[int] = []

    def add(token: int, owner: int = NO_LINE) -> None:
        tokens.append(token)
        owners.append(owner)

    for i, words in enumerate(lines):
        if not words:
            continue
        if garbage is not None and not star_words:
            add(garbage)
        for word in words:
            if sep is not None:
                add(sep)
            if garbage is not None and star_words:
                add(garbage)
            for token in word:
                add(token, i)
    if not tokens:
        return [], []

    if sep is not None:
        add(sep)
    if garbage is not None:
        add(garbage)
    return tokens, owners


def line_spans(frames: torch.Tensor, owners: list[int], n: int) -> list[Span | None]:
    """Return each line's span, from its first letter's frame to its last's end."""
    spans: list[Span | None] = [None] * n
    for frame, k in enumerate(frames.tolist()):
        if k < 0 or (line := owners[k]) == NO_LINE:
            continue
        span = spans[line]
        start = span[0] if span else frame * FRAME / SR
        spans[line] = (start, (frame + 1) * FRAME / SR)
    return spans


def viterbi(
    emissions: torch.Tensor, tokens: list[int], optional: list[bool]
) -> torch.Tensor:
    """Return the token index each frame is aligned to on the best CTC path, or -1.

    Tokens marked optional may take no frames; no two may be adjacent. Unlike
    torchaudio's `forced_align`, this finds the best path even when scores tie, as a
    constant garbage column makes them do.
    """
    # states alternate blank, token, blank, ..., token, blank; token k is state 2k+1
    n, size = len(tokens), 2 * len(tokens) + 1
    labels = torch.full((size,), BLANK)
    labels[1::2] = torch.tensor(tokens)
    allowed = moves(tokens, optional)

    e = emissions.double()  # long songs' sums need double to compare exactly
    score = torch.full((size,), -torch.inf, dtype=e.dtype)
    # start on the first blank or token, or past an optional first token
    starts = [0, 1] + ([2, 3] if optional[0] and n > 1 else [])
    score[starts] = e[0, labels[starts]]

    def arriving(step: int) -> torch.Tensor:
        """Each state's score if entered from `step` states back, -inf if not allowed."""
        before = torch.cat([score.new_full((step,), -torch.inf), score])[:size]
        return torch.where(allowed[step], before, -torch.inf)

    steps = torch.zeros((len(e), size), dtype=torch.int8)  # how far each state came
    for t in range(1, len(e)):
        best, steps[t] = torch.stack([arriving(m) for m in range(len(allowed))]).max(0)
        score = best + e[t, labels]

    # end on the last blank or token, or before an optional last token
    ends = [size - 1, size - 2] + (
        [size - 3, size - 4] if optional[-1] and n > 1 else []
    )
    state = max(ends, key=lambda i: score[i].item())
    states = torch.empty(len(e), dtype=torch.long)
    for t in range(len(e) - 1, -1, -1):
        states[t] = state
        state -= int(steps[t, state])
    return torch.where(states % 2 == 1, states // 2, -1)


def moves(tokens: list[int], optional: list[bool]) -> list[torch.Tensor]:
    """Return, for each step size 0-4, which states may be entered by that step.

    Every state can stay put (0) or advance one (1). Bigger steps skip a blank
    between different tokens (2), or skip an optional token with its blanks (2-4).
    """
    size = 2 * len(tokens) + 1
    allowed = [torch.ones(size, dtype=torch.bool) for _ in range(2)] + [
        torch.zeros(size, dtype=torch.bool) for _ in range(3)
    ]
    for k, (token, opt) in enumerate(zip(tokens, optional)):
        s = 2 * k + 1
        # from the previous token, over the blank between different tokens
        if k and token != tokens[k - 1]:
            allowed[2][s] = True
        if opt:
            allowed[2][s + 1] = True  # blank to blank, skipping this token
            if k:
                allowed[3][s + 1] = True  # previous token to the blank after this one
            if k + 1 < len(tokens):
                allowed[3][s + 2] = True  # blank before this one to the next token
                if k and tokens[k + 1] != tokens[k - 1]:
                    allowed[4][s + 2] = True  # previous token straight to the next one
    return allowed


# Text and audio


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
