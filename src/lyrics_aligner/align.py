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

from lyrics_aligner.alignments import Span

SR = 16_000
FRAME = 320  # samples per emission frame (20ms)
WINDOW, CONTEXT = 30 * SR, 2 * SR  # chunking keeps memory flat on long songs
# letters that NFKD doesn't reduce to a-z
SPELLINGS = str.maketrans(
    {"œ": "oe", "æ": "ae", "ß": "ss", "ø": "o", "ł": "l", "đ": "d", "’": "'"}
)

Words = list[list[int]]  # a line's words, each as token ids


class Ctc:
    """A CTC letter model whose emissions lyrics are force-aligned to."""

    name: str
    labels: dict[str, int]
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
        if cache and cache.exists():
            emis = torch.load(cache)
        else:
            # half precision halves the cache, and rounding fresh ones too keeps runs alike
            emis = self.emissions(load(path)).half()
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(f".{cache.name}.tmp")
                torch.save(emis, tmp)
                tmp.replace(cache)
        words = [self.words(ln) for ln in lines]
        return align(emis.float(), words, self.sep, self.star, self.star_words)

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
        return self.normalize(torch.cat(out))

    def normalize(self, logits: torch.Tensor) -> torch.Tensor:
        """Turn logits into log-probabilities."""
        return logits.log_softmax(-1)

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

    def __init__(
        self, device: str, star: float | None = None, star_words: bool = False
    ) -> None:
        from torchaudio.pipelines import MMS_FA

        super().__init__(device, star, star_words)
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

    def __init__(
        self, device: str, star: float | None = None, star_words: bool = False
    ) -> None:
        from huggingface_hub import hf_hub_download

        super().__init__(device, star, star_words)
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


class SyllaBg(Sylla):
    """Sylla with its background-vocal head too, which times words in parentheses.

    Its emissions are the lead head's log-probabilities, then the background head's.
    """

    name = "sylla_bg"

    @cached_property
    def bg_head(self) -> torch.nn.Module:
        """The background-vocal head, over the model's last hidden states."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        weights = load_file(hf_hub_download(self.repo, "bg_head.safetensors"))
        head = torch.nn.Linear(weights["weight"].shape[1], len(self.labels))
        head.load_state_dict(weights)
        return head.to(self.device).eval()

    def logits(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.features(wav.numpy(), sampling_rate=SR, return_tensors="pt")
        out = self.model(**x.to(self.device), output_hidden_states=True)
        bg = self.bg_head(out.hidden_states[-1])
        return torch.cat([out.logits[0], bg[0]], -1)

    def normalize(self, logits: torch.Tensor) -> torch.Tensor:
        n = len(self.labels)
        return torch.cat(
            [logits[:, :n].log_softmax(-1), logits[:, n:].log_softmax(-1)], -1
        )

    def words(self, line: str) -> Words:
        n = len(self.labels)
        words = []
        for part in re.split(r"(\([^)]*\)?)", line):
            ws = super().words(part)
            words += [[t + n for t in w] for w in ws] if part.startswith("(") else ws
        return words


ALIGNERS: dict[str, type[Ctc]] = {a.name: a for a in (MmsFa, W2vBert, Sylla, SyllaBg)}


def align(
    emis: torch.Tensor,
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
        if star is not None and not star_words:
            add(garbage)
        for w in words:
            if sep is not None:
                add(sep)
            if star is not None and star_words:
                add(garbage)
            for t in w:
                add(t, i)
    if not tokens:
        return [None] * len(lines)
    if sep is not None:
        add(sep)
    if star is not None:
        add(garbage)

    optional = [star is not None and t == garbage for t in tokens]
    frames = viterbi(emis, tokens, optional)

    # a line runs from its first letter's start to its last letter's end
    times: list[Span | None] = [None] * len(lines)
    for f, k in enumerate(frames.tolist()):
        if k < 0 or (i := owner[k]) < 0:
            continue
        prev = times[i]
        times[i] = (prev[0] if prev else f * FRAME / SR, (f + 1) * FRAME / SR)
    return times


def viterbi(
    emis: torch.Tensor, tokens: list[int], optional: list[bool], blank: int = 0
) -> torch.Tensor:
    """Return the token index each frame is aligned to on the best CTC path, or -1.

    Tokens marked optional may take no frames; no two may be adjacent. Unlike
    torchaudio's `forced_align`, this finds the best path even when scores tie, as a
    constant garbage column makes them do.
    """
    # states alternate blank, token, blank, ..., token, blank; token k is state 2k+1
    n, size = len(tokens), 2 * len(tokens) + 1
    ext = torch.full((size,), blank)
    ext[1::2] = torch.tensor(tokens)
    allow = moves(tokens, optional)

    e = emis.double()  # long songs' sums need double to compare exactly
    neg = torch.full((len(allow),), -torch.inf, dtype=e.dtype)
    score = neg.new_full((size,), -torch.inf)
    # start on the first blank or token, or past an optional first token
    starts = [0, 1] + ([2, 3] if optional[0] and n > 1 else [])
    score[starts] = e[0, ext[starts]]
    back = torch.zeros((len(e), size), dtype=torch.int8)  # states moved by
    for t in range(1, len(e)):
        cands = torch.stack(
            [score]
            + [
                torch.where(ok, torch.cat([neg[:m], score])[:size], -torch.inf)
                for m, ok in enumerate(allow[1:], 1)
            ]
        )
        score, back[t] = cands.max(0)
        score = score + e[t, ext]

    # end on the last blank or token, or before an optional last token
    ends = [size - 1, size - 2] + (
        [size - 3, size - 4] if optional[-1] and n > 1 else []
    )
    s = max(ends, key=lambda i: score[i].item())
    states = torch.empty(len(e), dtype=torch.long)
    for t in range(len(e) - 1, -1, -1):
        states[t] = s
        s -= int(back[t, s])
    return torch.where(states % 2 == 1, states // 2, -1)


def moves(tokens: list[int], optional: list[bool]) -> list[torch.Tensor]:
    """Return, for each step size 0-4, which states may be entered by that step."""
    size = 2 * len(tokens) + 1
    allow = [torch.ones(size, dtype=torch.bool)] * 2 + [
        torch.zeros(size, dtype=torch.bool) for _ in range(3)
    ]
    for k, (tok, opt) in enumerate(zip(tokens, optional)):
        s = 2 * k + 1
        # from the previous token, over the blank between different tokens
        if k and tok != tokens[k - 1]:
            allow[2][s] = True
        if opt:
            allow[2][s + 1] = True  # blank to blank, skipping this token
            if k:
                allow[3][s + 1] = True  # previous token to the blank after this one
            if k + 1 < len(tokens):
                allow[3][s + 2] = True  # blank before this one to the next token
                if k and tokens[k + 1] != tokens[k - 1]:
                    allow[4][s + 2] = True  # previous token straight to the next one
    return allow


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
