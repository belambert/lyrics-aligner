"""Isolate vocals, then time lyric lines by forced alignment or transcription."""

import re
import unicodedata
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF
from demucs.apply import apply_model
from demucs.pretrained import get_model
from transformers import AutoModelForCTC, AutoTokenizer, pipeline

from . import audio

SR = 16_000
ALIGN_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
ASR_MODEL = "openai/whisper-large-v3-turbo"
WINDOW, CONTEXT = 30 * SR, 2 * SR  # chunking for the CTC model
FRAME = 320  # samples per CTC frame (20ms)

SILENCE_DB = 40  # below the vocal stem's typical loudness
SILENCE_PENALTY = 10.0  # log-prob cost of a letter during silence
PAD = SR // 4  # samples of voiced padding around loud frames
MIN_VOICED = 0.2  # fraction of a Whisper segment that must be voiced
I_RE = re.compile(r"^I(?:'\w+)?\W*$")  # "I", "I'm", "I've": capitalized mid-line
MAX_WORDS = 16
STRAY_GAP = 1.5  # seconds between letters of one line that mark a stray
# letters NFKD doesn't decompose into a-z
SPELLINGS = str.maketrans(
    {"œ": "oe", "æ": "ae", "ß": "ss", "ø": "o", "ł": "l", "đ": "d"}
)


@dataclass
class Line:
    start: float
    end: float
    text: str
    score: float = 0.0  # mean log-prob per character; low means a doubtful alignment


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Syncer:
    """Holds the models, loading each on first use and keeping it for later tracks."""

    def __init__(self, device: str | None = None):
        self.device = device or pick_device()

    @cached_property
    def demucs(self):
        return get_model("htdemucs").to(self.device).eval()

    @cached_property
    def tok(self):
        return AutoTokenizer.from_pretrained(ALIGN_MODEL)

    @cached_property
    def ctc(self):
        return AutoModelForCTC.from_pretrained(ALIGN_MODEL).to(self.device).eval()

    @cached_property
    def asr(self):
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        return pipeline(
            "automatic-speech-recognition",
            model=ASR_MODEL,
            device=self.device,
            dtype=dtype,
        )

    @torch.inference_mode()
    def vocals(self, path: Path) -> np.ndarray:
        """Separate the vocal stem, returned as mono 16kHz audio."""
        sr = self.demucs.samplerate
        wav = torch.from_numpy(audio.load(path, sr, channels=2))
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std()

        # Demucs shifts the input by a random offset by default, so reruns differ
        x = ((wav - mean) / std)[None]
        out = apply_model(self.demucs, x, device=self.device, split=True, shifts=0)
        voc = out[0, self.demucs.sources.index("vocals")].cpu() * std + mean
        return AF.resample(voc.mean(0), sr, SR).numpy()

    def align(self, vocals: np.ndarray, lines: list[str]) -> list[Line]:
        """Time each lyric line by CTC forced alignment against the vocals."""
        tokens, owner = [], []
        for i, line in enumerate(lines):
            ids = self.tok.convert_tokens_to_ids(list(normalize(line)))
            tokens += ids
            owner += [i] * len(ids)
        if not tokens:
            raise ValueError("lyrics have no alignable (Latin-script) characters")

        # separation leaves faint instrument bleed, which would otherwise attract
        # lyrics into instrumental sections
        emis = self.emissions(vocals)
        emis[~voiced(vocals, len(emis)), 1:] -= SILENCE_PENALTY
        path = viterbi(emis, np.array(tokens))
        frames: list[list[tuple]] = [[] for _ in lines]
        for k, (t0, t1) in enumerate(path):
            frames[owner[k]].append((t0, t1, emis[t0 : t1 + 1, tokens[k]].mean()))

        # lines without letters (e.g. "...") have nothing to align and are dropped
        return [
            Line(
                f[0][0] * FRAME / SR,
                (f[-1][1] + 1) * FRAME / SR,
                text,
                float(np.mean([s for *_, s in f])),
            )
            for text, f in zip(lines, map(trim_strays, frames))
            if f
        ]

    def transcribe(self, vocals: np.ndarray) -> list[Line]:
        """Transcribe the vocals with Whisper, then time the words and split into lines."""
        out = self.asr({"raw": vocals, "sampling_rate": SR}, return_timestamps=True)
        dur = len(vocals) / SR
        segs = [
            Line(c["timestamp"][0], c["timestamp"][1] or dur, c["text"].strip())
            for c in out["chunks"]
            if c["text"].strip()
        ]

        # Whisper invents text ("Thank you.") over silence
        mask = voiced(vocals, int(dur * SR / FRAME))
        span = lambda l: mask[int(l.start * SR / FRAME) : int(l.end * SR / FRAME) + 1]
        segs = [l for l in segs if span(l).mean() > MIN_VOICED]

        # Whisper's segments don't follow lyric lines, so time each word and regroup
        try:
            words = self.align(vocals, [w for l in segs for w in l.text.split()])
        except ValueError:
            return segs  # non-Latin text: keep Whisper's coarser timestamps
        return group(words, mask)

    @torch.inference_mode()
    def emissions(self, vocals: np.ndarray) -> np.ndarray:
        """Return CTC log-probs (frames x vocab), computed in overlapping windows."""
        x = torch.from_numpy((vocals - vocals.mean()) / (vocals.std() + 1e-7)).to(
            self.device
        )
        chunks = []
        for s in range(0, len(x), WINDOW):
            lo, hi = max(0, s - CONTEXT), min(len(x), s + WINDOW + CONTEXT)
            logits = self.ctc(x[lo:hi][None]).logits[0]
            skip = (s - lo) // FRAME
            chunks.append(logits[skip : skip + (min(WINDOW, len(x) - s)) // FRAME])
        return torch.cat(chunks).log_softmax(-1).float().cpu().numpy()


def voiced(vocals: np.ndarray, n: int) -> np.ndarray:
    """Mark CTC frames where the vocal stem is loud enough to be singing."""
    frames = vocals[: n * FRAME].reshape(-1, FRAME)
    db = 10 * np.log10((frames**2).mean(1) + 1e-12)
    loud = db > np.percentile(db, 95) - SILENCE_DB

    # widen voiced regions so quiet word onsets and endings aren't cut off
    pad = PAD // FRAME
    idx = np.flatnonzero(loud)
    mask = np.zeros(n, dtype=bool)
    for d in range(-pad, pad + 1):
        mask[np.clip(idx + d, 0, n - 1)] = True
    return mask


def trim_strays(spans: list[tuple]) -> list[tuple]:
    """Drop lone letters cut off from either end of their line by a long gap.

    A letter far from its neighbours has usually latched onto noise and would set
    the line's start (or end) time. Longer pieces are kept, since singers do pause
    mid-line ("Hello... it's me"); dropping those measured worse.
    """
    gap = STRAY_GAP * SR / FRAME
    while len(spans) > 1 and spans[1][0] - spans[0][1] > gap:
        spans = spans[1:]
    while len(spans) > 1 and spans[-1][0] - spans[-2][1] > gap:
        spans = spans[:-1]
    return spans


def group(words: list[Line], mask: np.ndarray) -> list[Line]:
    """Join aligned words into lines, given the voiced-frame mask.

    Whisper capitalizes the first word of each lyric line, which marks line breaks
    well. Gaps between aligned words don't (CTC marks each letter at an instant, so
    held notes look like gaps), so a pause counts only if the vocals go silent.
    """
    frame = lambda t: int(t * SR / FRAME)
    lines = [[words[0]]] if words else []
    for prev, w in zip(words, words[1:]):
        cur = lines[-1]
        # a few words in, so names ("I'm in California") don't split lines
        capital = len(cur) >= 3 and w.text[0].isupper() and not I_RE.match(w.text)
        silent = not mask[frame(prev.end) : frame(w.start)].all()
        if capital or silent or prev.text[-1] in ".!?" or len(cur) >= MAX_WORDS:
            lines.append([w])
        else:
            cur.append(w)

    return [
        Line(
            ws[0].start,
            ws[-1].end,
            " ".join(w.text for w in ws).strip(" ,"),
            float(np.mean([w.score for w in ws])),
        )
        for ws in lines
    ]


def normalize(text: str) -> str:
    """Reduce text to the aligner's alphabet: lowercase unaccented letters and apostrophes."""
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    return re.sub(r"[^a-z']", "", text.translate(SPELLINGS))


def viterbi(
    emis: np.ndarray, tokens: np.ndarray, blank: int = 0
) -> list[tuple[int, int]]:
    """CTC forced alignment; returns the (first, last) frame of each token."""
    T, L = len(emis), len(tokens)
    ext = np.full(2 * L + 1, blank)
    ext[1::2] = tokens
    S = len(ext)
    if T < L:
        raise ValueError("audio too short for lyrics")

    # a skip over a blank is allowed only between different labels
    skip = np.zeros(S, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]

    alpha = np.full(S, -np.inf)
    alpha[:2] = emis[0, ext[:2]]
    back = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        stay, step, jump = (
            alpha,
            np.r_[-np.inf, alpha[:-1]],
            np.r_[-np.inf, -np.inf, alpha[:-2]],
        )
        jump = np.where(skip, jump, -np.inf)
        cand = np.stack([stay, step, jump])
        back[t] = cand.argmax(0)
        alpha = cand.max(0) + emis[t, ext]

    s = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    spans: dict[int, list[int]] = {}
    for t in range(T - 1, -1, -1):
        if s % 2:
            spans.setdefault(s // 2, [t, t])[0] = t
        s -= int(back[t, s])
    return [(spans[k][0], spans[k][1]) for k in range(L)]
