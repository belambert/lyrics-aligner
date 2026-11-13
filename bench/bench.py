"""Compare lyrics alignment methods on the LRC-Bench Audio dataset."""

import json
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import typer
from demucs.pretrained import get_model
from huggingface_hub import snapshot_download
from num2words import num2words
from transformers import AutoModelForCTC, AutoTokenizer

from lyrics_aligner import audio
from lyrics_aligner.sync import (
    ALIGN_MODEL,
    FRAME,
    SILENCE_PENALTY,
    SR,
    Syncer,
    normalize,
    trim_strays,
    viterbi,
    voiced,
)

DATASET = "blambert/lrc-bench-audio"
CACHE = Path(".cache/bench")
EARLY, LATE = -0.1, 0.5  # scoring window around the reference start
STOPWORDS = {
    "en": "the and you i to my me it is in that of your on for be",
    "fr": "le la les et je tu de des un une que qui pas est dans pour mon",
    "es": "el la los y yo tu de que en un una no es mi por con",
}

app = typer.Typer(add_completion=False)


@dataclass
class Track:
    id: str
    title: str
    artist: str
    lines: list[str]
    starts: list[float]
    flac: bytes

    @cached_property
    def lang(self) -> str:
        words = re.findall(r"[\w']+", " ".join(self.lines).lower())
        return max(
            STOPWORDS, key=lambda l: sum(w in STOPWORDS[l].split() for w in words)
        )


Aligner = Callable[[Track], list[float | None]]


@app.command()
def run(systems: list[str], limit: int = 0, force: bool = False):
    """Run the named systems (or `all`) and save their predictions."""
    names = list(SYSTEMS) if systems == ["all"] else systems
    tracks = load()[: limit or None]
    for name in names:
        out = CACHE / "results" / f"{name}.json"
        if out.exists() and not force and not limit:
            print(f"{name}: cached")
            continue

        preds, t0 = {}, time.time()
        for i, tr in enumerate(tracks):
            preds[tr.id] = SYSTEMS[name](tr)
            print(f"{name} [{i + 1}/{len(tracks)}] {tr.title}", flush=True)
        secs = time.time() - t0
        if not limit:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"secs": secs, "preds": preds}))
        print(name, fmt(score(tracks, preds)), f"{secs:.0f}s")


@app.command()
def report(by_lang: bool = False):
    """Print a Markdown table of every saved result."""
    tracks = load()
    groups = sorted({t.lang for t in tracks}) if by_lang else [None]
    for lang in groups:
        sub = [t for t in tracks if lang in (None, t.lang)]
        if lang:
            print(
                f"\n{lang} ({len(sub)} tracks, {sum(len(t.lines) for t in sub)} lines)"
            )
        rows = [("System", "In window", "Predicted", "Median |d|", "Mean |d|", "Time")]
        for name in SYSTEMS:
            if (path := CACHE / "results" / f"{name}.json").exists():
                res = json.loads(path.read_text())
                s = score(sub, res["preds"])
                rows.append((name, *fmt(s).split(" | "), f"{res['secs'] / 60:.0f} min"))
        print(table(rows))


# --- scoring


def score(tracks: list[Track], preds: dict) -> dict[str, float]:
    d, n = [], 0
    for t in tracks:
        n += len(t.lines)
        d += [p - r for p, r in zip(preds[t.id], t.starts) if p is not None]
    d = np.array(d)
    return {
        "hit": ((d >= EARLY) & (d <= LATE)).sum() / n,
        "pred": len(d) / n,
        "median": float(np.median(abs(d))),
        "mean": float(np.mean(abs(d))),
    }


def fmt(s: dict) -> str:
    return f"{s['hit']:.1%} | {s['pred']:.1%} | {s['median']:.2f}s | {s['mean']:.2f}s"


def table(rows: list[tuple]) -> str:
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    lines = [
        "| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |"
        for r in rows
    ]
    lines.insert(1, "|" + "|".join("-" * (x + 2) for x in w) + "|")
    return "\n".join(lines)


# --- data and vocal stems


@cache
def load() -> list[Track]:
    root = Path(snapshot_download(DATASET, repo_type="dataset"))
    tracks = []
    for f in sorted(root.glob("data/*.parquet")):
        for r in pq.read_table(f).to_pylist():
            tracks.append(
                Track(
                    r["spotify_track_id"],
                    r["title"],
                    ", ".join(r["artists"]),
                    [l["text"] for l in r["lines"]],
                    [l["start"] for l in r["lines"]],
                    r["audio"]["bytes"],
                )
            )
    return tracks


class Separator(Syncer):
    def __init__(self, name: str):
        super().__init__()
        self.name = name

    @cached_property
    def demucs(self):
        return get_model(self.name).to(self.device).eval()


@cache
def separator(name: str) -> Separator:
    return Separator(name)


def stem(t: Track, sep: str = "htdemucs") -> np.ndarray:
    """Return 16kHz mono vocals (or the full mix for `mix`), cached on disk."""
    path = CACHE / "stems" / sep / f"{t.id}.npy"
    if path.exists():
        return np.load(path)

    flac = CACHE / "audio" / f"{t.id}.flac"
    if not flac.exists():
        flac.parent.mkdir(parents=True, exist_ok=True)
        flac.write_bytes(t.flac)
    x = audio.load(flac, SR)[0] if sep == "mix" else separator(sep).vocals(flac)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, x)
    return x


# --- CTC character and phoneme aligners


class CTC(Syncer):
    """A CTC model from the Hub, reusing the windowed emissions of `Syncer`."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name

    @cached_property
    def tok(self):
        return AutoTokenizer.from_pretrained(self.name)

    @cached_property
    def ctc(self):
        return AutoModelForCTC.from_pretrained(self.name).to(self.device).eval()

    @cached_property
    def vocab(self) -> dict[str, int]:
        return self.tok.get_vocab()

    @cached_property
    def blank(self) -> int:
        # the MMS aligner has a separate <blank>; HF wav2vec2 models use <pad>
        return self.vocab.get("<blank>", self.tok.pad_token_id)


@cache
def ctc(name: str) -> CTC:
    return CTC(name)


def ctc_align(
    model: CTC,
    vocals: np.ndarray,
    toks: list[list[int]],
    mask: bool = True,
    trim: bool = True,
    star: float | None = None,
) -> list[float | None]:
    """Like `Syncer.align`, with switchable parts; returns each line's start time.

    `star` adds a token between lines that matches any frame, scoring the frame's
    best letter minus `star`, to absorb singing that isn't in the lyrics.
    """
    emis = model.emissions(vocals)
    if mask:
        quiet = ~voiced(vocals, len(emis))
        emis[np.ix_(quiet, np.arange(emis.shape[1]) != model.blank)] -= SILENCE_PENALTY

    tokens, owner = [], []
    if star is not None:
        best = np.delete(emis, model.blank, 1).max(1, keepdims=True)
        emis = np.hstack([emis, best - star])
        sid = emis.shape[1] - 1
    for i, ids in enumerate(toks):
        if star is not None and ids:
            tokens.append(sid)
            owner.append(-1)
        tokens += ids
        owner += [i] * len(ids)

    path = viterbi(emis, np.array(tokens), blank=model.blank)
    spans: list[list] = [[] for _ in toks]
    for k, span in enumerate(path):
        if owner[k] >= 0:
            spans[owner[k]].append(span)
    return [
        (trim_strays(s) if trim else s)[0][0] * FRAME / SR if s else None for s in spans
    ]


def mms_tokens(
    model: CTC, lines: list[str], numbers: str | None = None
) -> list[list[int]]:
    if numbers:
        lines = [spell_numbers(l, numbers) for l in lines]
    return [model.tok.convert_tokens_to_ids(list(normalize(l))) for l in lines]


def spell_numbers(text: str, lang: str) -> str:
    return re.sub(r"\d+", lambda m: f" {num2words(int(m[0]), lang=lang)} ", text)


def char_tokens(model: CTC, lines: list[str], lang: str) -> list[list[int]]:
    """Map text onto a character vocabulary, keeping accents the model knows."""
    out = []
    for line in lines:
        text = spell_numbers(line.lower().replace("’", "'"), lang)
        chars = []
        for c in re.sub(r"\s+", "|", text.strip()):
            if c not in model.vocab:
                c = unicodedata.normalize("NFKD", c)[0]
            if c in model.vocab and c != model.tok.pad_token:
                chars.append(c)
        # drop delimiters left at the ends or doubled by removed punctuation
        s = re.sub(r"\|+", "|", "".join(chars)).strip("|")
        out.append([model.vocab[c] for c in s])
    return out


LANG_MODELS = {
    l: f"jonatasgrosman/wav2vec2-large-xlsr-53-{n}"
    for l, n in [("en", "english"), ("fr", "french"), ("es", "spanish")]
}
PHONEME_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
ESPEAK_LANGS = {"en": "en-us", "fr": "fr-fr", "es": "es"}


def phoneme_tokens(model: CTC, lines: list[str], lang: str) -> list[list[int]]:
    import espeakng_loader
    from phonemizer import phonemize
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    from phonemizer.separator import Separator as Sep

    # use the bundled espeak-ng, since the machine may not have one installed
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())

    phones = phonemize(
        [spell_numbers(l, lang) for l in lines],
        language=ESPEAK_LANGS[lang],
        backend="espeak",
        separator=Sep(phone=" ", word="|", syllable=""),
        strip=True,
        preserve_punctuation=False,
    )
    return [
        [model.vocab[p] for p in ps.replace("|", " ").split() if p in model.vocab]
        for ps in phones
    ]


# --- Whisper attention alignment


@cache
def whisper():
    import stable_whisper

    return stable_whisper.load_model("large-v3", device=Syncer().device)


def whisper_align(t: Track) -> list[float | None]:
    res = whisper().align(
        stem(t), "\n".join(t.lines), language=t.lang, original_split=True, verbose=None
    )
    segs = res.segments
    if len(segs) != len(t.lines):
        raise RuntimeError(f"{t.title}: {len(segs)} segments for {len(t.lines)} lines")
    return [s.start for s in segs]


# --- systems


def mms(sep="htdemucs", numbers=False, **kw) -> Aligner:
    def f(t: Track):
        m = ctc(ALIGN_MODEL)
        return ctc_align(
            m, stem(t, sep), mms_tokens(m, t.lines, numbers and t.lang), **kw
        )

    return f


def lang_ctc(t: Track) -> list[float | None]:
    m = ctc(LANG_MODELS[t.lang])
    return ctc_align(m, stem(t), char_tokens(m, t.lines, t.lang))


def phoneme_ctc(sep="htdemucs", **kw) -> Aligner:
    def f(t: Track):
        m = ctc(PHONEME_MODEL)
        return ctc_align(m, stem(t, sep), phoneme_tokens(m, t.lines, t.lang), **kw)

    return f


SYSTEMS: dict[str, Aligner] = {
    "mms": mms(),
    "mms-mix": mms(sep="mix"),
    "mms-htdemucs-ft": mms(sep="htdemucs_ft"),
    "mms-no-mask": mms(mask=False),
    "mms-no-trim": mms(trim=False),
    "mms-numbers": mms(numbers=True),
    "mms-star": mms(star=3.0),
    "lang-ctc": lang_ctc,
    "phoneme-ctc": phoneme_ctc(),
    "phoneme-star": phoneme_ctc(star=3.0),
    "phoneme-htdemucs-ft": phoneme_ctc(sep="htdemucs_ft"),
    "whisper": whisper_align,
}


if __name__ == "__main__":
    app()
