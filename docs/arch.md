# Architecture

This document describes how `lyrics-aligner` is put together, and ends
with suggestions for improving it. See the [README](../README.md) for setup, usage
and results.

## Overview

The repo is a small research harness for lyrics-to-audio forced alignment. It
does three things:

1. **Load** the LRC-Bench Audio benchmark (55 tracks with line timings checked by
   ear) and its separated-vocals variants from Hugging Face.
2. **Align** each track's lyric lines to its audio with a CTC letter model and a
   custom Viterbi search, then save and score the line timings.
3. **Inspect** tracks in a local web player that highlights lyrics in time,
   against either the reference or any saved alignment run.

The whole package is about 930 lines of Python plus a 250-line HTML page:

| Module          | Lines | Role                                                         |
|-----------------|-------|--------------------------------------------------------------|
| `cli.py`        | 156   | Typer app with the `align` and `inspect` commands.           |
| `dataset.py`    | 110   | Track metadata, lazy dataset download, audio extraction.     |
| `models.py`     | 260   | CTC models, emission caching, text normalization, audio.     |
| `viterbi.py`    | 176   | Token sequence, Viterbi search, frame spans; no audio.       |
| `alignments.py` | 90    | Naming, saving, loading and scoring alignment runs.          |
| `inspect.py`    | 134   | Stdlib HTTP server for the inspect API and audio streaming.  |
| `inspect.html`  | 252   | Single-page player UI in vanilla JS.                         |

## Components

```mermaid
flowchart LR
    subgraph HF["Hugging Face Hub"]
        dsO[("lrc-bench-audio")]
        dsH[("lrc-bench-vocals-htdemucs")]
        dsF[("lrc-bench-vocals-htdemucs-ft")]
        mMMS[("torchaudio MMS_FA")]
        mW2V[("w2v-bert-2.0-music-lyrics-ctc")]
        mSyl[("sylla-600m-v1")]
    end

    subgraph pkg["lyrics_aligner"]
        cli["cli.py<br/>Typer app"]
        dataset["dataset.py<br/>Dataset, Track, Line"]
        models["models.py<br/>Ctc models"]
        viterbi["viterbi.py<br/>align, viterbi"]
        runs["alignments.py<br/>run_name, save, load_all, score"]
        inspect["inspect.py<br/>HTTP server"]
        html["inspect.html<br/>browser UI"]
    end

    subgraph disk["Local disk"]
        audio[(".cache/lrc-bench/#lt;source#gt;/*.flac")]
        emis[(".cache/lrc-bench/emissions/#lt;aligner#gt;/#lt;source#gt;/*.pt")]
        json[("alignments/*.json<br/>(in git)")]
    end

    cli -- align --> dataset
    cli -- align --> models
    cli -- align --> runs
    cli -- inspect --> inspect
    inspect --> dataset
    inspect --> runs
    inspect -- serves --> html

    dataset -- snapshot_download --> dsO & dsH & dsF
    dataset -- extracts --> audio
    models -- reads --> audio
    models -- loads --> mMMS & mW2V & mSyl
    models <-- reads/writes --> emis
    models -- emissions, tokens --> viterbi
    runs <-- reads/writes --> json
```

Dependencies between modules point one way. `cli` and `inspect` sit on top;
`models` depends on `viterbi` and `alignments.Span`; `viterbi` depends only on
torch; and `alignments` depends only on `dataset.Track`. The CLI imports
`models`, and with it torch, torchaudio and transformers, only inside `align`, so
`inspect` and `--help` never pay for them.

## Classes and Types

### Data, Runs and the Inspect Server

```mermaid
classDiagram
    direction LR

    class Line {
        <<frozen dataclass>>
        start: float
        end: float
        text: str
    }
    class Track {
        <<frozen dataclass>>
        id: str
        title: str
        artists: list~str~
        duration: float
        lines: list~Line~
    }
    class Dataset {
        cache: Path
        sources: Mapping~str, str~
        tracks: dict~str, Track~
        audio_path(id, source) Path
        -_shards_of(source) dict~str, Path~
        -_files(source) list~Path~
    }
    class Score {
        <<frozen dataclass>>
        lines: int
        predicted: float
        within: dict~float, float~
        median: float
        mean: float
    }
    class Handler {
        <<BaseHTTPRequestHandler>>
        dataset: Dataset
        runs_dir: Path
        do_GET()
    }

    Track "1" *-- "*" Line
    Dataset "1" *-- "*" Track
    Handler --> Dataset
    Score ..> Track : scored against
```

`Dataset`, `Track` and `Line` are in `dataset.py`, `Score` in `alignments.py`,
and `Handler` in `inspect.py`.

### Models

```mermaid
classDiagram
    direction LR

    class Ctc {
        <<abstract>>
        name: str
        labels: dict~str, int~
        sep: int | None
        device: str
        star: float | None
        star_words: bool
        batch_size: int
        model: nn.Module
        __call__(path, lines, cache) list~Span | None~
        cached_emissions(path, cache) Tensor
        spans(emissions, lines) list~Span | None~
        emissions(wav) Tensor
        load() nn.Module*
        logits(wavs) list~Tensor~*
        words(line) Words*
    }
    class MmsFa {
        name = "mms_fa"
        labels: dict~str, int~
    }
    class W2vBert {
        name = "w2v_bert"
        repo: str
        labels: dict~str, int~
        sep: int
        features: FeatureExtractor
    }
    class Sylla {
        name = "sylla"
        repo: str
    }

    Ctc <|-- MmsFa
    Ctc <|-- W2vBert
    W2vBert <|-- Sylla
```

Key aliases:

| Alias       | Definition                       | Meaning                                            |
|-------------|----------------------------------|----------------------------------------------------|
| `Span`      | `tuple[float, float]`            | A line's start and end in seconds.                 |
| `Timings`   | `Mapping[str, list[Span\|None]]` | Track id to each line's span, or None if untimed.  |
| `Words`     | `list[list[int]]`                | A line's words, each as model token ids.           |
| `FrameSpan` | `tuple[int, int]`                | A line's first frame and the frame after its last. |

`Ctc` is a template-method base class. Subclasses supply `labels` (and `sep`,
if they have one) plus three hooks (`load`, `logits`, `words`), and the base
class handles windowed inference, the emission cache (`cached_emissions`) and
the call into `viterbi.align` (`spans`); `__call__` does the last two in turn.
Labels are `cached_property`s, so a subclass downloads its vocabulary only when
it first splits a line. `ALIGNERS` maps each subclass's `name` to the class;
the CLI keeps a parallel hard-coded list so it can build its enum without
importing torch, and a test checks the two agree.

### Windows and Batches

`emissions` cuts the audio into 30-second windows, each with 2 seconds of
context either side (so the first is 32s, middle ones 34s and the last
whatever is left), and keeps only each window's own frames. It passes up to
`batch_size` windows (4 by default, `--batch-size`) to `logits` at once,
except the last, usually short, one, which goes on its own: padding it to full
length would cost as much as a whole window. `logits` runs a batch as one
right-padded tensor, and has to give each window the logits it would get
alone:

- `MmsFa` layer-normalizes each window's samples itself, since torchaudio's
  wrapper normalizes over the whole input tensor, and calls the
  `Wav2Vec2Model` inside it with each window's length. Its convolutions have
  no padding, and the encoder zeroes and masks frames past each length.
- `W2vBert` extracts log-mel features one window at a time, since they are
  normalized over time, pads them with the extractor's padding value, and
  passes the attention mask. The conformer's depthwise convolution is causal,
  so right padding never reaches a window's frames.

So a padded window differs from running it alone only by float32 rounding: up
to about 1e-3 in the log-probabilities of unlikely letters, the same as
changing the number of CPU threads, and well inside the half-precision cache's
own rounding. A test with small random networks checks this.

On a CPU, batching saves no time, since one window already keeps every core
busy; what it gains on a GPU hasn't been measured yet.

## Workflows

### Aligning a Source

`lyrics-aligner align --aligner sylla --source htdemucs --star 1 --star-words`

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant C as cli.align
    participant D as Dataset
    participant M as Ctc subclass
    participant A as viterbi
    participant R as alignments

    U->>C: align --aligner --source [--star] [--limit --no-save]
    C->>D: Dataset()
    D->>D: download original parquet, read metadata
    C->>M: ALIGNERS[name](device, star, star_words, batch_size)
    loop each track (first N with --limit)
        Note over C,M: in a worker thread, one track ahead
        C->>D: audio_path(id, source)
        D-->>C: .flac (extracted on first use)
        C->>M: cached_emissions(path, cache path)
        alt emissions cached
            M->>M: torch.load(cache)
        else
            M->>M: load audio, 16kHz mono
            M->>M: emissions(): 30s windows + 2s context, batched, log_softmax
            M->>M: save half precision, atomically
        end
        Note over C,M: back on the main thread
        C->>M: spans(emissions, line texts)
        M->>M: words() per line
        M->>A: align(emissions, words, sep, star, star_words)
        A-->>M: list[FrameSpan | None]
        M-->>C: list[Span | None] (frames to seconds)
    end
    opt unless --no-save
        C->>R: save(name, timings, **meta)
    end
    C->>R: score(tracks, timings)
    C-->>U: print Score
```

The model is a `cached_property`, so when every track's emissions are cached it
is never loaded and a sweep over `--star` takes seconds.

`align_tracks` gets emissions through `cli.ahead`, which runs them in a single
worker thread, one track ahead: while the main thread runs Viterbi on track
*i*, the worker computes track *i+1*'s emissions (on the GPU, when there is
one). Tracks are still searched and printed in order. An error in the worker
is raised on the main thread when that track comes up, and no further track is
started. On a CPU the two share the same cores, so this saves nothing there;
on a GPU it can hide the search, about a second for a whole song, but that
hasn't been measured yet.

### Inside `viterbi.align`

`align` turns the lines into one flat token sequence (`token_sequence`), runs
Viterbi, then maps frames back to lines (`line_spans`). Spans stay in frames,
so `viterbi` knows nothing about audio; `Ctc.__call__` turns them into seconds.
With `sep` (w2v_bert and Sylla) and `--star 1 --star-words`, two lines
`["hi"]` and `["yo", "yo"]` become:

```text
 |  *  h i  |  *  y o  |  *  y o  |  *
 ── ─  ─ ─  ── ─  ─ ─  ── ─  ─ ─  ── ─
 -1 -1 0 0  -1 -1 1 1  -1 -1 1 1  -1 -1   <- owner (line index, or NO_LINE)
```

`*` is the garbage column appended to the emissions with a constant
log-probability of `-star`. It is marked optional, so Viterbi may skip it. A
line's span runs from the first frame on one of its letters to the end of the
last.

The CTC state graph interleaves blanks with tokens (token `k` is state
`2k+1`). `allowed_steps` precomputes which states may be entered by a step of
0 to 4 states:

```mermaid
flowchart LR
    b0((blank)) --> t0["tok k-1"] --> b1((blank)) --> t1["* (optional)"] --> b2((blank)) --> t2["tok k+1"]
    t0 -. "+2 skip blank<br/>(tokens differ)" .-> t1
    b1 -. "+2 skip *" .-> b2
    t0 -. "+3" .-> b2
    b1 -. "+3" .-> t2
    t0 -. "+4 skip blank, *, blank<br/>(tokens differ)" .-> t2
```

`viterbi` then runs one vectorized step per frame in float64, storing how far
each state came (an `int8` back-pointer), and picks the best of the allowed end states. Unlike
`torchaudio.functional.forced_align`, it breaks ties correctly and supports
optional tokens.

### Inspecting

`lyrics-aligner inspect`

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser (inspect.html)
    participant H as Handler
    participant D as Dataset
    participant R as alignments

    B->>H: GET /
    H-->>B: inspect.html
    B->>H: GET /api/tracks
    H-->>B: id, title, artists, duration for every track
    B->>H: GET /api/tracks/{id}
    H->>R: load_all(alignments/)
    H-->>B: track lines + sources + this track's runs
    B->>H: GET /audio/{source}/{id}.flac (Range)
    H->>D: audio_path(id, source)
    Note over D: first use of a source downloads<br/>its whole dataset (under a lock)
    H-->>B: 200 or 206 partial content, streamed in 64KB chunks
    B->>B: tick(): highlight active line, show error d per line
```

The server is a `ThreadingHTTPServer` bound to `127.0.0.1`, since the audio is
copyrighted. Runs are reread on each track request, so new alignments appear
without a restart.

### Running on Slurm

`scripts/align.sbatch` wraps one `align` invocation with one GPU, 16GB and a
1-hour limit, logging to `logs/`. Each job writes its own
`alignments/<run>.json`, so jobs for different runs can go in parallel. Jobs
for the same aligner and source share the emissions cache, which is written
atomically.

## Storage Layout

```text
.cache/lrc-bench/                     # gitignored
├── original/<track id>.flac          # extracted from parquet on first use
├── htdemucs/<track id>.flac
├── htdemucs_ft/<track id>.flac
└── emissions/<aligner>/<source>/<track id>.pt   # fp16 log-probs, ~18MB each
alignments/                           # committed
└── <aligner>[-star<C>[-words]]-<source>.json
~/.cache/huggingface/                 # parquet shards and model weights
```

A run file holds the run's settings, a `created` timestamp and `tracks`, one
track per line for readable diffs, with no lyrics.

## Testing and CI

| Test file             | Covers                                                               |
|-----------------------|----------------------------------------------------------------------|
| `test_dataset.py`     | Metadata loading, audio extraction, lazy per-source download.        |
| `test_models.py`      | Text normalization, the aligner list, emission cache, batching.      |
| `test_cli.py`         | `ahead` ordering and errors, `align_tracks` progress.                |
| `test_viterbi.py`     | `align`, Viterbi ties and skips, allowed steps.                      |
| `test_alignments.py`  | Scoring and the save/load round trip.                                |
| `test_inspect.py`     | Range parsing, JSON API, ranged audio, 404s, against a live server.  |

Tests use a synthetic two-track parquet dataset (`tests/conftest.py`) injected
through `Dataset`'s `download` parameter, so they never touch the network or a
real model.

CI runs on pushes to `main` and on PRs:

- `lint.yml` checks formatting with `uv run --only-dev black --check` and
  `isort --check-only`, using the dev group's versions without installing the
  project or torch.
- `test.yml` runs `uv sync`, then `uv run mypy src tests` and `uv run pytest`.
  It sets `UV_INDEX` to point the `pytorch-cuda` index at the CPU wheels, so the
  runner installs `+cpu` torch instead of several GB of CUDA. PyPI is listed
  first in the same variable because an index given that way isn't explicit and
  would otherwise be searched for every package. A plain `uv sync` still gets
  CUDA torch on Linux.

## Suggestions

Roughly in order of value for the effort.

### Correctness and Reproducibility

- **Key the emission cache on what produced it.** The cache path is
  `<aligner>/<source>/<id>.pt`, so changing the windowing, the model revision or
  the frame rate silently reuses stale emissions; the README asks you to delete
  the folder by hand. Including a short hash of `(repo, revision, WINDOW,
  CONTEXT, SR)` in the path, or storing it alongside and checking on load,
  would make this safe.
- **Pin model revisions.** `W2vBert` and `Sylla` load `repo` at its latest
  revision, so results in the README can drift if upstream changes. Passing a
  `revision=` commit hash to `from_pretrained` and `hf_hub_download` would fix
  them, and would also feed the cache key above.
- **Record more in run files.** Runs store aligner, source and star settings,
  but not the code commit, model revision or device. Adding `git rev-parse
  HEAD` and the revision makes old runs explainable.

### Evaluation

- **Add a `score` (or `report`) command.** Scores are printed only at align
  time and the README results table is maintained by hand. A command that
  scores every file in `alignments/` and prints the Markdown table would keep
  the README honest and make it easy to rescore with new metrics.
- **Score line ends and per-track breakdowns.** Only start errors are scored.
  End error and a per-track table, sorted by worst miss, would show where the
  remaining 1 to 5 second misses come from.
- **Keep word timings.** `align` already knows every letter's frames, so it can
  return word spans at almost no cost. That enables word-level evaluation later
  and word highlighting in the inspect page.

### Structure

- **Share the atomic write.** `Ctc.cached_emissions` and `Dataset.audio_path`
  both write a temporary file and rename it. A small helper used by both would
  keep that in one place.
- **Register aligners without importing torch.** The CLI's hard-coded aligner
  list duplicates `ALIGNERS`. Moving names and class paths into a light
  `aligners.py` registry, with classes imported on demand, removes the
  duplication and the guarding test.
- **Make alignment settings a value.** `star` and `star_words` are threaded
  through the constructor, `align`, the run name and the run metadata
  separately. A frozen `AlignConfig` dataclass with a `name` property would
  give one place to add options such as word timings or a per-model star cost.

### Tooling

- **Add an end-to-end smoke test.** No test exercises a real model. A tiny
  slow-marked test that aligns a few seconds of audio with `mms_fa` (small and
  bundled with torchaudio) would catch window and frame-rate mismatches that
  the synthetic tests can't.
