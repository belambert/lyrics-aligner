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

The whole package is about 900 lines of Python plus a 250-line HTML page:

| Module          | Lines | Role                                                         |
|-----------------|-------|--------------------------------------------------------------|
| `cli.py`        | 117   | Typer app with the `align` and `inspect` commands.           |
| `aligners.py`   | 45    | Aligner registry and `AlignConfig` run settings; no torch.   |
| `dataset.py`    | 108   | Track metadata, lazy dataset download, audio extraction.     |
| `models.py`     | 207   | CTC models, emission caching, text normalization, audio.     |
| `viterbi.py`    | 179   | Token sequence, Viterbi search, frame spans; no audio.       |
| `alignments.py` | 78    | Saving, loading and scoring alignment runs.                  |
| `files.py`      | 18    | Atomic file writes, so readers never see a partial file.     |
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
        reg["aligners.py<br/>ALIGNERS, get, AlignConfig"]
        dataset["dataset.py<br/>Dataset, Track, Line"]
        models["models.py<br/>Ctc models"]
        viterbi["viterbi.py<br/>align, viterbi"]
        runs["alignments.py<br/>save, load_all, score"]
        inspect["inspect.py<br/>HTTP server"]
        files["files.py<br/>atomic_write"]
        html["inspect.html<br/>browser UI"]
    end

    subgraph disk["Local disk"]
        audio[(".cache/lrc-bench/#lt;source#gt;/*.flac")]
        emis[(".cache/lrc-bench/emissions/#lt;aligner#gt;/#lt;source#gt;/*.pt")]
        json[("alignments/*.json<br/>(in git)")]
    end

    cli -- align --> dataset
    cli --> reg
    reg -. imports on demand .-> models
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
    dataset & models & runs -.-> files
```

Dependencies between modules point one way. `cli` and `inspect` sit on top;
`models` depends on `viterbi` and `alignments.Span`; `viterbi` depends only on
torch and `aligners.AlignConfig`; and `alignments` depends only on
`dataset.Track`. `aligners` imports nothing from the package until
`aligners.get` imports a model class. `dataset`, `models` and `alignments` write
their files through `files.atomic_write`, which writes a hidden temporary file
and renames it, so concurrent readers (other Slurm jobs, the inspect server)
never see a partial one. The CLI imports `models`, and with it torch,
torchaudio and transformers, only inside `align` (through `aligners.get`), so
`inspect` and `--help` never pay for them; a test checks that they don't import
torch.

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
        config: AlignConfig | None
        model: nn.Module
        __call__(path, lines, cache) list~Span | None~
        cached_emissions(path, cache) Tensor
        emissions(wav) Tensor
        load() nn.Module*
        logits(wav) Tensor*
        words(line) Words*
    }
    class AlignConfig {
        <<frozen dataclass>>
        aligner: str
        source: str
        star: float | None
        star_words: bool
        name: str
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
    Ctc --> AlignConfig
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
the call into `viterbi.align`. Labels are `cached_property`s, so a subclass
downloads its vocabulary only when it first splits a line. `aligners.ALIGNERS`
maps each subclass's `name` to its `"module:class"` path, so the CLI builds its
`--aligner` choices from it without importing torch, and `aligners.get(name)`
imports the class when a run needs it.

`AlignConfig`, also in `aligners.py`, holds a run's settings: the aligner, the
source, and the garbage token's `star` cost and `star_words` placement. The CLI
builds one from its options and the model passes it on to `viterbi.align`. Its
`name` property, `<aligner>[-star<C>[-words]]-<source>`, names the run and its
file, and its fields are the settings saved in the run file, so a new option
goes in one place.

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
    C->>C: config = AlignConfig(aligner, source, star, star_words)
    C->>M: aligners.get(config.aligner)(device, config)
    loop each track (first N with --limit)
        C->>D: audio_path(id, source)
        D-->>C: .flac (extracted on first use)
        C->>M: model(path, line texts, cache path)
        alt emissions cached
            M->>M: torch.load(cache)
        else
            M->>M: load audio, 16kHz mono
            M->>M: emissions(): 30s windows + 2s context, log_softmax
            M->>M: save half precision, atomically
        end
        M->>M: words() per line
        M->>A: align(emissions, words, sep, config)
        A-->>M: list[FrameSpan | None]
        M-->>C: list[Span | None] (frames to seconds)
    end
    opt unless --no-save
        C->>R: save(config.name, timings, **asdict(config))
    end
    C->>R: score(tracks, timings)
    C-->>U: print Score
```

The model is a `cached_property`, so when every track's emissions are cached it
is never loaded and a sweep over `--star` takes seconds.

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

A run file holds the run's settings (the `AlignConfig` fields), a `created`
timestamp and `tracks`, one track per line for readable diffs, with no lyrics.

## Testing and CI

| Test file             | Covers                                                               |
|-----------------------|----------------------------------------------------------------------|
| `test_dataset.py`     | Metadata loading, audio extraction, lazy per-source download.        |
| `test_aligners.py`    | The registry resolves, `AlignConfig` names every saved run.          |
| `test_cli.py`         | `--help` and `inspect` run without importing torch.                  |
| `test_models.py`      | Text normalization, emission cache.                                  |
| `test_viterbi.py`     | `align`, Viterbi ties and skips, allowed steps.                      |
| `test_alignments.py`  | Scoring and the save/load round trip.                                |
| `test_files.py`       | Atomic writes, and keeping the old file when a write fails.          |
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

### Performance

Cached runs already take seconds, so model inference dominates a fresh run.

- **Batch the windows.** `Ctc.emissions` runs each 34-second window through
  the model one at a time. Padding a song's windows into one or a few batches
  would use the GPU much better, especially for the 600M-parameter w2v-BERT
  models.
- **Overlap model and search.** Emissions for track *i+1* could be computed
  on the GPU while Viterbi runs for track *i* on the CPU, using a single worker
  thread. This matters more if the search grows, for example with word-level
  stars on long songs, since `viterbi` steps through frames in a Python loop.

### Tooling

- **Add an end-to-end smoke test.** No test exercises a real model. A tiny
  slow-marked test that aligns a few seconds of audio with `mms_fa` (small and
  bundled with torchaudio) would catch window and frame-rate mismatches that
  the synthetic tests can't.
