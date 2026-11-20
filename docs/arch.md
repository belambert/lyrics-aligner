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

The package's modules:

| Module          | Role                                                         |
|-----------------|--------------------------------------------------------------|
| `cli.py`        | Typer app with the `align` and `inspect` commands.           |
| `dataset.py`    | Track metadata, lazy dataset download, audio extraction.     |
| `models.py`     | CTC models, emission caching, text normalization, audio.     |
| `viterbi.py`    | Token sequence, Viterbi search, frame spans; no audio.       |
| `alignments.py` | Naming, saving, loading and scoring alignment runs.          |
| `config.py`     | `AlignConfig` and the `Star` placement enum; no torch.       |
| `files.py`      | Atomic file writes, so readers never see a partial file.     |
| `inspect.py`    | Stdlib HTTP server for the inspect API and audio streaming.  |
| `inspect.html`  | Single-page player UI in vanilla JS.                         |

## Components

Two views: which modules import which, and where data comes from and goes.

### Module Dependencies

```mermaid
flowchart TD
    cli["cli.py<br/>Typer app: align, inspect"]
    inspect["inspect.py<br/>HTTP server + inspect.html"]
    models["models.py<br/>Ctc models"]
    viterbi["viterbi.py<br/>align, viterbi"]
    runs["alignments.py<br/>run_name, save, load_all, score"]
    dataset["dataset.py<br/>tracks, audio_path, Track, Line"]
    files["files.py<br/>atomic_write"]
    config["config.py<br/>AlignConfig, Star"]

    cli --> inspect
    cli -. "align only" .-> models
    cli --> runs
    cli --> dataset
    inspect --> runs
    inspect --> dataset
    models --> viterbi
    models --> runs
    runs --> dataset
    dataset & models & runs --> files
    cli & viterbi & runs --> config
```

Imports point one way, with no cycles. `viterbi` depends only on torch and `config`, and
`models` uses `alignments` only for the `Span` type. `dataset`, `models` and
`alignments` write their files through `files.atomic_write`, which writes a
hidden temporary file of its own and renames it, so concurrent readers (other
Slurm jobs, the inspect server) never see a partial one and concurrent writers
never share a temporary file. The CLI imports `models`, and with it torch,
torchaudio and transformers, only inside `align` (the dotted arrow), so
`inspect` and `--help` never pay for them.

### Data Flow

```mermaid
flowchart LR
    subgraph remote["Downloaded"]
        hfdata[("Hugging Face datasets<br/>lrc-bench-audio, -vocals-htdemucs, -vocals-htdemucs-ft")]
        hfmodels[("Hugging Face models<br/>w2v-bert-2.0-music-lyrics-ctc, sylla-600m-v1")]
        pt[("PyTorch<br/>MMS_FA")]
    end

    subgraph cache[".cache/lrc-bench/"]
        audio[("#lt;audio version#gt;/#lt;id#gt;.flac")]
        emis[("emissions/#lt;model#gt;/#lt;audio version#gt;/#lt;id#gt;.pt")]
    end

    json[("alignments/*.json<br/>(in git)")]
    browser(["browser"])

    hfdata -- datasets --> dataset -- extracts --> audio
    audio --> models
    hfmodels & pt -- weights --> models
    models <-- cached --> emis
    models -- emissions, tokens --> viterbi -- frame spans --> models
    models -- line spans --> cli -- save --> json
    json -- load_all --> inspect
    audio -- streamed --> inspect -- HTTP --> browser
```

`dataset.audio_path` decides where extracted audio goes, and `Ctc.cache_path`
where a model's emissions go; `Ctc.cached_emissions` reads and writes the
emissions file it is given. Model weights are cached by Hugging Face and torch under `~/.cache`.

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
        runs_dir: Path
        do_GET()
    }

    Track "1" *-- "*" Line
    Score ..> Track : scored against
```

`Track` and `Line` are in `dataset.py`, `Score` in `alignments.py`, and
`Handler` in `inspect.py`. `dataset.py` has no class of its own: `tracks()` loads
the metadata, `audio_path(id, audio_version)` extracts audio, and `hf(audio_version)` and
`rows(audio_version)` load each audio version's dataset and index it by track. All but
`audio_path` are memoized with `functools.cache`, so each dataset is loaded once
per process. Two threads loading the same one at once both load it, which only
wastes time, since `datasets` caches on disk.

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
        config: AlignConfig
        model: nn.Module
        align(emissions, lines) list~Span | None~
        cache_path(audio_version, id) Path
        cached_emissions(path, cache) Tensor
        emissions(wav) Tensor
        load() nn.Module*
        logits(wav) Tensor*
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
the call into `viterbi.align` (`align`). Labels are `cached_property`s, so a subclass
downloads its vocabulary only when it first splits a line. `MODELS` maps each
subclass's `name` to the class; the CLI keeps a parallel hard-coded list so it
can build its enum without importing torch, and a test checks the two agree.

## Workflows

### Aligning Against Audio

`lyrics-aligner align --model sylla --audio-version htdemucs --star words`

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant C as cli.align
    participant D as dataset
    participant M as Ctc subclass
    participant A as viterbi
    participant R as alignments

    U->>C: align --model --audio-version [--star --star-cost] [--limit --no-save]
    C->>D: tracks()
    D->>D: load_dataset(original), read metadata
    C->>M: MODELS[name](device, AlignConfig(star, star_cost))
    loop each track (first N with --limit)
        C->>D: audio_path(id, audio_version)
        D-->>C: .flac (extracted on first use)
        C->>M: cached_emissions(path, cache_path(audio_version, id))
        alt emissions cached
            M->>M: torch.load(cache)
        else
            M->>M: load audio, 16kHz mono
            M->>M: emissions(): 30s windows + 2s context, log_softmax
            M->>M: save half precision, atomically
        end
        M-->>C: half-precision emissions
    end
    loop each track
        C->>M: align(emissions, line texts)
        M->>M: words() per line
        M->>A: align(emissions, words, sep, config)
        A-->>M: list[FrameSpan | None]
        M-->>C: list[Span | None] (frames to seconds)
    end
    opt unless --no-save
        C->>R: save(name, timings, **meta)
    end
    C->>R: score(tracks, timings)
    C-->>U: print Score
```

The run has two phases: every track's emissions first, then every track's search.
Emissions are held in half precision between them, about 1GB for the dataset with
`w2v_bert`. The model is a `cached_property`, so when every track's emissions are
cached it is never loaded and a sweep over `--star-cost` takes seconds.

### Inside `viterbi.align`

`align` turns the lines into one flat token sequence (`token_sequence`), runs
Viterbi, then maps frames back to lines (`line_spans`). Spans stay in frames,
so `viterbi` knows nothing about audio; `Ctc.align` turns them into seconds.
With `sep` (w2v_bert and Sylla) and `--star words`, two lines
`["hi"]` and `["yo", "yo"]` become:

```text
 |  *  h i  |  *  y o  |  *  y o  |  *
 ── ─  ─ ─  ── ─  ─ ─  ── ─  ─ ─  ── ─
 -1 -1 0 0  -1 -1 1 1  -1 -1 1 1  -1 -1   <- owner (line index, or NO_LINE)
```

`*` is the garbage column appended to the emissions with a constant
log-probability of `-star_cost`. It is marked optional, so Viterbi may skip it. A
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
    participant D as dataset
    participant R as alignments

    B->>H: GET /
    H-->>B: inspect.html
    B->>H: GET /api/tracks
    H-->>B: id, title, artists, duration for every track
    B->>H: GET /api/tracks/{id}
    H->>R: load_all(alignments/)
    H-->>B: track lines + audio versions + this track's runs
    B->>H: GET /audio/{audio version}/{id}.flac (Range)
    H->>D: audio_path(id, audio_version)
    Note over D: first use of any audio version downloads<br/>its whole dataset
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
for the same model and audio version share the emissions cache, which is written
atomically.

## Storage Layout

```text
.cache/lrc-bench/                     # gitignored
├── original/<track id>.flac          # extracted from the dataset on first use
├── htdemucs/<track id>.flac
├── htdemucs_ft/<track id>.flac
└── emissions/<model>/<audio version>/<track id>.pt   # fp16 log-probs, ~18MB each
alignments/                           # committed
└── <model>[-star<C>[-words]]-<audio version>.json
~/.cache/huggingface/                 # datasets (parquet and Arrow), w2v-BERT and Sylla weights
~/.cache/torch/hub/                   # MMS_FA weights
```

A run file holds the run's settings, a `created` timestamp and `tracks`, one
track per line for readable diffs, with no lyrics.

## Testing and CI

| Test file             | Covers                                                               |
|-----------------------|----------------------------------------------------------------------|
| `test_dataset.py`     | Metadata loading, audio extraction, lazy per-audio download.         |
| `test_models.py`      | Text normalization, the model list, emission cache.                  |
| `test_viterbi.py`     | `align`, Viterbi ties and skips, allowed steps.                      |
| `test_alignments.py`  | Scoring, run names and the save/load round trip.                     |
| `test_files.py`       | Atomic writes, concurrent writers, and cleanup when a write fails.   |
| `test_inspect.py`     | Range parsing, JSON API, ranged audio, 404s, against a live server.  |

Tests use a synthetic two-track in-memory dataset. An autouse fixture in
`tests/conftest.py` patches `dataset.load`, `AUDIO_VERSIONS` and `CACHE` and clears the
memoized loaders, so tests never touch the network, a real model, or each
other's data.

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
  `<model>/<audio version>/<id>.pt`, so changing the windowing, the model revision or
  the frame rate silently reuses stale emissions; the README asks you to delete
  the folder by hand. Including a short hash of `(repo, revision, WINDOW,
  CONTEXT, SR)` in the path, or storing it alongside and checking on load,
  would make this safe.
- **Pin model revisions.** `W2vBert` and `Sylla` load `repo` at its latest
  revision, so results in the README can drift if upstream changes. Passing a
  `revision=` commit hash to `from_pretrained` and `hf_hub_download` would fix
  them, and would also feed the cache key above.
- **Record more in run files.** Runs store model, audio version and star settings,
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
- **Overlap model and search.** The search phase could start on tracks whose
  emissions are ready while the GPU computes the rest, using a single worker
  thread. This matters more if the search grows, for example with word-level
  stars on long songs, since `viterbi` steps through frames in a Python loop.

### Structure

- **Register models without importing torch.** The CLI's hard-coded model
  list duplicates `MODELS`. Moving names and class paths into a light
  `registry.py`, with classes imported on demand, removes the
  duplication and the guarding test.

### Tooling

- **Add an end-to-end smoke test.** No test exercises a real model. A tiny
  slow-marked test that aligns a few seconds of audio with `mms_fa` (small and
  bundled with torchaudio) would catch window and frame-rate mismatches that
  the synthetic tests can't.
