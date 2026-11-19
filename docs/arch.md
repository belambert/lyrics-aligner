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
   custom Viterbi search, then save and score the line timings. `score` rescores
   every saved run into the README's results table.
3. **Play** tracks in a local web player that highlights lyrics in time, against
   either the reference or any saved alignment run.

The whole package is about 800 lines of Python plus a 250-line HTML page:

| Module          | Lines | Role                                                         |
|-----------------|-------|--------------------------------------------------------------|
| `cli.py`        | 123   | Typer app with the `align`, `score` and `inspect` commands.  |
| `dataset.py`    | 110   | Track metadata, lazy dataset download, audio extraction.     |
| `align.py`      | 311   | CTC models, emission caching, token graph, Viterbi search.   |
| `alignments.py` | 105   | Saving, loading and scoring runs; the results table.         |
| `player.py`     | 134   | Stdlib HTTP server for the player API and audio streaming.   |
| `player.html`   | 252   | Single-page player UI in vanilla JS.                         |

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
        align["align.py<br/>Ctc models, align, viterbi"]
        runs["alignments.py<br/>save, load_all, score, table"]
        player["player.py<br/>HTTP server"]
        html["player.html<br/>browser UI"]
    end

    subgraph disk["Local disk"]
        audio[(".cache/lrc-bench/#lt;source#gt;/*.flac")]
        emis[(".cache/lrc-bench/emissions/#lt;aligner#gt;/#lt;source#gt;/*.pt")]
        json[("alignments/*.json<br/>(in git)")]
    end

    cli -- align --> dataset
    cli -- align --> align
    cli -- align --> runs
    cli -- score --> dataset & runs
    cli -- inspect --> player
    player --> dataset
    player --> runs
    player -- serves --> html

    dataset -- snapshot_download --> dsO & dsH & dsF
    dataset -- extracts --> audio
    align -- reads --> audio
    align -- loads --> mMMS & mW2V & mSyl
    align <-- reads/writes --> emis
    runs <-- reads/writes --> json
```

Dependencies between modules point one way: `cli` and `player` sit on top,
`align` depends only on `alignments.Span`, and `alignments` depends only on
`dataset.Track`. Torch, torchaudio and transformers are imported lazily, so
`score`, `inspect` and `--help` never pay for them.

## Classes and Types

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
    class Ctc {
        <<abstract>>
        name: str
        labels: dict~str, int~
        sep: int | None
        device: str
        star: float | None
        star_words: bool
        model: nn.Module
        __call__(path, lines, cache) list~Span | None~
        emissions(wav) Tensor
        load() nn.Module*
        logits(wav) Tensor*
        words(line) Words*
    }
    class MmsFa {
        name = "mms_fa"
    }
    class W2vBert {
        name = "w2v_bert"
        repo: str
        features: FeatureExtractor
    }
    class Sylla {
        name = "sylla"
        repo: str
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
    Ctc <|-- MmsFa
    Ctc <|-- W2vBert
    W2vBert <|-- Sylla
    Handler --> Dataset
    Score ..> Track : scored against
```

Key aliases:

| Alias     | Definition                       | Meaning                                           |
|-----------|----------------------------------|---------------------------------------------------|
| `Span`    | `tuple[float, float]`            | A line's start and end in seconds.                |
| `Timings` | `Mapping[str, list[Span\|None]]` | Track id to each line's span, or None if untimed. |
| `Words`   | `list[list[int]]`                | A line's words, each as model token ids.          |

`Ctc` is a template-method base class. Subclasses supply three hooks (`load`,
`logits`, `words`) and the base class handles windowed inference, the emission
cache and the call into `align`. `ALIGNERS` maps each subclass's `name` to the
class; the CLI keeps a parallel hard-coded list so it can build its enum
without importing torch, and a test checks the two agree.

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
    participant A as align / viterbi
    participant R as alignments

    U->>C: align --aligner --source [--star] [--limit]
    C->>D: Dataset()
    D->>D: download original parquet, read metadata
    C->>M: ALIGNERS[name](device, star, star_words)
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
        M->>A: align(emis, words, sep, star, star_words)
        A-->>C: list[Span | None]
    end
    opt no --limit
        C->>R: save(name, timings, **meta)
    end
    C->>R: score(tracks, timings)
    C-->>U: print Score
```

The model is a `cached_property`, so when every track's emissions are cached it
is never loaded and a sweep over `--star` takes seconds.

### Scoring Saved Runs

`lyrics-aligner score [--dir alignments]`

`Dataset()` reads the reference lines from the original parquet, with no audio
extracted. Each run from `load_all` is scored with `score`, and `table` formats
the results as the README's Markdown table: best within 0.2s first, ties broken
by each looser threshold, then lower mean error, then name. Paste it over the
README's Results table after adding a run or changing a metric.

### Inside `align`

`align` turns each line into a flat token sequence, runs Viterbi, then maps
frames back to lines. With `sep` (w2v_bert and Sylla) and `--star 1
--star-words`, two lines `["hi"]` and `["yo", "yo"]` become:

```text
 |  *  h i  |  *  y o  |  *  y o  |  *
 ── ─  ─ ─  ── ─  ─ ─  ── ─  ─ ─  ── ─
 -1 -1 0 0  -1 -1 1 1  -1 -1 1 1  -1 -1   <- owner (line index, or -1)
```

`*` is the garbage column appended to the emissions with a constant
log-probability of `-star`. It is marked optional, so Viterbi may skip it. A
line's span runs from the first frame on one of its letters to the end of the
last.

The CTC state graph interleaves blanks with tokens (token `k` is state
`2k+1`). `moves` precomputes which states may be entered by a step of 0 to 4
states:

```mermaid
flowchart LR
    b0((blank)) --> t0["tok k-1"] --> b1((blank)) --> t1["* (optional)"] --> b2((blank)) --> t2["tok k+1"]
    t0 -. "+2 skip blank<br/>(tokens differ)" .-> t1
    b1 -. "+2 skip *" .-> b2
    t0 -. "+3" .-> b2
    b1 -. "+3" .-> t2
    t0 -. "+4 skip blank, *, blank<br/>(tokens differ)" .-> t2
```

`viterbi` then runs one vectorized step per frame in float64, storing an `int8`
back-pointer per state, and picks the best of the allowed end states. Unlike
`torchaudio.functional.forced_align`, it breaks ties correctly and supports
optional tokens.

### Inspecting

`lyrics-aligner inspect`

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser (player.html)
    participant H as Handler
    participant D as Dataset
    participant R as alignments

    B->>H: GET /
    H-->>B: player.html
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
| `test_align.py`       | Text normalization, `align`, Viterbi ties and skips, emission cache. |
| `test_alignments.py`  | Scoring, the results table and the save/load round trip.             |
| `test_cli.py`         | `score` against saved runs, without torch or audio.                  |
| `test_player.py`      | Range parsing, JSON API, ranged audio, 404s, against a live server.  |

Tests use a synthetic two-track parquet dataset (`tests/conftest.py`) injected
through `Dataset`'s `download` parameter, so they never touch the network or a
real model. CI runs black and isort (`lint.yml`) and pytest (`test.yml`) on
pushes to `main` and on PRs.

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
- **Fix the stale package docstring.** `__init__.py` still says "Align lyrics
  to Spotify tracks and publish the synced lyrics to LRCLIB", from before the
  restart.

### Evaluation

- **Score line ends and per-track breakdowns.** Only start errors are scored.
  End error and a per-track table, sorted by worst miss, would show where the
  remaining 1 to 5 second misses come from.
- **Keep word timings.** `align` already knows every letter's frames, so it can
  return word spans at almost no cost. That enables word-level evaluation later
  and word highlighting in the player.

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

### Structure

- **Separate the emission cache from `Ctc.__call__`.** Caching, model
  inference and alignment are fused in one method. A small `EmissionCache`
  (path, load, atomic save) shared with `Dataset.audio_path`, which uses the
  same write-then-rename pattern, would make each piece testable on its own.
- **Register aligners without importing torch.** The CLI's hard-coded aligner
  list duplicates `ALIGNERS`. Moving names and class paths into a light
  `aligners.py` registry, with classes imported on demand, removes the
  duplication and the guarding test.
- **Make alignment settings a value.** `star` and `star_words` are threaded
  through the constructor, `align`, the run name and the run metadata
  separately. A frozen `AlignConfig` dataclass with a `name` property would
  give one place to add options such as word timings or a per-model star cost.
- **Split `align.py`.** At 311 lines it mixes models, text normalization and
  the search. `models.py` and `viterbi.py` would match how the code changes,
  since new models and search changes rarely touch each other.

### Tooling

- **Use CPU torch in CI.** `pyproject.toml` maps Linux to the CUDA 13 wheel
  index, so the Ubuntu runner downloads several GB of CUDA torch it can't use.
  Setting `UV_INDEX` or a CI-specific override to the CPU index would make CI
  much faster.
- **Run mypy in CI.** The README lists `uv run mypy src tests` but no workflow
  runs it.
- **Pin linters to the dev group.** `lint.yml` runs `uvx black` and `uvx
  isort`, which take the latest releases rather than the versions in the dev
  group, so a new black release can fail CI on unchanged code. `uv run black`
  would use the pinned ones.
- **Add an end-to-end smoke test.** No test exercises a real model. A tiny
  slow-marked test that aligns a few seconds of audio with `mms_fa` (small and
  bundled with torchaudio) would catch window and frame-rate mismatches that
  the synthetic tests can't.
