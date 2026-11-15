# Architecture

The package has two layers. The core, `lyrics_aligner.align`, times lyric lines in
any audio. The benchmark tooling, `lyrics_aligner.bench`, runs the core on
LRC-Bench Audio, scores the results and plays them back. Imports only go one way,
from `bench` to the core, so library users never need the benchmark's dependencies.

## Code organization

```mermaid
flowchart TB
  subgraph core["lyrics_aligner (core: torch, torchaudio, soundfile, transformers, huggingface-hub)"]
    align["align.py<br/>Ctc · MmsFa · W2vBert · Sylla<br/>align() · load() · pick_device()"]
  end
  subgraph bench["lyrics_aligner.bench (extra: pyarrow, typer)"]
    cli["cli.py<br/>align · play commands"]
    dataset["dataset.py<br/>Dataset · Track · Line"]
    runs["runs.py<br/>save · load_all · score"]
    player["player.py + player.html<br/>local web player"]
  end
  cli --> dataset
  cli --> runs
  cli --> player
  cli -. lazy import .-> align
  player --> dataset
  player --> runs
  runs --> dataset
  runs -. type only .-> align
```

## Aligning a line of lyrics

`Ctc.__call__` is the whole public workflow: give it audio and lines, get back a
`(start, end)` in seconds for each line, or `None` for a line with no letters.

```mermaid
flowchart LR
  audio["audio file<br/>or waveform"] --> load["load()<br/>mono, 16 kHz"]
  load --> emis["emissions()<br/>30s windows + 2s context<br/>→ log-probs per 20ms frame"]
  cache[("emissions cache<br/>.pt, half precision")] <-.-> emis
  lines["lyric lines"] --> words["words()<br/>normalize → token ids"]
  emis --> fa["align()<br/>CTC forced alignment<br/>+ optional | separator, star token"]
  words --> fa
  fa --> spans["per-line (start, end) | None"]
```

## Benchmark run (`lyrics-aligner align`)

```mermaid
sequenceDiagram
  participant CLI as cli.align
  participant DS as Dataset
  participant HF as Hugging Face
  participant M as Ctc aligner
  participant R as runs
  CLI->>DS: Dataset() — reads track metadata
  DS->>HF: download original shards (first run)
  loop each track
    CLI->>DS: audio_path(id, source)
    DS->>HF: download source shards (first use)
    DS-->>CLI: .cache/lrc-bench/{source}/{id}.flac
    CLI->>M: model(path, lines, cache)
    M-->>CLI: spans
  end
  CLI->>R: save(name, timings) → alignments/{name}.json
  CLI->>R: score(tracks, timings) → Score
```

## Playback (`lyrics-aligner play`)

```mermaid
flowchart LR
  browser["player.html<br/>in the browser"] -->|GET /api/tracks, /api/tracks/:id| handler["player.Handler<br/>127.0.0.1 only"]
  browser -->|GET /audio/:source/:id.flac<br/>Range requests| handler
  handler --> dataset["Dataset<br/>tracks + audio_path"]
  handler --> runs["runs.load_all<br/>alignments/*.json, reread per request"]
```
