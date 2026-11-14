# Lyrics Aligner

Experiments with lyrics-to-audio forced alignment, evaluated on
[LRC-Bench Audio](https://huggingface.co/datasets/blambert/lrc-bench-audio): 55
recordings with line-level timings checked by ear.

## Setup

    uv sync

The datasets aren't public, so you need a Hugging Face token with access to them, in
`HF_TOKEN` or from `hf auth login`.

## Audio Sources

Every source has the same tracks and reference lines, with different audio. Each is a
separate Hugging Face dataset, downloaded the first time its audio is needed:

| Source        | Dataset                                                                                               | Audio                    | Size  |
|---------------|-------------------------------------------------------------------------------------------------------|--------------------------|-------|
| `original`    | [lrc-bench-audio](https://huggingface.co/datasets/blambert/lrc-bench-audio)                           | Full recording           | 1.1GB |
| `htdemucs`    | [lrc-bench-vocals-htdemucs](https://huggingface.co/datasets/blambert/lrc-bench-vocals-htdemucs)       | Demucs vocals            | 785MB |
| `htdemucs_ft` | [lrc-bench-vocals-htdemucs-ft](https://huggingface.co/datasets/blambert/lrc-bench-vocals-htdemucs-ft) | Fine-tuned Demucs vocals | 773MB |

To add a source, upload a dataset with the same columns and add it to `SOURCES` in
`src/lyrics_aligner/dataset.py`.

Each track's audio is extracted to `.cache/lrc-bench/<source>/<track id>.flac` on
first use, and read from there afterwards. In code:

```python
from lyrics_aligner.dataset import Dataset

ds = Dataset()
for id, track in ds.tracks.items():
    path = ds.audio_path(id, "htdemucs")  # or "original"
    ...  # track.lines holds the reference timings
```

## Playing

Play tracks with their reference lyrics highlighted in time:

    uv run lyrics-aligner play

This opens a local player in your browser. Pick a track from the list, click a line
to jump to it, and use the keyboard to get around: space plays and pauses, ←/→ skip
5s, and ↑/↓ go to the previous or next line. Lowering the speed helps when checking
timings closely. Switch between sources with the buttons above the lyrics, or `s`;
playback carries on from the same point. The first time you pick a source, its
dataset downloads, so it takes a while to start.

The recordings are copyrighted and for private research use, so the player only
listens on `127.0.0.1`.

## Development

    uv run pytest
    uv run mypy src tests
    uv run black src tests && uv run isort src tests
