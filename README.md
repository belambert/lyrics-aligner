# Lyrics Aligner

Experiments with lyrics-to-audio forced alignment, evaluated on
[LRC-Bench Audio](https://huggingface.co/datasets/blambert/lrc-bench-audio): 55
recordings with line-level timings checked by ear.

## Setup

    uv sync

The dataset isn't public, so you need a Hugging Face token with access to it, in
`HF_TOKEN` or from `hf auth login`. It's downloaded (about 1.1GB) on first use.

## Usage

### Isolating Vocals

Separate the vocals from every recording, or just the tracks you name:

    uv run lyrics-aligner separate htdemucs
    uv run lyrics-aligner separate htdemucs_ft 3zOYmiNOuyDL0ClxJcEJ0T

Tracks that are already done are skipped; `--force` redoes them. It runs on the GPU
when there is one (CUDA or Apple's MPS), or pick one with `--device`. Output is
deterministic, so stems can always be remade instead of shared.

| Method        | Model                                              | Per track, M4 Pro (MPS) |
|---------------|----------------------------------------------------|-------------------------|
| `htdemucs`    | Hybrid Transformer Demucs                          | ~7s                     |
| `htdemucs_ft` | One fine-tuned copy per stem; only vocals' is run  | ~7s                     |

### Playing

Play tracks with their reference lyrics highlighted in time:

    uv run lyrics-aligner play

This opens a local player in your browser. Pick a track from the list, click a line
to jump to it, and use the keyboard to get around: space plays and pauses, ←/→ skip
5s, and ↑/↓ go to the previous or next line. Lowering the speed helps when checking
timings closely. Switch between the original and any separated vocals with the
buttons above the lyrics, or `s`; playback carries on from the same point.

The recordings are copyrighted and for private research use, so the player only
listens on `127.0.0.1`.

### Audio Files

Every version of a track's audio is a *source*, stored as
`.cache/lrc-bench/<source>/<track id>.flac`. The original recordings (48kHz) are
extracted from the dataset the first time they're needed, and each separation
method writes its vocals (stereo, at the model's rate, 44.1kHz for Demucs) under its
own name. In code:

```python
from lyrics_aligner.dataset import Dataset

ds = Dataset()
for id, track in ds.tracks.items():
    path = ds.audio_path(id, "htdemucs")  # or "original"
    ...  # track.lines holds the reference timings
```

## Development

    uv run pytest
    uv run mypy src tests
    uv run black src tests && uv run isort src tests
