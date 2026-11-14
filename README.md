# Lyrics Aligner

Experiments with lyrics-to-audio forced alignment, evaluated on
[LRC-Bench Audio](https://huggingface.co/datasets/blambert/lrc-bench-audio): 55
recordings with line-level timings checked by ear.

## Setup

    uv sync

The dataset isn't public, so you need a Hugging Face token with access to it, in
`HF_TOKEN` or from `hf auth login`. It's downloaded (about 1.1GB) on first use.

## Usage

Play tracks with their reference lyrics highlighted in time:

    uv run lyrics-aligner play

This opens a local player in your browser. Pick a track from the list, click a line
to jump to it, and use the keyboard to get around: space plays and pauses, ←/→ skip
5s, and ↑/↓ go to the previous or next line. Lowering the speed helps when checking
timings closely.

Each track's audio is extracted from the dataset to `.cache/lrc-bench-audio/` the
first time it's played. The recordings are copyrighted and for private research use,
so the player only listens on `127.0.0.1`.

## Development

    uv run pytest
    uv run mypy src tests
    uv run black src tests && uv run isort src tests
