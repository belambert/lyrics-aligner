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

## Aligning

Time every track's lyric lines against a source with the MMS forced aligner
(`torchaudio.pipelines.MMS_FA`), and score the result:

    uv run lyrics-aligner align --source htdemucs

Each line's letters (lowercased, accents stripped, so a-z and apostrophes only) are
force-aligned to the model's per-frame letter probabilities; a line runs from its
first letter to its last. Lines with no letters, like `...`, are left untimed. It
runs on the GPU when there is one, and takes about 2 minutes for the whole dataset
on an M4 Pro.

The timings are saved to `alignments/<aligner>-<source>.json` (times only, no
lyrics), replacing any earlier run with the same name.

### Score

The benchmark's metric: for each line, *d* = predicted start − reference start.

- **In window** (the main number): the share of all reference lines with
  −0.1s ≤ *d* ≤ +0.5s. Untimed lines count as misses. The window is lopsided
  because the reference times are display times, which sit slightly ahead of the
  singing.
- **Predicted:** the share of lines that were timed at all.
- **Median and mean |*d*|:** over timed lines.

## Playing

Play tracks with their reference lyrics highlighted in time:

    uv run lyrics-aligner play

This opens a local player in your browser. Pick a track from the list, click a line
to jump to it, and use the keyboard to get around: space plays and pauses, ←/→ skip
5s, and ↑/↓ go to the previous or next line. Lowering the speed helps when checking
timings closely. Switch between sources with the buttons above the lyrics, or `s`;
playback carries on from the same point. The first time you pick a source, its
dataset downloads, so it takes a while to start.

To check an alignment, pick it from the timing menu (or press `t`). The highlight
then follows its timings instead of the reference, and each line shows its error
*d*, green inside the scoring window and red outside it. New runs appear when you
open a track, without restarting the player.

The recordings are copyrighted and for private research use, so the player only
listens on `127.0.0.1`.

## Development

    uv run pytest
    uv run mypy src tests
    uv run black src tests && uv run isort src tests
