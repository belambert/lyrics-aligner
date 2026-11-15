# Lyrics Aligner

Experiments with lyrics-to-audio forced alignment, evaluated on
[LRC-Bench Audio](https://huggingface.co/datasets/blambert/lrc-bench-audio): 55
recordings with line-level timings checked by ear.

The aligners can also be used as a library in other projects; see
[Use as a Library](#use-as-a-library). [docs/architecture.md](docs/architecture.md)
describes how the code is organized.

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
`src/lyrics_aligner/bench/dataset.py`.

Each track's audio is extracted to `.cache/lrc-bench/<source>/<track id>.flac` on
first use, and read from there afterwards. In code:

```python
from lyrics_aligner.bench.dataset import Dataset

ds = Dataset()
for id, track in ds.tracks.items():
    path = ds.audio_path(id, "htdemucs")  # or "original"
    ...  # track.lines holds the reference timings
```

## Aligning

Time every track's lyric lines against a source with one of the aligners, and score
the result:

    uv run lyrics-aligner align --aligner mms_fa --source htdemucs

Each is a CTC letter model: a line's letters are force-aligned to the model's
per-frame letter probabilities, and the line runs from its first letter to its last.
Lines with no letters, like `...`, are left untimed.

| Aligner    | Model                                             | Trained on                        | Letters                      |
|------------|---------------------------------------------------|-----------------------------------|------------------------------|
| `mms_fa`   | [MMS_FA][mms] (torchaudio)                        | Speech                            | a-z and `'`, accents removed |
| `w2v_bert` | [w2v-bert-2.0-music-lyrics-ctc][w2v] (MIT)        | Full music mixes                  | Accented letters kept        |
| `sylla`    | [sylla-600m-v1][sylla] (GPL-3.0), lead-vocal head | Songs with human syllable timings | Accented letters kept        |

[mms]: https://docs.pytorch.org/audio/main/generated/torchaudio.pipelines.MMS_FA.html
[w2v]: https://huggingface.co/mrfakename/w2v-bert-2.0-music-lyrics-ctc
[sylla]: https://huggingface.co/radiant-lyrics/sylla-600m-v1

`w2v_bert` and `sylla` also align the model's word separator `|` between words and
at both ends, which the model was trained to use for vocals that aren't lyrics.

`--star C` adds a garbage token between lines and at both ends, which can match
any frame at a cost of `C` (in negative log-probability), so backing vocals like
"do-do-do" don't have to be pinned to lyric letters. It works with any aligner.

`--limit N` aligns only the first `N` tracks and scores them without saving, for
quick checks. On an M4 Pro, `mms_fa` takes about 2 minutes for the whole dataset
and the others about 5.

Each track's per-frame log-probabilities are cached in half precision under
`.cache/lrc-bench/emissions/<aligner>/<source>/`, about 18MB a track for `w2v_bert`
and `sylla`. Later runs with the same aligner and source, like a sweep over `--star`,
reuse them, skip loading the model, and take seconds. Pass `--no-cache` to ignore
the cache, or delete that folder after changing how emissions are computed.

The timings are saved to `alignments/<aligner>[-star<C>]-<source>.json` (times only,
no lyrics), replacing any earlier run with the same name.

### On a Slurm GPU Machine

`scripts/align.sbatch` runs one alignment through Slurm, passing its arguments on:

    mkdir -p logs
    sbatch scripts/align.sbatch --aligner sylla --source original

### Score

For each line, |*d*| is how far the predicted start is from the reference start, early
or late.

- **Within 0.2s, 0.5s, 1s and 5s:** the share of all reference lines with |*d*|
  under each threshold. Untimed lines never count as within.
- **Predicted:** the share of lines that were timed at all.
- **Median and mean |*d*|:** over timed lines.

### Results

| Run                    | Within 0.2s | 0.5s  | 1s    | 5s    | Median \|d\| | Mean \|d\| |
|------------------------|-------------|-------|-------|-------|--------------|------------|
| `sylla-original`       | 71.5%       | 90.0% | 94.9% | 98.8% | 0.12s        | 0.44s      |
| `sylla-htdemucs_ft`    | 71.0%       | 89.7% | 95.0% | 98.8% | 0.13s        | 0.44s      |
| `sylla-htdemucs`       | 70.3%       | 89.6% | 94.9% | 98.8% | 0.13s        | 0.46s      |
| `w2v_bert-htdemucs`    | 61.4%       | 88.8% | 96.0% | 98.6% | 0.15s        | 0.48s      |
| `w2v_bert-htdemucs_ft` | 61.4%       | 88.8% | 95.7% | 98.6% | 0.15s        | 0.50s      |
| `w2v_bert-original`    | 61.1%       | 88.7% | 95.9% | 98.6% | 0.15s        | 0.45s      |
| `mms_fa-htdemucs`      | 56.8%       | 80.8% | 88.0% | 94.4% | 0.16s        | 1.13s      |
| `mms_fa-htdemucs_ft`   | 56.5%       | 80.6% | 87.9% | 94.6% | 0.16s        | 1.14s      |
| `mms_fa-original`      | 55.1%       | 78.7% | 86.5% | 93.2% | 0.17s        | 1.52s      |

The singing-trained models lead, and Sylla is most precise. Vocal separation helps
only MMS_FA. A star token with a cost of 2 or 5 moved every score by under half a
point, and a cost of 0.5 cost Sylla about 3 points within 0.2s.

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
*d*, green within 0.2s of the reference and red otherwise. New runs appear when you
open a track, without restarting the player.

The recordings are copyrighted and for private research use, so the player only
listens on `127.0.0.1`.

## Use as a Library

The aligners are in `lyrics_aligner.align` and don't need the benchmark's
dependencies. Install from git without extras:

    uv add git+https://github.com/belambert/lyrics-aligner

```python
from pathlib import Path

from lyrics_aligner.align import Sylla, pick_device  # or MmsFa, W2vBert

aligner = Sylla(pick_device())
spans = aligner(Path("song.flac"), ["First line", "Second line", "..."])
# [(start, end), (start, end), None], in seconds
```

`audio` can also be a mono waveform tensor at 16kHz. Lines with no letters are left
as `None`. Pass `cache=Path(...)` to save the model's emissions and reuse them on
the next call. The benchmark tooling (`lyrics_aligner.bench`) needs the `bench`
extra: `lyrics-aligner[bench]`.

## Development

    uv run pytest
    uv run mypy src tests
    uv run black src tests && uv run isort src tests
