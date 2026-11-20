# Lyrics Aligner

Experiments with lyrics-to-audio forced alignment, evaluated on
[LRC-Bench Audio](https://huggingface.co/datasets/blambert/lrc-bench-audio): 55
recordings with line-level timings checked by ear.

## Setup

    uv sync

The datasets aren't public, so you need a Hugging Face token with access to them, in
`HF_TOKEN` or from `hf auth login`.

## Audio Versions

Every audio version has the same tracks and reference lines. Each is a separate
Hugging Face dataset, downloaded the first time it's needed:

| Audio version | Dataset                                                                                               | Contents                 | Size  |
|---------------|-------------------------------------------------------------------------------------------------------|--------------------------|-------|
| `original`    | [lrc-bench-audio](https://huggingface.co/datasets/blambert/lrc-bench-audio)                           | Full recording           | 1.1GB |
| `htdemucs`    | [lrc-bench-vocals-htdemucs](https://huggingface.co/datasets/blambert/lrc-bench-vocals-htdemucs)       | Demucs vocals            | 785MB |
| `htdemucs_ft` | [lrc-bench-vocals-htdemucs-ft](https://huggingface.co/datasets/blambert/lrc-bench-vocals-htdemucs-ft) | Fine-tuned Demucs vocals | 773MB |

To add an audio version, upload a dataset with the same columns and add it to
`AUDIO_VERSIONS` in `src/lyrics_aligner/dataset.py`.

They're loaded with Hugging Face `datasets`, which keeps the download and an Arrow
copy of it under `~/.cache/huggingface/`, so expect about twice the sizes above.
`dataset.load` returns the dataset with each row's audio left as FLAC bytes. In code:

```python
from lyrics_aligner import dataset
from lyrics_aligner.dataset import Track

for row in dataset.load("htdemucs"):  # or another audio version
    track = Track.from_dict(row)  # track.lines holds the reference timings
    flac = row["audio"]["bytes"]
```

## Aligning

Time every track's lyric lines against one audio version with one of the models, and
score the result:

    uv run lyrics-aligner align --model mms_fa --audio-version htdemucs

Each is a CTC letter model: a line's letters are force-aligned to the model's
per-frame letter probabilities by Viterbi search, and the line runs from its first
letter to its last. The search is our own, not torchaudio's `forced_align`, which
can return a worse path than the best when scores tie, and can't skip tokens.
Lines with no letters, like `...`, are left untimed.

| Model      | Checkpoint                                        | Trained on                        | Letters                      |
|------------|---------------------------------------------------|-----------------------------------|------------------------------|
| `mms_fa`   | [MMS_FA][mms] (torchaudio)                        | Speech                            | a-z and `'`, accents removed |
| `w2v_bert` | [w2v-bert-2.0-music-lyrics-ctc][w2v] (MIT)        | Full music mixes                  | Accented letters kept        |
| `sylla`    | [sylla-600m-v1][sylla] (GPL-3.0), lead-vocal head | Songs with human syllable timings | Accented letters kept        |

[mms]: https://docs.pytorch.org/audio/main/generated/torchaudio.pipelines.MMS_FA.html
[w2v]: https://huggingface.co/mrfakename/w2v-bert-2.0-music-lyrics-ctc
[sylla]: https://huggingface.co/radiant-lyrics/sylla-600m-v1

`w2v_bert` and `sylla` also align the model's word separator `|` between words and
at both ends, which the model was trained to use for vocals that aren't lyrics.

`--star lines` adds an optional garbage token between lines and at both ends, which
can match any frame at a cost of `--star-cost C` (in negative log-probability,
default 1), so backing vocals like "do-do-do" don't have to be pinned to lyric
letters. `--star words` puts it between every word instead. It works with any model.

`--limit N` aligns only the first `N` tracks, for quick checks. It needs
`--no-save`, which scores the run without writing it, so a partial run can't replace
the full one. On an M4 Pro, `mms_fa` takes about 2 minutes for the whole dataset
and the others about 5.

Each track's per-frame log-probabilities are cached in half precision under
`.cache/lrc-bench/emissions/<model>/<audio version>/`, about 18MB a track for `w2v_bert`
and `sylla`. Later runs with the same model and audio version, like a sweep over `--star-cost`,
reuse them, skip loading the model, and take seconds. Pass `--no-cache` to ignore
the cache, or delete that folder after changing how emissions are computed.

The timings are saved to `alignments/<model>[-star<C>[-words]]-<audio version>.json` (times only,
no lyrics), replacing any earlier run with the same name.

### On a Slurm GPU Machine

`scripts/align.sbatch` runs one alignment through Slurm, passing its arguments on:

    mkdir -p logs
    sbatch scripts/align.sbatch --model sylla --audio-version original

### Score

For each line, |*d*| is how far the predicted start is from the reference start, early
or late.

- **Within 0.2s, 0.5s, 1s and 5s:** the share of all reference lines with |*d*|
  under each threshold. Untimed lines never count as within.
- **Predicted:** the share of lines that were timed at all.
- **Median and mean |*d*|:** over timed lines.

### Results

| Run                             | Within 0.2s | 0.5s  | 1s    | 5s    | Median \|d\| | Mean \|d\| |
|---------------------------------|-------------|-------|-------|-------|--------------|------------|
| `sylla-star1-words-original`    | 71.7%       | 90.8% | 96.1% | 98.8% | 0.12s        | 0.43s      |
| `sylla-star1-words-htdemucs_ft` | 71.5%       | 90.9% | 96.3% | 99.2% | 0.13s        | 0.31s      |
| `sylla-original`                | 71.5%       | 90.0% | 94.9% | 98.8% | 0.12s        | 0.44s      |
| `sylla-star1-words-htdemucs`    | 71.2%       | 90.7% | 96.2% | 99.3% | 0.13s        | 0.33s      |
| `sylla-htdemucs_ft`             | 70.9%       | 89.6% | 94.8% | 98.8% | 0.13s        | 0.45s      |
| `sylla-htdemucs`                | 70.3%       | 89.6% | 94.9% | 98.8% | 0.13s        | 0.46s      |
| `w2v_bert-htdemucs`             | 61.4%       | 88.8% | 96.0% | 98.6% | 0.15s        | 0.48s      |
| `w2v_bert-htdemucs_ft`          | 61.4%       | 88.8% | 95.7% | 98.6% | 0.15s        | 0.50s      |
| `w2v_bert-original`             | 61.1%       | 88.7% | 95.9% | 98.6% | 0.15s        | 0.45s      |
| `mms_fa-htdemucs`               | 56.7%       | 80.8% | 88.0% | 94.4% | 0.16s        | 1.13s      |
| `mms_fa-htdemucs_ft`            | 56.5%       | 80.6% | 87.9% | 94.6% | 0.16s        | 1.14s      |
| `mms_fa-original`               | 55.1%       | 78.7% | 86.5% | 93.2% | 0.17s        | 1.52s      |

The singing-trained models lead, and Sylla is most precise. Vocal separation helps
only MMS_FA. A star between words with a cost of about 0.75 to 1 helps Sylla
slightly, mostly by cutting larger misses; costs of 0.5 or less eat real singing,
and 2 or more change little. The star does nothing for MMS_FA or w2v_bert, between
lines or between words, probably because blank already absorbs unlisted singing
for them, while Sylla holds each letter for as long as it's sung.

## Inspecting

Check timings by ear in a player that highlights each lyric line in time:

    uv run lyrics-aligner inspect

This opens a local player in your browser. Pick a track from the list, click a line
to jump to it, and use the keyboard to get around: space plays and pauses, ←/→ skip
5s, and ↑/↓ go to the previous or next line. Lowering the speed helps when checking
timings closely. Switch between audio versions with the buttons above the lyrics, or
`s`; playback carries on from the same point. It loads every audio version at
startup, so the first run downloads all three datasets and takes a while.

To check an alignment, pick it from the timing menu (or press `t`). The highlight
then follows its timings instead of the reference, and each line shows its error
*d*, green within 0.2s of the reference and red otherwise. New runs appear when you
open a track, without restarting the player.

The recordings are copyrighted and for private research use, so the player only
listens on `127.0.0.1`.

## Adding Lyrics to lrc-lyrics

`add` times the lyrics of a folder of your own songs and adds them to a local
checkout of [lrc-lyrics](https://github.com/belambert/lrc-lyrics):

    uv run lyrics-aligner add ~/Music/some-album --repo ~/src/lrc-lyrics

For each `.flac`, `.mp3`, `.ogg`, `.opus` or `.wav` file under the folder, it:

1. Reads the title, artist, album and length from the file's tags.
2. Finds the song's Spotify track id, which names the file in lrc-lyrics. It
   uses a tag holding a Spotify link or `spotify:track:` URI, as spotDL writes,
   or else searches Spotify when `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`
   are set (from an app at <https://developer.spotify.com/dashboard>), taking the
   result closest in length.
3. Looks up the plain lyrics on [LRCLIB](https://lrclib.net), matching title,
   artist and length to within a couple of seconds.
4. Aligns them to the audio, with `sylla` and `--star words` by default, the best
   setup on unseparated audio above.
5. Writes `lyrics/<spotify id>.lrc`, with `[id]`, `[ti]`, `[ar]`, `[al]`,
   `[length]` and `[re]` tags, one `[mm:ss.xx]` line per lyric line, and a bare
   end time at each stanza break and after the last line.

Songs are skipped, with the reason printed, when a tag or the Spotify id is
missing, LRCLIB doesn't know them or has no lyrics, LRCLIB already has timings
for them, or the repo already has their file (pass `--overwrite` to redo it).
The new files are committed to the checkout, using its git identity, but not
pushed, so listen along with a few in a player that shows LRC before you push.
Pass `--no-commit` to leave them uncommitted.

## Development

    uv run pytest
    uv run mypy src tests
    uv run black src tests && uv run isort src tests
