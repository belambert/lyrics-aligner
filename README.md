# Lyrics Aligner

Creates time-synced lyrics (LRC) for Spotify tracks that don't have them yet, by
aligning the plain lyrics already on [LRCLIB](https://lrclib.net) to the recording,
and publishes them back to LRCLIB.

Give it a Spotify track, album or playlist and, for each track, it:

1. Looks the track up on LRCLIB and skips it if synced lyrics already exist, or if
   there are no plain lyrics to align.
2. Records the exact Spotify track in real time with
   [spt-dl](https://github.com/belambert/spt-dl), so timings match what Spotify plays.
3. Isolates the vocals with Demucs.
4. Times each line of the plain lyrics by CTC forced alignment against the vocals
   (MMS forced aligner).
5. Writes an LRC file for you to review.

Nothing is uploaded until you run `publish` on the files you've checked.

## Setup

Install the dependencies (`spt-dl` is a private repo, so this needs SSH access to it):

    uv sync

Recording needs macOS, the Spotify desktop app (logged in), and a loopback device:

    brew install --cask blackhole-2ch
    brew install ffmpeg switchaudio-osx

Create a Spotify app at <https://developer.spotify.com/dashboard> and put its
credentials in a `.env` file in the project directory (it's git-ignored):

    cp .env.example .env

The tool loads `.env` from the current directory or the nearest parent that has
one. Environment variables that are already set take precedence over the file.

Tracks and albums work with just those credentials. Playlists need you to log
in as a Spotify user, once:

1. In the Spotify dashboard, add `http://127.0.0.1:8888/callback` as a redirect
   URI for your app (or set `SPOTIFY_REDIRECT_URI` to one you've registered).
2. Get a login link and open it in any browser:

       uv run lyrics-aligner login

3. After you approve, the browser goes to the redirect address and shows an
   error page, because nothing is listening there. That's expected; copy the
   address from the address bar and finish logging in:

       uv run lyrics-aligner login 'http://127.0.0.1:8888/callback?code=...'

The login is saved in `~/.cache/lyrics-aligner/` and renewed automatically.
`uv run lyrics-aligner logout` forgets it.

## Usage

Process tracks, albums or playlists (URLs, `spotify:` URIs or bare IDs):

    uv run lyrics-aligner process https://open.spotify.com/album/...

Each uncached track takes as long as it plays, and your speakers go quiet while it
records. Don't touch Spotify during a run. Tracks that are unavailable or get
interrupted are skipped, and running the command again retries them.

On a Slurm machine, submit it as a GPU job instead. Linux machines can't record, so
copy the `.cache/audio/` files there first; an uncached track stops the run:

    sbatch --gres=gpu:1 --mem=32G --time=2:00:00 --wrap "uv run lyrics-aligner process <ref>"

LRC files are written to `lyrics/` and recorded audio is cached in `.cache/audio/`.
Each file's header records the three lowest-scoring lines, which are the ones most
worth checking. Edit the files as needed, then upload the ones you're happy with:

    uv run lyrics-aligner publish lyrics/*.lrc

`publish` re-checks LRCLIB first and skips tracks that have gained synced lyrics in
the meantime. Each upload solves LRCLIB's proof-of-work challenge, which can take a
while.

## How Alignment Works

All of the timing work lives in `src/lyrics_aligner/sync.py`.

### Vocal Isolation

The song is decoded with ffmpeg to 44.1kHz stereo and run through Demucs
(`htdemucs`), which splits it into vocals, drums, bass and other stems. Only the
vocal stem is kept. It is mixed down to mono and resampled to 16kHz for the
aligner. Demucs's random time shift (`shifts`) is turned off so that the
same audio always gives the same stem, and so the same timings. Removing the music matters a lot: speech models are trained on
speech, and guitars and drums otherwise look like noisy consonants.

### Finding Silence

Demucs isn't perfect, so instrumental sections leave a faint residue in the
vocal stem. The aligner would happily place lyrics on it. To prevent that, the
vocal stem is cut into 20ms frames (matching the aligner's frame rate) and each
frame's loudness is measured. A frame counts as *voiced* if it is within 40dB of
the stem's typical singing level (its 95th-percentile loudness). In practice
singing sits near 0dB on that scale and bleed sits around -60dB, so the
threshold has plenty of margin. Voiced regions are then widened by 0.25s on each
side so that quiet word onsets and trailing consonants aren't cut off.

### Forced Alignment

Since the lyric text is known, the problem is only *when* each line is sung,
which is much easier and more accurate than transcribing it. This uses CTC
forced alignment:

1. **Text normalization.** Each line is lowercased, accents are stripped
   (Unicode NFKD), letters NFKD leaves alone are spelled out (`œ` as `oe`, `æ`
   as `ae`, `ß` as `ss`), curly apostrophes are straightened, and everything except
   `a-z` and `'` is removed, because that is the aligner's whole alphabet. Every
   remaining letter is tagged with the line it came from.
2. **Letter probabilities.** The vocals go through
   `MahmoudAshraf/mms-300m-1130-forced-aligner`, a wav2vec2 model (Meta's MMS)
   fine-tuned for alignment. For every 20ms frame it outputs a log-probability
   for each letter plus a special *blank* (no new letter here). Audio is
   processed in 30s windows with 2s of context on each side, keeping only the
   centre of each window, so memory stays flat for long songs.
3. **Silence penalty.** In frames that aren't voiced, every letter's
   log-probability is lowered by 10, which strongly favours *blank* there
   without making alignment impossible if the silence detection is wrong.
4. **Viterbi search.** A dynamic-programming search finds the single most
   likely path through the frames that emits exactly the lyric letters, in
   order, with blanks allowed between them (the standard CTC topology: a frame
   can repeat the current symbol, move to the next one, or skip a blank between
   two different letters). Backtracking gives the first and last frame of every
   letter.
5. **Line timing.** A line starts at its first letter's first frame and ends
   after its last letter's last frame. Lines with no letters at all (`...`,
   numbers) have nothing to align and are dropped.
6. **Stray letters.** Occasionally a single letter latches onto a blip of noise
   far from the rest of its line, which would drag the line's start time
   seconds early. Any lone letter separated from its neighbour at either end of
   a line by more than 1.5s is ignored when computing that line's times. Longer
   pieces are kept, since singers really do pause mid-line ("Hello... it's me");
   dropping those too measured worse.
7. **Confidence.** Each line's score is the mean log-probability of its letters
   over their frames. The three lowest-scoring lines are written into the LRC
   header so a reviewer knows where to look first.

Before alignment, section markers from LRCLIB's plain lyrics (lines like
`[Chorus]` or `(Verse 2)`) and blank lines are removed, since they aren't sung.

### LRC Output

Lines are written as `[mm:ss.xx] text`. When more than 4s passes between the
end of one line and the start of the next, an empty timestamped line marks the
gap, which players use to clear the screen during instrumental breaks. One is
also written at the end of the last line. The header holds the Spotify ID,
title, artist, album and exact duration, which `publish` reads back, plus the
low-confidence lines.

`publish` sends the LRC body as the synced lyrics and derives the plain lyrics
from it, turning the gap markers into blank lines between stanzas.

### Accuracy

Measured by aligning LRCLIB's plain lyrics for songs that already have synced
lyrics, and comparing each line's start time with LRCLIB's:

| Song                             | Lines | Median error | Within 0.5s |
|----------------------------------|-------|--------------|-------------|
| Adele - Hello                    | 48    | 0.09s        | 94%         |
| The Killers - Mr. Brightside     | 46    | 0.12s        | 91%         |
| Radiohead - Weird Fishes/Arpeggi | 30    | 0.09s        | 83%         |

Most large errors come from wordless vocals ("ooh"),
which are real singing that lyric lines can be pulled into.

### Speed

Measured on an NVIDIA GB10 (DGX Spark) with the same three songs, as the median
of warm runs, in seconds:

| Step                     | Hello (295s) | Mr. Brightside (223s) | Weird Fishes (318s) |
|--------------------------|--------------|-----------------------|---------------------|
| Decode (ffmpeg)          | 1.0          | 0.8                   | 1.1                 |
| Vocal isolation (Demucs) | 7.4          | 5.7                   | 8.0                 |
| CTC emissions            | 2.5          | 1.9                   | 2.7                 |
| Silence mask             | 0.0          | 0.0                   | 0.0                 |
| Viterbi                  | 1.0          | 0.6                   | 0.5                 |
| **Total**                | **11.9**     | **9.0**               | **12.3**            |

Loading the models once per run adds about 9s: 0.4s for Demucs and 8.5s for the
CTC aligner. Recording a song takes as long as the song,
unless it's already cached.

Demucs dominates, at about 1.5s per minute of audio, because it runs a large
separation model over full-rate stereo. The CTC emissions take under 1s per
minute. Viterbi is a Python loop over the 20ms frames, vectorized only across
the lyric's letters, so its cost grows with song length times lyric length, but
it still stays around a second. Overall, plan on roughly 10–12s per track, plus
the recording. A 50-track playlist of four-minute songs takes about 8–10 minutes
once recorded, and over three hours if none of it is cached.

## Benchmark

`bench/bench.py` compares alignment methods on
[LRC-Bench Audio](https://huggingface.co/datasets/blambert/lrc-bench-audio), 55
tracks (44 French, 10 English, 1 Spanish) whose LRCLIB timings were checked by
ear. A line counts as a hit when its predicted start is between 0.1s early and
0.5s late. Install the extra dependencies, then run systems by name (or `all`)
and print the table:

    uv sync --group bench
    uv run python bench/bench.py run mms phoneme-ctc
    uv run python bench/bench.py report

Vocal stems and predictions are cached in `.cache/bench/`. On a Slurm machine:

    sbatch --gres=gpu:1 --mem=32G --time=3:00:00 --wrap "uv run python bench/bench.py run all"

| System              | Method                                                 | In window | Median \|d\| | Mean \|d\| |
|---------------------|--------------------------------------------------------|-----------|--------------|------------|
| mms                 | Current pipeline                                       | 75.6%     | 0.16s        | 0.84s      |
| mms-mix             | No vocal separation                                    | 72.5%     | 0.17s        | 1.34s      |
| mms-htdemucs-ft     | Fine-tuned Demucs separation                           | 75.2%     | 0.16s        | 0.90s      |
| mms-no-mask         | No silence penalty                                     | 74.8%     | 0.16s        | 1.18s      |
| mms-no-trim         | No stray-letter trimming                               | 75.5%     | 0.16s        | 0.85s      |
| mms-numbers         | Digits spelled out                                     | 75.6%     | 0.16s        | 0.84s      |
| mms-star            | Wildcard token between lines                           | 76.0%     | 0.16s        | 0.79s      |
| lang-ctc            | Per-language wav2vec2 letters, accents kept            | 75.9%     | 0.16s        | 0.48s      |
| phoneme-ctc         | wav2vec2 phonemes, lyrics phonemized with espeak       | 80.5%     | 0.14s        | 0.37s      |
| phoneme-star        | Phonemes plus wildcard token                           | 81.2%     | 0.15s        | 0.37s      |
| phoneme-htdemucs-ft | Phonemes on fine-tuned Demucs separation               | 80.6%     | 0.14s        | 0.38s      |
| whisper             | Whisper large-v3 attention alignment (stable-ts)       | 41.2%     | 0.28s        | 2.18s      |

All systems predict 99.9% of lines or more. Phoneme alignment is the clear
winner in every language (English goes from 70% to 81%), and it cuts lines
more than 2s off from 7.2% to 1.9%. Whisper finds the right region but places
half the lines too early. The wildcard token's penalty (3) was picked on one
track of this set, so its small gain may be optimistic. Only 6 lines contain
digits, so spelling them out barely matters here.

## Limitations

- Tracks need plain lyrics on LRCLIB; ones without are skipped.
- Playlists need a user login (see Setup). Spotify may still restrict new apps
  to playlists that the logged-in user owns or follows.
- Alignment only handles Latin-script lyrics (accents are stripped). Tracks in
  other scripts are skipped.
- Digits and symbols in lyrics aren't aligned, so a line made only of them is dropped.
- Timing is line-level only.

## Development

    uv run pytest
    uv run black src tests bench && uv run isort src tests bench
