# Lyrics Transcriber

Creates time-synced lyrics (LRC) for Spotify tracks that don't have them yet, and
publishes them to [LRCLIB](https://lrclib.net).

Give it a Spotify track, album or playlist and, for each track, it:

1. Looks the track up on LRCLIB and skips it if synced lyrics already exist.
2. Downloads the matching song from YouTube Music, rejecting versions whose length
   differs from Spotify's by more than 2 seconds (a different length usually means a
   different edit, which would shift every timestamp).
3. Isolates the vocals with Demucs.
4. Times the lyrics:
   - **Aligned:** if LRCLIB has plain (unsynced) lyrics, each line is timed by CTC
     forced alignment against the vocals (MMS forced aligner).
   - **Transcribed:** otherwise Whisper transcribes the vocals and its lines are
     re-timed by the same alignment.
5. Writes an LRC file for you to review.

Nothing is uploaded until you run `publish` on the files you've checked.

## Setup

Install the dependencies:

    uv sync

Create a Spotify app at <https://developer.spotify.com/dashboard> and put its
credentials in a `.env` file in the project directory (it's git-ignored):

    cp .env.example .env

The tool loads `.env` from the current directory or the nearest parent that has
one. Environment variables that are already set take precedence over the file.

## Usage

Process tracks, albums or playlists (URLs, `spotify:` URIs or bare IDs):

    uv run lyrics-transcriber process https://open.spotify.com/album/...

On a Slurm machine, submit it as a GPU job instead:

    sbatch --gres=gpu:1 --mem=32G --time=2:00:00 --wrap "uv run lyrics-transcriber process <ref>"

LRC files are written to `lyrics/` and downloaded audio is cached in `.cache/audio/`.
Each file's header records whether it was aligned or transcribed, plus the three
lowest-scoring lines, which are the ones most worth checking. Edit the files as
needed, then upload the ones you're happy with:

    uv run lyrics-transcriber publish lyrics/*.lrc

`publish` re-checks LRCLIB first and skips tracks that have gained synced lyrics in
the meantime. Each upload solves LRCLIB's proof-of-work challenge, which can take a
while.

## Limitations

- Alignment only handles Latin-script lyrics (accents are stripped). For lyrics in
  other scripts the tool transcribes instead and keeps Whisper's coarser timestamps.
- Digits and symbols in lyrics aren't aligned, so a line made only of them is dropped.
- Timing is line-level only.

## Development

    uv run pytest
    uv run black src tests && uv run isort src tests
