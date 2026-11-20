"""Serve the inspect page: a web player that shows lyrics in sync with the audio."""

import json
import re
from collections.abc import Mapping
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any

import datasets

from lyrics_aligner import alignments, dataset
from lyrics_aligner.dataset import Track

PAGE = files("lyrics_aligner") / "inspect.html"


def make_server(
    data: Mapping[str, datasets.Dataset],
    host: str = "127.0.0.1",
    port: int = 8000,
    runs: Path = alignments.DIR,
) -> ThreadingHTTPServer:
    """Build a server for the inspect page; call `serve_forever()` to run it.

    `data` maps each audio version to its dataset, as `dataset.load` returns it.
    """
    meta = data[dataset.ORIGINAL].remove_columns("audio")

    class Bound(Handler):
        audio = data
        tracks = {t.id: t for t in map(Track.from_dict, meta)}
        rows = {
            v: {id: i for i, id in enumerate(ds["spotify_track_id"])}
            for v, ds in data.items()
        }
        runs_dir = runs

    return ThreadingHTTPServer((host, port), Bound)


class Handler(BaseHTTPRequestHandler):
    audio: Mapping[str, datasets.Dataset]
    tracks: dict[str, Track]
    rows: dict[str, dict[str, int]]  # audio version -> track id -> row
    runs_dir: Path

    def do_GET(self) -> None:
        tracks = self.tracks
        path = self.path.split("?")[0]

        if path == "/":
            self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/tracks":
            summary = [
                {
                    "id": t.id,
                    "title": t.title,
                    "artists": t.artists,
                    "duration": t.duration,
                }
                for t in tracks.values()
            ]
            self._json(summary)
        elif (m := re.fullmatch(r"/api/tracks/(\w+)", path)) and m[1] in tracks:
            self._track(m[1])
        elif (
            (m := re.fullmatch(r"/audio/(\w+)/(\w+)\.flac", path))
            and m[2] in tracks
            and m[1] in self.audio
        ):
            self._audio(m[2], m[1])
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _track(self, id: str) -> None:
        # runs are reread on every request so new ones show up without a restart
        runs = alignments.load_all(self.runs_dir)
        self._json(
            asdict(self.tracks[id])
            | {
                "audio_versions": list(self.audio),
                "alignments": {n: r[id] for n, r in runs.items() if id in r},
            }
        )

    def _audio(self, id: str, audio_version: str) -> None:
        row = self.audio[audio_version][self.rows[audio_version][id]]
        flac = row["audio"]["bytes"]
        size = len(flac)
        try:
            rng = parse_range(self.headers.get("Range"), size)
        except ValueError:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return

        start, end = rng or (0, size - 1)
        self.send_response(HTTPStatus.PARTIAL_CONTENT if rng else HTTPStatus.OK)
        self.send_header("Content-Type", "audio/flac")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()

        try:
            self.wfile.write(flac[start : end + 1])
        except (BrokenPipeError, ConnectionResetError):
            pass  # browsers drop audio requests whenever they seek

    def _json(self, obj: Any) -> None:
        self._send(json.dumps(obj).encode(), "application/json")

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Return the inclusive byte range a Range header asks for, or None for the whole file."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", header or "")
    if not m or m.groups() == ("", ""):
        return None

    a, b = m.groups()
    if a:
        start, end = int(a), min(int(b or size - 1), size - 1)
    else:  # suffix range: the last b bytes
        start, end = max(size - int(b), 0), size - 1
    if start >= size or start > end:
        raise ValueError(header)
    return start, end
