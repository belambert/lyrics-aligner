import json
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import datasets
import pytest
from conftest import AUDIO

from lyrics_aligner import alignments
from lyrics_aligner.inspect import make_server, parse_range


@pytest.fixture
def url(data: dict[str, datasets.Dataset], tmp_path: Path) -> Iterator[str]:
    alignments.save("mms_fa-vocals", {"a1": [(1.1, 2.4)]}, tmp_path / "runs")
    srv = make_server(data, port=0, runs=tmp_path / "runs")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.mark.parametrize(
    "header, want",
    [
        (None, None),
        ("bytes=0-", (0, 99)),
        ("bytes=10-19", (10, 19)),
        ("bytes=90-500", (90, 99)),
        ("bytes=-10", (90, 99)),
        ("bytes=-500", (0, 99)),
        ("items=0-1", None),
    ],
)
def test_parse_range(header: str | None, want: tuple[int, int] | None) -> None:
    assert parse_range(header, 100) == want


@pytest.mark.parametrize("header", ["bytes=100-", "bytes=20-10"])
def test_parse_range_unsatisfiable(header: str) -> None:
    with pytest.raises(ValueError):
        parse_range(header, 100)


def test_api(url: str) -> None:
    tracks = json.load(urllib.request.urlopen(f"{url}/api/tracks"))
    assert [t["id"] for t in tracks] == ["a1", "b2"]

    track = json.load(urllib.request.urlopen(f"{url}/api/tracks/a1"))
    assert track["lines"] == [{"start": 1.0, "end": 2.5, "text": "hello"}]
    assert track["audio_versions"] == ["original", "vocals"]
    assert track["alignments"] == {"mms_fa-vocals": [[1.1, 2.4]]}

    track = json.load(urllib.request.urlopen(f"{url}/api/tracks/b2"))
    assert track["alignments"] == {}
    assert b"<audio" in urllib.request.urlopen(url).read()


def test_audio_range(url: str) -> None:
    want = AUDIO["original"] + b"a1"
    req = urllib.request.Request(
        f"{url}/audio/original/a1.flac", headers={"Range": "bytes=10-19"}
    )
    with urllib.request.urlopen(req) as r:
        assert r.status == 206
        assert r.headers["Content-Range"] == f"bytes 10-19/{len(want)}"
        assert r.read() == want[10:20]
    assert urllib.request.urlopen(f"{url}/audio/original/a1.flac").read() == want


def test_other_audio_version(url: str) -> None:
    audio = urllib.request.urlopen(f"{url}/audio/vocals/a1.flac").read()
    assert audio == AUDIO["vocals"] + b"a1"


@pytest.mark.parametrize(
    "path", ["/audio/original/zz.flac", "/audio/fake/a1.flac", "/audio/a1.flac"]
)
def test_not_found(url: str, path: str) -> None:
    with pytest.raises(urllib.error.HTTPError, match="404"):
        urllib.request.urlopen(url + path)
