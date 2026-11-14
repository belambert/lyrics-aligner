import json
import threading
import urllib.request
from collections.abc import Iterator

import pytest
from conftest import AUDIO

from lyrics_aligner.dataset import Dataset
from lyrics_aligner.player import make_server, parse_range


@pytest.fixture
def url(ds: Dataset) -> Iterator[str]:
    srv = make_server(ds, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_dataset(ds: Dataset) -> None:
    t = ds.tracks["b2"]
    assert t.duration == 61.5
    assert t.lines[0].text == "hello"
    assert ds.audio_path("b2").read_bytes() == AUDIO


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
    assert track["sources"] == ["original"]
    assert b"<audio" in urllib.request.urlopen(url).read()


def test_audio_range(url: str) -> None:
    req = urllib.request.Request(
        f"{url}/audio/original/a1.flac", headers={"Range": "bytes=10-19"}
    )
    with urllib.request.urlopen(req) as r:
        assert r.status == 206
        assert r.headers["Content-Range"] == f"bytes 10-19/{len(AUDIO)}"
        assert r.read() == AUDIO[10:20]
    assert urllib.request.urlopen(f"{url}/audio/original/a1.flac").read() == AUDIO


def test_other_source(ds: Dataset, url: str) -> None:
    ds.path("a1", "fake").parent.mkdir(parents=True)
    ds.path("a1", "fake").write_bytes(b"vocals")

    track = json.load(urllib.request.urlopen(f"{url}/api/tracks/a1"))
    assert track["sources"] == ["original", "fake"]
    assert urllib.request.urlopen(f"{url}/audio/fake/a1.flac").read() == b"vocals"


@pytest.mark.parametrize(
    "path", ["/audio/original/zz.flac", "/audio/fake/a1.flac", "/audio/a1.flac"]
)
def test_not_found(url: str, path: str) -> None:
    with pytest.raises(urllib.error.HTTPError, match="404"):
        urllib.request.urlopen(url + path)
