from pathlib import Path

from conftest import AUDIO

from lyrics_aligner.dataset import Dataset


def test_tracks(ds: Dataset) -> None:
    t = ds.tracks["b2"]
    assert t.duration == 61.5
    assert t.lines[0].text == "hello"


def test_audio_path(ds: Dataset) -> None:
    assert ds.audio_path("b2").read_bytes() == AUDIO["original"] + b"b2"
    assert ds.audio_path("b2", "vocals").read_bytes() == AUDIO["vocals"] + b"b2"
    assert ds.audio_path("a1", "vocals") == ds.cache / "vocals/a1.flac"


def test_emissions_path(ds: Dataset) -> None:
    path = ds.emissions_path("sylla", "0123abcd", "vocals", "a1")
    assert path == ds.cache / "emissions/sylla/0123abcd/vocals/a1.pt"
    assert not path.exists()  # only a location; the aligner writes it


def test_downloads_sources_lazily(ds: Dataset) -> None:
    repos: list[str] = []
    download = ds._download

    def logged(repo: str) -> Path:
        repos.append(repo)
        return download(repo)

    ds._download = logged

    ds.audio_path("a1")
    assert repos == []
    ds.audio_path("a1", "vocals")
    ds.audio_path("b2", "vocals")
    assert repos == ["user/vocals"]
