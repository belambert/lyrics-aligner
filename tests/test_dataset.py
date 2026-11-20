from conftest import AUDIO

from lyrics_aligner import dataset


def test_tracks() -> None:
    t = dataset.tracks()["b2"]
    assert t.duration == 61.5
    assert t.lines[0].text == "hello"


def test_audio_path() -> None:
    assert dataset.audio_path("b2").read_bytes() == AUDIO["original"] + b"b2"
    assert dataset.audio_path("b2", "vocals").read_bytes() == AUDIO["vocals"] + b"b2"
    assert dataset.audio_path("a1", "vocals") == dataset.CACHE / "vocals/a1.flac"


def test_downloads_audio_lazily(fake_data: list[str]) -> None:
    dataset.audio_path("a1")
    assert fake_data == ["user/original"]
    dataset.audio_path("a1", "vocals")
    dataset.audio_path("b2", "vocals")
    assert fake_data == ["user/original", "user/vocals"]
