import threading
from pathlib import Path

import pytest
import torch

from lyrics_aligner.cli import ahead, align_tracks
from lyrics_aligner.dataset import Dataset
from lyrics_aligner.models import FRAME, SR, Ctc


def test_ahead_keeps_order() -> None:
    assert list(ahead(lambda x: x * 2, [1, 2, 3])) == [2, 4, 6]
    assert list(ahead(lambda x: x, [])) == []


def test_ahead_works_on_the_next_meanwhile() -> None:
    started = threading.Event()

    def fn(x: int) -> int:
        if x == 2:
            started.set()
        return x

    for x in ahead(fn, [1, 2]):
        if x == 1:
            # the second is under way before we're done with the first
            assert started.wait(timeout=5)


def test_ahead_raises_in_order() -> None:
    calls = []

    def fn(x: int) -> int:
        calls.append(x)
        if x == 2:
            raise ValueError(x)
        return x

    got = []
    with pytest.raises(ValueError):
        for x in ahead(fn, [1, 2, 3, 4]):
            got.append(x)
    assert got == [1]
    assert calls == [1, 2]  # nothing after the error


class Fake(Ctc):
    """Every track's "a" is heard on frame 5; emissions fail for track `fail`."""

    name = "fake"
    labels = {"-": 0, "a": 1}

    def __init__(self, fail: str | None = None) -> None:
        super().__init__("cpu")
        self.fail = fail
        self.threads: set[str] = set()

    def cached_emissions(self, path: Path, cache: Path | None) -> torch.Tensor:
        self.threads.add(threading.current_thread().name)
        if path.stem == self.fail:
            raise RuntimeError(path.stem)
        emis = torch.full((20, 2), -10.0)
        emis[:, 0] = 0
        emis[5] = torch.tensor([-10.0, 0])
        return emis.log_softmax(-1)

    def words(self, line: str) -> list[list[int]]:
        return [[1]]


def test_align_tracks(ds: Dataset, capsys: pytest.CaptureFixture[str]) -> None:
    model = Fake()
    timings = align_tracks(ds, model, list(ds.tracks.values()), "original", False)

    assert timings == {"a1": [(5 * FRAME / SR, 6 * FRAME / SR)]} | {
        "b2": [(5 * FRAME / SR, 6 * FRAME / SR)]
    }
    out = capsys.readouterr().out.splitlines()
    assert [line.split(" (")[0] for line in out] == [
        "[1/2] Someone - Song a1",
        "[2/2] Someone - Song b2",
    ]
    # emissions are worked out off the main thread
    assert threading.current_thread().name not in model.threads


def test_align_tracks_raises(ds: Dataset, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(RuntimeError, match="b2"):
        align_tracks(ds, Fake(fail="b2"), list(ds.tracks.values()), "original", False)
    assert capsys.readouterr().out.startswith("[1/2] Someone - Song a1 (")
