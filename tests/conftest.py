from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lyrics_aligner.dataset import Dataset


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--slow", action="store_true", help="also run slow tests, which use real models"
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="slow; run with --slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


AUDIO = {"original": bytes(range(256)) * 4, "vocals": b"just the vocals"}


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    """A two-track dataset with an original and a vocals source."""
    for source, audio in AUDIO.items():
        rows = [
            {
                "spotify_track_id": id,
                "title": f"Song {id}",
                "artists": ["Someone"],
                "duration_ms": 61500,
                "lines": [{"start": 1.0, "end": 2.5, "text": "hello"}],
                "audio": {"bytes": audio + id.encode(), "path": None},
            }
            for id in ["a1", "b2"]
        ]
        (tmp_path / source / "data").mkdir(parents=True)
        pq.write_table(
            pa.Table.from_pylist(rows), tmp_path / source / "data/train-0.parquet"
        )

    return Dataset(
        cache=tmp_path / "cache",
        sources={"original": "user/original", "vocals": "user/vocals"},
        download=lambda repo: tmp_path / repo.removeprefix("user/"),
    )
