import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from lyrics_aligner.dataset import Dataset

SR = 48_000


def flac(wav: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav, SR, format="FLAC")
    return buf.getvalue()


WAV = np.random.default_rng(0).uniform(-0.5, 0.5, (SR // 10, 2))
AUDIO = flac(WAV)


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    (tmp_path / "data").mkdir()
    rows = [
        {
            "spotify_track_id": id,
            "title": f"Song {id}",
            "artists": ["Someone"],
            "duration_ms": 61500,
            "lines": [{"start": 1.0, "end": 2.5, "text": "hello"}],
            "audio": {"bytes": AUDIO, "path": None},
        }
        for id in ["a1", "b2"]
    ]
    pq.write_table(
        pa.Table.from_pylist(rows), tmp_path / "data/train-00000-of-00001.parquet"
    )
    return Dataset(tmp_path, cache=tmp_path / "cache")
