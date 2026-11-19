from pathlib import Path

import pytest

from lyrics_aligner.files import atomic_write


def test_atomic_write(tmp_path: Path) -> None:
    path = tmp_path / "new/dir/f.txt"
    with atomic_write(path) as tmp:
        tmp.write_text("whole")
        assert not path.exists()
    assert path.read_text() == "whole"
    assert list(path.parent.iterdir()) == [path]


def test_atomic_write_keeps_old_file_on_error(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("old")
    with pytest.raises(RuntimeError), atomic_write(path) as tmp:
        tmp.write_text("part")
        raise RuntimeError
    assert path.read_text() == "old"
