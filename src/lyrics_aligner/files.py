"""Writing files that other processes may be reading."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_write(path: Path) -> Iterator[Path]:
    """Yield a temporary path to write, then rename it to `path`.

    Concurrent readers see the old file or the whole new one, never a partial one.
    The temporary file is hidden, next to `path`; its directory is created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    yield tmp
    tmp.replace(path)
