"""Writing files that other processes may be reading."""

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_write(path: Path) -> Iterator[Path]:
    """Yield a temporary path to write, then rename it to `path`.

    Concurrent readers see the old file or the whole new one, never a partial one.
    The temporary file is hidden, next to `path`; its directory is created if needed.
    Each write gets its own temporary file, so concurrent writers don't collide.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # same directory, so the rename is atomic
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
