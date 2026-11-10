"""Decode track audio."""

import subprocess
from pathlib import Path

import numpy as np


def load(path: Path, sr: int, channels: int = 1) -> np.ndarray:
    """Decode audio with ffmpeg into a float32 array of shape (channels, samples)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le"]
    cmd += ["-ac", str(channels), "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels).T.copy()
