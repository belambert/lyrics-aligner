"""The aligners by name, listed without importing torch."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lyrics_aligner.models import Ctc

# name -> "module:class"; the classes need torch, so they're imported on demand
ALIGNERS = {
    "mms_fa": "lyrics_aligner.models:MmsFa",
    "w2v_bert": "lyrics_aligner.models:W2vBert",
    "sylla": "lyrics_aligner.models:Sylla",
}


def get(name: str) -> type["Ctc"]:
    """Import and return the aligner class registered as `name`."""
    module, cls = ALIGNERS[name].split(":")
    aligner: type[Ctc] = getattr(import_module(module), cls)
    return aligner
