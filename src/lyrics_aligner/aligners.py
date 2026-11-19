"""The aligners by name and the settings of a run, without importing torch."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class AlignConfig:
    """What a run aligns, against which audio, and how."""

    aligner: str  # a name in ALIGNERS
    source: str  # a name in dataset.SOURCES
    # cost per frame of an optional garbage token between lines, or with
    # `star_words` between words, so singing that isn't in the lyrics can go there
    star: float | None = None
    star_words: bool = False

    @property
    def name(self) -> str:
        """`<aligner>[-star<C>[-words]]-<source>`, naming the run and its file."""
        parts = [self.aligner]
        if self.star is not None:
            parts.append(f"star{self.star:g}")
            if self.star_words:
                parts.append("words")
        parts.append(self.source)
        return "-".join(parts)
