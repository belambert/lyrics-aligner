"""Alignment settings, kept free of torch so the CLI can build its options fast."""

from dataclasses import dataclass
from enum import StrEnum


class Star(StrEnum):
    """Where an optional garbage token goes, besides both ends, if anywhere."""

    none = "none"
    lines = "lines"
    words = "words"


@dataclass(frozen=True)
class AlignConfig:
    """How lyrics are aligned to a model's emissions, apart from the model itself."""

    star: Star = Star.none
    star_cost: float = 1.0  # the garbage token's negative log-prob on every frame

    @property
    def name(self) -> str:
        """This config's part of a run name: `""`, `star<C>` or `star<C>-words`."""
        if self.star is Star.none:
            return ""
        name = f"star{self.star_cost:g}"
        return f"{name}-words" if self.star is Star.words else name
