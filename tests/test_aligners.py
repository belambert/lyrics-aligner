import json
from dataclasses import fields
from pathlib import Path

import pytest

from lyrics_aligner import aligners
from lyrics_aligner.aligners import AlignConfig
from lyrics_aligner.models import Ctc


@pytest.mark.parametrize("name", list(aligners.ALIGNERS))
def test_get(name: str) -> None:
    cls = aligners.get(name)
    assert issubclass(cls, Ctc)
    assert cls.name == name  # names the emissions cache and the run


def test_get_unknown() -> None:
    with pytest.raises(KeyError):
        aligners.get("nope")


def test_name() -> None:
    assert AlignConfig("mms_fa", "htdemucs").name == "mms_fa-htdemucs"
    assert AlignConfig("sylla", "original", 1.0).name == "sylla-star1-original"
    config = AlignConfig("sylla", "htdemucs_ft", 0.75, star_words=True)
    assert config.name == "sylla-star0.75-words-htdemucs_ft"


def test_names_every_saved_run() -> None:
    # each run file's settings rebuild its name, so old runs keep theirs
    keys = [field.name for field in fields(AlignConfig)]
    runs = sorted((Path(__file__).parents[1] / "alignments").glob("*.json"))
    assert runs
    for run in runs:
        meta = json.loads(run.read_text())
        assert AlignConfig(**{k: meta[k] for k in keys}).name == run.stem
