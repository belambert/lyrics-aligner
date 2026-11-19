import pytest

from lyrics_aligner import aligners
from lyrics_aligner.models import Ctc


@pytest.mark.parametrize("name", list(aligners.ALIGNERS))
def test_get(name: str) -> None:
    cls = aligners.get(name)
    assert issubclass(cls, Ctc)
    assert cls.name == name  # names the emissions cache and the run


def test_get_unknown() -> None:
    with pytest.raises(KeyError):
        aligners.get("nope")
