import pytest
import torch

from lyrics_aligner.align import ALIGNERS, FRAME, SR, align, ascii_words
from lyrics_aligner.cli import Aligner

SEC = FRAME / SR


@pytest.mark.parametrize(
    "text, want",
    [
        ("Ça me prend", ["ca", "me", "prend"]),
        ("It’s a cœur, l'ŒIL!", ["it's", "a", "coeur", "l'oeil"]),
        ("Straße 42", ["strasse"]),
        ("...", []),
    ],
)
def test_ascii_words(text: str, want: list[str]) -> None:
    assert ascii_words(text) == want


def emissions(heard: dict[int, int], frames: int = 30, labels: int = 3) -> torch.Tensor:
    """Emissions where each heard frame clearly has its token, and blank the rest."""
    emis = torch.full((frames, labels), -10.0)
    for f in range(frames):
        emis[f, heard.get(f, 0)] = 0.0
    return emis.log_softmax(-1)


def test_align() -> None:
    emis = emissions({10: 1, 11: 1, 13: 2, 14: 2, 20: 2, 22: 1})
    times = align(emis, [[[1, 2]], [], [[2], [1]]])
    assert times[1] is None
    assert times[0] == pytest.approx((10 * SEC, 15 * SEC))
    assert times[2] == pytest.approx((20 * SEC, 23 * SEC))


def test_align_with_sep_and_star() -> None:
    # 3 is the separator; frames 0-9 are singing that's in no line
    emis = emissions({9: 3, 10: 1, 12: 3, 13: 2, 14: 3}, labels=4)
    emis[:9] = torch.tensor([-5.0, -5.0, -5.0, -5.0])
    times = align(emis, [[[1], [2]]], sep=3, star=1.0)
    assert times[0] == pytest.approx((10 * SEC, 14 * SEC))


def test_align_no_letters() -> None:
    assert align(torch.zeros(5, 2), [[], []]) == [None, None]


def test_cli_lists_every_aligner() -> None:
    assert set(Aligner) == set(ALIGNERS)
