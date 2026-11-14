import pytest
import torch

from lyrics_aligner.align import FRAME, SR, align, normalize


@pytest.mark.parametrize(
    "text, want",
    [
        ("Ça me prend", "cameprend"),
        ("It’s a cœur, l'ŒIL!", "it'sacoeurl'oeil"),
        ("Straße 42", "strasse"),
        ("...", ""),
    ],
)
def test_normalize(text: str, want: str) -> None:
    assert normalize(text) == want


def test_align() -> None:
    labels = {"-": 0, "a": 1, "b": 2}
    # frames where each letter is clearly heard; blank everywhere else
    heard = {10: 1, 11: 1, 13: 2, 14: 2, 20: 2, 22: 1}
    emis = torch.full((30, 3), -10.0)
    for f in range(30):
        emis[f, heard.get(f, 0)] = 0.0

    sec = FRAME / SR
    times = align(emis.log_softmax(-1), ["AB", "...", "b a"], labels)
    assert times[1] is None
    assert times[0] == pytest.approx((10 * sec, 15 * sec))
    assert times[2] == pytest.approx((20 * sec, 23 * sec))


def test_align_no_letters() -> None:
    assert align(torch.zeros(5, 2), ["123", "!"], {"-": 0, "a": 1}) == [None, None]
