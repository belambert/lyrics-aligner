import torch

from lyrics_aligner.aligners import AlignConfig
from lyrics_aligner.viterbi import align, allowed_steps, viterbi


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
    assert times[0] == (10, 15)
    assert times[2] == (20, 23)


def test_align_with_sep_and_star() -> None:
    # 3 is the separator; frames 0-9 are singing that's in no line
    emis = emissions({9: 3, 10: 1, 12: 3, 13: 2, 14: 3}, labels=4)
    emis[:9] = torch.tensor([-5.0, -5.0, -5.0, -5.0])
    times = align(emis, [[[1], [2]]], sep=3, config=AlignConfig("a", "s", star=1.0))
    assert times[0] == (10, 14)


def test_align_with_star_between_words() -> None:
    # frames 13-19 are singing between the words that's in neither
    emis = emissions({10: 1, 20: 2}, labels=3)
    emis[13:20] = torch.tensor([-5.0, -5.0, -5.0])
    config = AlignConfig("a", "s", star=1.0, star_words=True)
    times = align(emis, [[[1], [2]]], config=config)
    assert times[0] == (10, 21)


def test_viterbi_with_ties() -> None:
    # torchaudio's forced_align puts the leading 3 at frame 10 and "a" at 13 here
    emis = emissions({10: 1, 20: 2})
    emis[13:20] = -5.0
    emis = torch.cat([emis, torch.full((30, 1), -1.0)], 1)
    frames = viterbi(emis, [3, 1, 3, 2, 3], [False] * 5).tolist()
    assert frames.index(1) == 10
    assert frames.index(3) == 20


def test_viterbi_skips_optional_tokens() -> None:
    # "a" and "b" are back to back, so the optional 3 between them takes no frames
    emis = emissions({10: 1, 11: 2})
    emis = torch.cat([emis, torch.full((30, 1), -1.0)], 1)
    assert viterbi(emis, [1, 3, 2], [False, True, False]).tolist() == (
        [-1] * 10 + [0, 2] + [-1] * 18
    )


def test_align_no_letters() -> None:
    assert align(torch.zeros(5, 2), [[], []]) == [None, None]


def test_allowed_steps() -> None:
    # states: blank a blank a blank * blank b blank; "*" is optional
    allowed = allowed_steps([1, 1, 3, 2], [False, False, True, False])
    assert allowed[0].all() and allowed[1].all()
    assert allowed[2].nonzero().flatten().tolist() == [5, 6, 7]
    assert allowed[3].nonzero().flatten().tolist() == [6, 7]
    assert allowed[4].nonzero().flatten().tolist() == [7]
