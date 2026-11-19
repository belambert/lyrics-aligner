import itertools
import random

import pytest
import torch

from lyrics_aligner.viterbi import (
    NO_LINE,
    Words,
    align,
    allowed_steps,
    token_sequence,
    viterbi,
)


def emissions(heard: dict[int, int], frames: int = 30, labels: int = 3) -> torch.Tensor:
    """Emissions where each heard frame clearly has its token, and blank the rest."""
    emis = torch.full((frames, labels), -10.0)
    for f in range(frames):
        emis[f, heard.get(f, 0)] = 0.0
    return emis.log_softmax(-1)


def test_align() -> None:
    emis = emissions({10: 1, 11: 1, 13: 2, 14: 2, 20: 2, 22: 1})
    times = align(emis, [[[1, 2]], [], [[2], [1]]])
    assert times.lines == [(10, 15), None, (20, 23)]
    assert times.words == [[(10, 15)], [], [(20, 21), (22, 23)]]


def test_align_with_sep_and_star() -> None:
    # 3 is the separator; frames 0-9 are singing that's in no line
    emis = emissions({9: 3, 10: 1, 12: 3, 13: 2, 14: 3}, labels=4)
    emis[:9] = torch.tensor([-5.0, -5.0, -5.0, -5.0])
    times = align(emis, [[[1], [2]]], sep=3, star=1.0)
    assert times.lines == [(10, 14)]
    assert times.words == [[(10, 11), (13, 14)]]


def test_align_with_star_between_words() -> None:
    # frames 13-19 are singing between the words that's in neither
    emis = emissions({10: 1, 20: 2}, labels=3)
    emis[13:20] = torch.tensor([-5.0, -5.0, -5.0])
    times = align(emis, [[[1], [2]]], star=1.0, star_words=True)
    assert times.lines == [(10, 21)]
    assert times.words == [[(10, 11), (20, 21)]]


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
    assert align(torch.zeros(5, 2), [[], []]) == ([None, None], [[], []])
    # a word with no letters is untimed, like a line with none
    times = align(emissions({3: 1}), [[[1], []]])
    assert times.words == [[(3, 4), None]]


def test_token_sequence_owners() -> None:
    # sep 3, garbage 4 between words: | * h i | * y o | * y o | *
    tokens, owners, words = token_sequence([[[1, 2]], [[5, 6], [5, 6]]], 3, 4, True)
    assert tokens == [3, 4, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 3, 4]
    n = NO_LINE
    assert owners == [n, n, 0, 0, n, n, 1, 1, n, n, 1, 1, n, n]
    assert words == [n, n, 0, 0, n, n, 0, 0, n, n, 1, 1, n, n]


@pytest.mark.parametrize(
    "sep, star, star_words",
    list(itertools.product([None, 3], [None, 1.0], [False, True])),
)
def test_word_spans_fit_their_lines(
    sep: int | None, star: float | None, star_words: bool
) -> None:
    # random lines, some empty or one letter long, against random emissions
    rng, gen = random.Random(0), torch.Generator().manual_seed(0)
    for _ in range(20):
        lines: list[Words] = [
            [[rng.randint(1, 2) for _ in range(rng.randint(1, 3))]]
            * rng.choice([0, 1, 1, 3])
            for _ in range(rng.randint(1, 4))
        ]
        emis = torch.randn(120, 5, generator=gen).log_softmax(-1)
        times = align(emis, lines, sep, star, star_words)

        assert [len(w) for w in times.words] == [len(line) for line in lines]
        for span, words in zip(times.lines, times.words):
            assert (span is None) == (not words)
            if span is None:
                continue
            # every word is timed, in order, and the line runs first to last
            assert all(w is not None for w in words)
            starts_ends = [x for w in words if w for x in w]
            assert starts_ends == sorted(starts_ends)
            assert span == (starts_ends[0], starts_ends[-1])


def test_allowed_steps() -> None:
    # states: blank a blank a blank * blank b blank; "*" is optional
    allowed = allowed_steps([1, 1, 3, 2], [False, False, True, False])
    assert allowed[0].all() and allowed[1].all()
    assert allowed[2].nonzero().flatten().tolist() == [5, 6, 7]
    assert allowed[3].nonzero().flatten().tolist() == [6, 7]
    assert allowed[4].nonzero().flatten().tolist() == [7]
