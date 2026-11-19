"""Find where each lyric line is in a model's emissions, by CTC forced alignment.

Emissions are per-frame log-probabilities over a model's alphabet, with token 0
the CTC blank. Each line's words are token ids. The tokens of all lines are
joined into one sequence, and a Viterbi search finds the best path of that
sequence through the frames. A line runs from its first letter's first frame to
its last letter's last frame, and each word likewise from its own letters.

This module knows nothing about audio: spans are in frames, and `models` turns
them into seconds.
"""

from typing import NamedTuple

import torch

BLANK = 0  # every model's CTC blank
NO_LINE = -1  # owner of a token that belongs to no line, like a separator

Words = list[list[int]]  # a line's words, each as token ids
FrameSpan = tuple[int, int]  # a line's or word's first frame and the one after its last


class Alignment(NamedTuple):
    """Where each line, and each word of each line, is in the emissions."""

    lines: list[FrameSpan | None]  # None for a line with no tokens
    words: list[list[FrameSpan | None]]  # per line, None for a word with no tokens


def align(
    emissions: torch.Tensor,
    lines: list[Words],
    sep: int | None = None,
    star: float | None = None,
    star_words: bool = False,
) -> Alignment:
    """Time each line and word by forced alignment of its tokens to the emissions.

    Returns each line's frames, or None for lines with no tokens, and each of its
    words' frames, likewise. `sep` goes between words and at both ends. With
    `star`, an optional garbage token whose log-prob is -`star` on every frame goes
    between lines (or with `star_words`, between words) and at both ends, so
    singing that isn't in the lyrics has somewhere to go.
    """
    garbage = None
    if star is not None:
        garbage = emissions.shape[1]  # a new last column
        column = torch.full((len(emissions), 1), -star)
        emissions = torch.cat([emissions, column], 1)

    tokens, owners, word_owners = token_sequence(lines, sep, garbage, star_words)
    if not tokens:
        return Alignment([None] * len(lines), [[None] * len(w) for w in lines])
    optional = [t == garbage for t in tokens]
    frames = viterbi(emissions, tokens, optional).tolist()
    return Alignment(
        line_spans(frames, owners, len(lines)),
        word_spans(frames, owners, word_owners, lines),
    )


def token_sequence(
    lines: list[Words], sep: int | None, garbage: int | None, star_words: bool
) -> tuple[list[int], list[int], list[int]]:
    """Join the lines' tokens into one sequence for the search.

    Returns the tokens and, for each one, the index of the line it belongs to and
    of its word in that line, both `NO_LINE` for separators and garbage. With `sep`
    and garbage between words, `[["hi"], ["yo", "yo"]]` becomes
    `| * h i | * y o | * y o | *`. With no letters at all, all three lists are empty.
    """
    tokens: list[int] = []
    owners: list[int] = []
    word_owners: list[int] = []

    def add(token: int, owner: int = NO_LINE, word: int = NO_LINE) -> None:
        tokens.append(token)
        owners.append(owner)
        word_owners.append(word)

    for i, words in enumerate(lines):
        if not words:
            continue
        if garbage is not None and not star_words:
            add(garbage)
        for j, word in enumerate(words):
            if sep is not None:
                add(sep)
            if garbage is not None and star_words:
                add(garbage)
            for token in word:
                add(token, i, j)
    if not tokens:
        return [], [], []

    if sep is not None:
        add(sep)
    if garbage is not None:
        add(garbage)
    return tokens, owners, word_owners


def line_spans(frames: list[int], owners: list[int], n: int) -> list[FrameSpan | None]:
    """Return each line's frames, from its first letter's to just past its last's."""
    spans: list[FrameSpan | None] = [None] * n
    for frame, k in enumerate(frames):
        if k < 0 or (line := owners[k]) == NO_LINE:
            continue
        span = spans[line]
        spans[line] = (span[0] if span else frame, frame + 1)
    return spans


def word_spans(
    frames: list[int], owners: list[int], word_owners: list[int], lines: list[Words]
) -> list[list[FrameSpan | None]]:
    """Return each line's words' frames, from first letter's to just past last's."""
    spans: list[list[FrameSpan | None]] = [[None] * len(w) for w in lines]
    for frame, k in enumerate(frames):
        if k < 0 or (line := owners[k]) == NO_LINE:
            continue
        words, word = spans[line], word_owners[k]
        span = words[word]
        words[word] = (span[0] if span else frame, frame + 1)
    return spans


def viterbi(
    emissions: torch.Tensor, tokens: list[int], optional: list[bool]
) -> torch.Tensor:
    """Return the token index each frame is aligned to on the best CTC path, or -1.

    Tokens marked optional may take no frames; no two may be adjacent. Unlike
    torchaudio's `forced_align`, this finds the best path even when scores tie, as a
    constant garbage column makes them do.
    """
    # states alternate blank, token, blank, ..., token, blank; token k is state 2k+1
    n, size = len(tokens), 2 * len(tokens) + 1
    labels = torch.full((size,), BLANK)
    labels[1::2] = torch.tensor(tokens)
    allowed = allowed_steps(tokens, optional)

    e = emissions.double()  # long songs' sums need double to compare exactly
    score = torch.full((size,), -torch.inf, dtype=e.dtype)
    # start on the first blank or token, or past an optional first token
    starts = [0, 1] + ([2, 3] if optional[0] and n > 1 else [])
    score[starts] = e[0, labels[starts]]

    def arriving(step: int) -> torch.Tensor:
        """Each state's score if entered from `step` states back, -inf if not allowed."""
        before = torch.cat([score.new_full((step,), -torch.inf), score])[:size]
        return torch.where(allowed[step], before, -torch.inf)

    steps = torch.zeros((len(e), size), dtype=torch.int8)  # how far each state came
    for t in range(1, len(e)):
        best, steps[t] = torch.stack([arriving(m) for m in range(len(allowed))]).max(0)
        score = best + e[t, labels]

    # end on the last blank or token, or before an optional last token
    ends = [size - 1, size - 2] + (
        [size - 3, size - 4] if optional[-1] and n > 1 else []
    )
    state = max(ends, key=lambda i: score[i].item())
    states = torch.empty(len(e), dtype=torch.long)
    for t in range(len(e) - 1, -1, -1):
        states[t] = state
        state -= int(steps[t, state])
    return torch.where(states % 2 == 1, states // 2, -1)


def allowed_steps(tokens: list[int], optional: list[bool]) -> list[torch.Tensor]:
    """Return which moves the search may make between frames.

    The search walks a chain of states, a blank between every two tokens and at
    both ends. On each frame it can stay put or move ahead by up to 4 states.
    `allowed[m][s]` says whether state `s` may be entered from state `s - m`:

    - 0 or 1: always, to stay on a state or go to the next one.
    - 2: from a token straight to the next, over the blank between them, unless
      the two are the same letter (CTC needs a blank to repeat one).
    - 2 to 4: past an optional token, along with its blanks, so it takes no
      frames.
    """
    size = 2 * len(tokens) + 1
    allowed = [torch.ones(size, dtype=torch.bool) for _ in range(2)] + [
        torch.zeros(size, dtype=torch.bool) for _ in range(3)
    ]
    for k, (token, opt) in enumerate(zip(tokens, optional)):
        s = 2 * k + 1
        # from the previous token, over the blank between different tokens
        if k and token != tokens[k - 1]:
            allowed[2][s] = True
        if opt:
            allowed[2][s + 1] = True  # blank to blank, skipping this token
            if k:
                allowed[3][s + 1] = True  # previous token to the blank after this one
            if k + 1 < len(tokens):
                allowed[3][s + 2] = True  # blank before this one to the next token
                if k and tokens[k + 1] != tokens[k - 1]:
                    allowed[4][s + 2] = True  # previous token straight to the next one
    return allowed
