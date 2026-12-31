"""The runtime: masks, generation, and the errors that must not be swallowed."""

from __future__ import annotations

import json

import pytest

from stencil.guide import ConstraintViolation, Stencil
from stencil.vocab import Vocabulary

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}


def _distance_to_accept(stencil: Stencil) -> dict[int, int]:
    """Steps from each state to the nearest accepting one, over byte edges."""
    backwards: dict[int, set[int]] = {}
    for state, edges in enumerate(stencil.dfa.transitions):
        for target in edges.values():
            backwards.setdefault(target, set()).add(state)
    distance = {s: 0 for s in stencil.dfa.accepting}
    frontier = list(stencil.dfa.accepting)
    while frontier:
        state = frontier.pop(0)
        for previous in backwards.get(state, ()):
            if previous not in distance:
                distance[previous] = distance[state] + 1
                frontier.append(previous)
    return distance


def test_a_completion_always_exists_from_every_reachable_state(vocab: Vocabulary) -> None:
    """No masked choice can ever paint generation into a corner.

    This is what minimisation buys: states from which no accepting state is
    reachable are removed, so "the model got stuck" cannot be caused by the
    constraint. It can only be caused by a vocabulary that cannot spell what the
    constraint wants, which is a different bug with a different message.
    """
    stencil = Stencil.from_schema(SCHEMA, vocab)
    distance = _distance_to_accept(stencil)
    assert len(distance) == stencil.state_count, "every state must be able to finish"


def test_a_walk_that_aims_at_completion_produces_valid_json(vocab: Vocabulary) -> None:
    stencil = Stencil.from_schema(SCHEMA, vocab)
    distance = _distance_to_accept(stencil)
    generation = stencil.start()
    for _ in range(300):
        if generation.stencil.is_terminal(generation.state):
            break
        allowed = generation.allowed()
        assert allowed, why_not(generation)
        generation.accept(min(allowed, key=lambda t: distance[allowed[t]]))
    assert generation.may_stop()
    json.loads(generation.text)


@pytest.mark.parametrize("prefer", ["", "{}", '"', "0123456789", "Ada", "\\"])
def test_no_adversarial_walk_can_ever_leave_a_valid_prefix(vocab: Vocabulary, prefer: str) -> None:
    """The promise of the library, stated the way it is actually used.

    A sampler picks whatever it likes *inside the mask*, including the most
    perverse choice available. Every such walk must still be a valid prefix of
    the schema at every step -- which is strictly stronger than "the final
    output parses", and is the property a streaming consumer depends on.
    """
    stencil = Stencil.from_schema(SCHEMA, vocab)
    generation = stencil.start()
    for _ in range(120):
        allowed = generation.allowed()
        if not allowed:
            break
        token = max(
            allowed, key=lambda t: sum(ch in prefer.encode() for ch in stencil.vocab.bytes_of(t))
        )
        generation.accept(token)
        assert stencil.accepts_prefix(generation.data), generation.data
    assert stencil.accepts_prefix(generation.data)


def why_not(generation) -> str:
    from stencil.explain import why_stuck

    return why_stuck(generation)


def test_eos_is_blocked_until_the_output_is_complete(vocab: Vocabulary) -> None:
    stencil = Stencil.from_schema(SCHEMA, vocab)
    generation = stencil.start()
    generation.accept(next(iter(generation.allowed())))
    assert not generation.may_stop()
    with pytest.raises(ConstraintViolation, match="valid \\*prefix\\* but not a complete match"):
        generation.accept(vocab.eos_id)


@pytest.mark.parametrize("extra", [0, 1], ids=["text", "second-eos"])
def test_generation_rejects_tokens_after_eos(extra: int) -> None:
    vocab = Vocabulary.from_strings(["a", "<eos>"], eos_id=1)
    generation = Stencil.from_regex("a+", vocab).start().feed([0, 1])
    finished = generation.copy()

    with pytest.raises(ConstraintViolation, match="after EOS"):
        generation.accept(extra)

    assert generation == finished


def test_accepting_an_illegal_token_raises_rather_than_resetting(vocab: Vocabulary) -> None:
    """If this fires, the sampler ignored the mask -- which must not be hidden.

    Silently resetting the automaton would turn a caller's bug into subtly
    invalid output much later, with nothing pointing back at the cause.
    """
    stencil = Stencil.from_schema(SCHEMA, vocab)
    generation = stencil.start()
    illegal = next(
        t for t in range(len(vocab)) if t not in generation.allowed() and vocab.bytes_of(t)
    )
    with pytest.raises(ConstraintViolation, match="not permitted"):
        generation.accept(illegal)


def test_the_mask_blocks_everything_the_index_does(vocab: Vocabulary) -> None:
    stencil = Stencil.from_schema(SCHEMA, vocab)
    logits = [0.0] * vocab.size
    stencil.mask_into(stencil.initial_state(), logits, blocked=float("-inf"))
    allowed = set(stencil.allowed(stencil.initial_state()))
    for token_id, value in enumerate(logits):
        assert (value == 0.0) == (token_id in allowed), token_id


def test_the_bitmask_matches_the_mask(vocab: Vocabulary) -> None:
    stencil = Stencil.from_schema(SCHEMA, vocab)
    state = stencil.initial_state()
    bits = stencil.bitmask(state)
    assert sum(bits) == len(stencil.allowed(state))


def test_masks_allow_only_the_canonical_token_until_eos() -> None:
    vocab = Vocabulary.from_strings(["a", "a", "<eos>", "<pad>", ""], eos_id=2, specials=[3])
    generation = Stencil.from_regex(r".{5}", vocab).start()

    def check_mask(expected: list[int]) -> None:
        assert list(generation.bitmask()) == expected
        logits = [1.0] * vocab.size
        generation.mask_into(logits, blocked=0.0)
        assert logits == expected

    for _ in range(5):
        check_mask([1, 0, 0, 0, 0])
        with pytest.raises(ConstraintViolation, match="EOS"):
            generation.accept(2)
        generation.accept(0)

    check_mask([0, 0, 1, 0, 0])
    generation.accept(2)
    assert generation.stopped and generation.text == "aaaaa"


@pytest.mark.parametrize("backend", ["list", "numpy", "torch"])
@pytest.mark.parametrize("pattern", ["[ac]", "z"])
def test_sparse_mask_preserves_allowed_scores(backend: str, pattern: str) -> None:
    vocab = Vocabulary.from_strings(["a", "b", "c", "d", "e"])
    generation = Stencil.from_regex(pattern, vocab).start()
    scores = [1.25, -2.0, 3.75, 4.0, 5.0]
    logits = scores.copy()
    if backend == "torch":
        logits = pytest.importorskip("torch").tensor(scores)
    elif backend == "numpy":
        logits = pytest.importorskip("numpy").array(scores)

    generation.mask_into(logits)

    blocked = float("-inf")
    expected = [1.25, blocked, 3.75, blocked, blocked] if pattern == "[ac]" else [blocked] * 5
    assert list(logits) == expected


def test_choices_constrain_a_classifier_exactly(vocab: Vocabulary) -> None:
    """The case where constrained decoding is most obviously right.

    Asked for `positive` or `negative`, the model cannot answer "Positive!".
    """
    letters = Vocabulary.from_strings(
        [chr(c) for c in range(97, 123)] + ["positive", "negative", "pos", "!"], eos_id=None
    )
    stencil = Stencil.from_choices(["positive", "negative"], letters)
    assert stencil.accepts("positive")
    assert stencil.accepts("negative")
    assert not stencil.accepts("Positive!")
    assert not stencil.accepts("positive!")
    generation = stencil.start()
    assert all(
        b"p".startswith(letters.bytes_of(t)[:1]) or b"n".startswith(letters.bytes_of(t)[:1])
        for t in generation.allowed()
    )


def test_a_generation_can_be_forked_for_beam_search(vocab: Vocabulary) -> None:
    stencil = Stencil.from_schema(SCHEMA, vocab)
    generation = stencil.start()
    generation.accept(next(iter(generation.allowed())))
    fork = generation.copy()
    fork.accept(next(iter(fork.allowed())))
    assert len(fork.tokens) == len(generation.tokens) + 1
    assert fork.state != generation.state or fork.tokens != generation.tokens


def test_partial_utf8_renders_without_raising(vocab: Vocabulary) -> None:
    """A token can end mid-character, and `text` is a progress view.

    Raising there would make the common case -- printing what has been generated
    so far -- fail on any non-ASCII output.
    """
    stencil = Stencil.from_regex(r'"é"', vocab)
    generation = stencil.start()
    generation.accept(next(t for t in generation.allowed() if vocab.bytes_of(t) == b'"'))
    partial = next((t for t in generation.allowed() if vocab.bytes_of(t) == b"\xc3\xa9"), None)
    assert partial is not None
    assert generation.text == '"'
