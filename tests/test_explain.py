"""Explanations: the difference between a debuggable decoder and a mysterious one."""

from __future__ import annotations

from stencil.explain import describe_bytes, describe_state, explain_token, trace, why_stuck
from stencil.guide import Stencil
from stencil.vocab import Vocabulary

SCHEMA = {
    "type": "object",
    "properties": {"age": {"type": "integer"}},
    "required": ["age"],
}


def test_a_blocked_token_names_the_byte_that_died(vocab: Vocabulary) -> None:
    """ "Blocked" is useless; "blocked at byte 0, which must be a digit" is not."""
    stencil = Stencil.from_schema(SCHEMA, vocab)
    generation = stencil.start()
    for piece in (b"{", b'"', b"age", b'"', b":"):
        generation.accept(next(t for t in generation.allowed() if vocab.bytes_of(t) == piece))

    true_id = next(t for t in range(len(vocab)) if vocab.bytes_of(t) == b"true")
    verdict = explain_token(generation, true_id)
    assert not verdict.allowed
    assert verdict.failing_byte == ord("t")
    assert verdict.consumed == b""
    assert "blocked at byte 0" in verdict.reason


def test_a_token_that_dies_partway_reports_how_far_it_got(vocab: Vocabulary) -> None:
    """The interesting case: a token whose *first* bytes were fine.

    This is what makes a byte-level engine necessary, and what a token-level
    explanation could not tell you.
    """
    stencil = Stencil.from_regex(r"ab", Vocabulary.from_strings(["abc", "ab", "a"]))
    generation = stencil.start()
    verdict = explain_token(generation, 0)  # 'abc'
    assert not verdict.allowed
    assert verdict.consumed == b"ab", "the first two bytes were legal"
    assert verdict.failing_byte == ord("c")


def test_an_allowed_token_reports_where_it_lands(vocab: Vocabulary) -> None:
    stencil = Stencil.from_schema(SCHEMA, vocab)
    generation = stencil.start()
    token = next(t for t in generation.allowed() if vocab.bytes_of(t) == b"{")
    verdict = explain_token(generation, token)
    assert verdict.allowed
    assert verdict.next_state is not None
    assert "allowed" in verdict.reason


def test_a_state_description_says_what_is_expected(vocab: Vocabulary) -> None:
    stencil = Stencil.from_schema(SCHEMA, vocab)
    described = describe_state(stencil, stencil.initial_state())
    assert "'{'" in str(described)
    assert "must continue" in str(described)
    assert 0.0 < described.blocked_fraction < 1.0


def test_the_trace_covers_every_accepted_token(vocab: Vocabulary) -> None:
    stencil = Stencil.from_schema(SCHEMA, vocab)
    generation = stencil.start()
    for _ in range(4):
        generation.accept(next(iter(generation.allowed())))
    assert len(trace(generation)) == len(generation.tokens) + 1


def test_being_stuck_is_diagnosed_as_a_vocabulary_mismatch() -> None:
    """A minimised DFA cannot dead-end, so a stuck generation means something else.

    Namely: the constraint demands bytes this vocabulary cannot spell. Saying so
    beats looping forever or blaming the model.
    """
    stencil = Stencil.from_regex(r"xyz", Vocabulary.from_strings(["a", "b"]))
    assert "vocabulary/constraint mismatch" in why_stuck(stencil.start())


def test_byte_sets_are_rendered_as_ranges_not_hex_soup() -> None:
    assert describe_bytes(frozenset(range(0x30, 0x3A))) == "'0'-'9'"
    assert describe_bytes(frozenset({0x0A})) == r"'\n'"
    assert "any byte except" in describe_bytes(frozenset(range(256)) - {ord('"')})
    assert describe_bytes(frozenset()) == "nothing (dead state)"
