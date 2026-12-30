"""The token index: the lockstep walk, its cache, and what it refuses to conflate."""

from __future__ import annotations

from stencil.fsm.dfa import compile_pattern
from stencil.index import DEAD, TokenIndex
from stencil.vocab import Vocabulary


def build(pattern: str, pieces: list[str]) -> TokenIndex:
    return TokenIndex(compile_pattern(pattern), Vocabulary.from_strings(pieces))


def test_a_token_spanning_several_bytes_is_checked_end_to_end() -> None:
    """The whole reason a byte DFA needs a token layer at all."""
    index = build(r"ab", ["a", "b", "ab", "abc", "ba"])
    allowed = index.allowed(index.start)
    assert {2, 0} <= allowed.keys()  # 'ab' and 'a' both fit
    assert index.advance(index.start, 3) == DEAD, "'abc' overshoots the pattern"
    assert index.advance(index.start, 4) == DEAD, "'ba' is the wrong order"


def test_stopping_and_continuing_are_separate_questions() -> None:
    """`{"name":"Ada"` is a valid prefix and an invalid document.

    Folding EOS into the allowed set is how a decoder emits a truncated object,
    so `allowed()` never contains it and `may_stop()` answers separately.
    """
    index = build(r"ab+", ["a", "b"])
    state = index.advance(index.start, 0)
    assert not index.may_stop(state), "after 'a' the pattern still needs a 'b'"
    state = index.advance(state, 1)
    assert index.may_stop(state)
    assert index.allowed(state), "may_stop does not mean nothing may follow"


def test_a_terminal_state_ends_generation() -> None:
    index = build(r"ab", ["a", "b"])
    state = index.advance(index.advance(index.start, 0), 1)
    assert index.may_stop(state)
    assert index.is_terminal(state), "nothing can follow, so generation is over"


def test_states_are_built_once_and_reused() -> None:
    """Laziness is a load-bearing decision, so the evidence for it is asserted."""
    index = build(r"[ab]+", ["a", "b", "ab"])
    for _ in range(50):
        index.allowed(index.start)
    assert index.stats.states_built == 1
    assert index.stats.hit_rate > 0.9


def test_prefetch_reaches_every_live_state() -> None:
    index = build(r"a[bc]d", ["a", "b", "c", "d"])
    index.prefetch()
    assert index.cached_states() == index.dfa.state_count


def test_the_lockstep_walk_prunes_dead_prefixes() -> None:
    """The optimisation, measured rather than asserted.

    A vocabulary of long tokens sharing a dead prefix should cost roughly one
    trie node, not one per token: the DFA kills the shared prefix once.
    """
    pieces = ["a"] + [f"zzz{i:03d}" for i in range(200)]
    index = build(r"a+", pieces)
    index.allowed(index.start)
    assert index.stats.trie_nodes_visited < 5, (
        "200 tokens sharing the dead prefix 'z' should be pruned in one step"
    )


def test_the_two_build_strategies_agree_exactly() -> None:
    """The dispatch is an optimisation, so it must be invisible.

    `_build_by_scan` and `_build_by_trie` answer the same question by different
    routes; if they ever disagree, the index is wrong for whichever states the
    heuristic happens to send down the faster path -- a bug that would show up
    as rare, schema-dependent invalid output and nothing else.
    """
    pieces = ["a", "b", "ab", "abc", '"', "x", "1", "12", "\\", "\\n", "é", "  "]
    vocab = Vocabulary.from_strings(pieces)
    for pattern in (r'"[^"]*"', r"[a-z]{2,4}", r'"([^"\\]|\\.)*"', r"(ab|abc)+", r"[0-9]+"):
        index = TokenIndex(compile_pattern(pattern), vocab)
        for state in range(index.dfa.state_count):
            assert index._build_by_trie(state) == index._build_by_scan(state), (
                f"strategies disagreed for {pattern!r} in state {state}"
            )


def test_scan_and_trie_use_the_same_canonical_text_tokens() -> None:
    # The literal spelling of EOS is also available as an ordinary token.
    pieces = ["<eos>", "<eos>", "a", "a", "<pad>", "", "\n"]
    for specials in ([0, 4], [4]):
        vocab = Vocabulary.from_strings(pieces, eos_id=0, specials=specials)
        index = TokenIndex(compile_pattern(r".{5}"), vocab)
        scanned = index._build_by_scan(index.start)
        assert set(scanned) == {1, 2}
        assert scanned == index._build_by_trie(index.start)
        assert index.stats.tokens_scanned == 3  # newline was tried but rejected by dot


def test_the_wholesale_shortcut_is_only_armed_where_it_can_fire() -> None:
    """A self-looping string body arms it; a length-counting chain does not.

    `maxLength` replaces the self-loop with a chain of counting states, and
    testing for a shortcut that cannot fire costs a 256-bit AND at every one of
    a third of a million trie nodes.
    """
    vocab = Vocabulary.from_strings(["a", "b", "ab", '"'])
    looping = TokenIndex(compile_pattern(r'"[^"]*"'), vocab)
    counting = TokenIndex(compile_pattern(r'"[^"]{0,8}"'), vocab)
    assert any(m is not None for m in looping._wholesale_masks())
    assert all(m is None for m in counting._wholesale_masks())
