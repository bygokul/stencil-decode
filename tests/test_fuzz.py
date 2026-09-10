"""Differential fuzzing: the claim that this engine is *correct*.

A constrained decoder makes two promises, and both are falsifiable:

**Soundness** -- it never permits a token that makes the output invalid.
**Completeness** -- it never blocks a token that would have been fine.

Soundness alone is trivial to achieve (block everything). Completeness alone is
trivial too (block nothing). Only together do they mean anything, and only a
differential test against an independent oracle can check them, because a test
written from the same mental model as the implementation shares its bugs.

The oracle is Python's own `re` module, run on bytes with `fullmatch`. It was
written by other people, decades ago, from the same specification -- which is
exactly the independence needed.
"""

from __future__ import annotations

import functools
import json
import re

from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from stencil.fsm.dfa import CompileError, compile_pattern
from stencil.fsm.parser import RegexError
from stencil.guide import Stencil
from stencil.schema import compile_schema, schema_to_regex
from stencil.vocab import Vocabulary


@functools.cache
def _single_byte_vocab() -> Vocabulary:
    """One token per byte: the vocabulary that can spell anything.

    Built once and cached -- the trie is the expensive part, and hypothesis will
    ask for it hundreds of times.
    """
    return Vocabulary.from_mapping(
        {i: bytes([i]) for i in range(256)} | {256: b""}, eos_id=256, specials=[256]
    )


SLOW = settings(
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)


# --- a generator for patterns this engine claims to support ----------------

_ATOMS = st.sampled_from(
    ["a", "b", "c", "0", "1", "-", ".", "[abc]", "[^abc]", r"\d", r"\w", r"[a-c]", r"\."]
)


def _patterns(depth: int = 3) -> st.SearchStrategy[str]:
    if depth == 0:
        return _ATOMS
    inner = _patterns(depth - 1)
    return st.one_of(
        _ATOMS,
        st.tuples(inner, inner).map(lambda p: p[0] + p[1]),
        st.tuples(inner, inner).map(lambda p: f"({p[0]}|{p[1]})"),
        inner.map(lambda p: f"({p})*"),
        inner.map(lambda p: f"({p})+"),
        inner.map(lambda p: f"({p})?"),
        st.tuples(inner, st.integers(0, 3), st.integers(0, 3)).map(
            lambda t: f"({t[0]}){{{min(t[1], t[2])},{max(t[1], t[2])}}}"
        ),
    )


_SUBJECTS = st.text(alphabet="abc01-.", min_size=0, max_size=8)


@given(pattern=_patterns(), subject=_SUBJECTS)
@SLOW
def test_the_dfa_agrees_with_python_re(pattern: str, subject: str) -> None:
    """The core differential property: same language, independently implemented."""
    try:
        dfa = compile_pattern(pattern)
    except (RegexError, CompileError):
        assume(False)
        return
    try:
        oracle = re.compile(pattern.encode(), re.DOTALL if False else 0)
    except re.error:
        assume(False)
        return

    data = subject.encode()
    assert dfa.matches(data) == bool(oracle.fullmatch(data)), (
        f"disagreement on {pattern!r} vs {subject!r}"
    )


@given(pattern=_patterns(), subject=_SUBJECTS)
@SLOW
def test_prefix_acceptance_is_consistent_with_matching(pattern: str, subject: str) -> None:
    """`is_prefix` must be implied by `matches`, and by any extension of it.

    This is the property the whole decoder rests on: generation only ever holds
    a *partial* string, so if `is_prefix` were ever false for something that
    later matches, the decoder would refuse to produce valid output.
    """
    try:
        dfa = compile_pattern(pattern)
    except (RegexError, CompileError):
        assume(False)
        return
    data = subject.encode()
    if dfa.matches(data):
        assert dfa.is_prefix(data)
    for cut in range(len(data)):
        if dfa.matches(data):
            assert dfa.is_prefix(data[:cut]), "a prefix of a match must be a prefix"


# --- the token layer -------------------------------------------------------


@given(pattern=_patterns(), subject=_SUBJECTS)
@SLOW
def test_the_index_is_sound_every_allowed_token_keeps_a_valid_prefix(
    pattern: str, subject: str
) -> None:
    """Soundness: nothing the index allows can break the prefix property."""
    vocab = _single_byte_vocab()
    try:
        stencil = Stencil.from_regex(pattern, vocab)
    except (RegexError, CompileError):
        assume(False)
        return

    generation = stencil.start()
    for byte in subject.encode():
        allowed = generation.allowed()
        if byte not in allowed:
            break
        generation.accept(byte)
        assert stencil.accepts_prefix(generation.data), (
            f"index allowed a token that broke the prefix property: {generation.data!r}"
        )


@given(pattern=_patterns())
@SLOW
def test_the_index_is_complete_it_blocks_nothing_a_brute_force_walk_allows(
    pattern: str,
) -> None:
    """Completeness, checked against the naive implementation the trie replaces.

    The lockstep trie walk is an optimisation. If it ever disagrees with walking
    each token's bytes one at a time, the optimisation is wrong -- and this is
    the only test that would catch it.
    """
    pieces = ["a", "b", "c", "ab", "abc", "0", "01", "-", ".", "aa", "cc", "bc"]
    vocab = Vocabulary.from_strings(pieces)
    try:
        stencil = Stencil.from_regex(pattern, vocab)
    except (RegexError, CompileError):
        assume(False)
        return

    for state in range(stencil.dfa.state_count):
        fast = stencil.allowed(state)
        brute = {
            token_id: end
            for token_id in range(len(pieces))
            if (end := stencil.dfa.walk(state, vocab.bytes_of(token_id))) is not None
        }
        assert fast == brute, f"trie walk disagreed with brute force in state {state}"


# --- schemas ---------------------------------------------------------------

_SCALARS = st.sampled_from(
    [
        {"type": "string"},
        {"type": "integer"},
        {"type": "number"},
        {"type": "boolean"},
        {"type": "null"},
        {"type": "string", "enum": ["red", "green"]},
        {"type": "string", "format": "date"},
    ]
)


def _schemas(depth: int = 2) -> st.SearchStrategy[dict]:
    if depth == 0:
        return _SCALARS
    inner = _schemas(depth - 1)
    objects = st.dictionaries(
        st.sampled_from(["a", "b", "name", "id"]), inner, min_size=1, max_size=3
    ).map(lambda props: {"type": "object", "properties": props, "required": list(props)})
    arrays = inner.map(lambda item: {"type": "array", "items": item})
    return st.one_of(_SCALARS, objects, arrays)


@given(schema=_schemas())
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_anything_the_automaton_accepts_is_valid_json(schema: dict) -> None:
    """Walk the DFA greedily and check the result parses.

    Not a proof, but it is the end-to-end claim in the form a user cares about:
    output that reaches an accepting state is a real document, not merely a
    string the regex happened to like.
    """
    dfa = compile_schema(schema)
    data = _shortest_accepted(dfa)
    assert data is not None, f"no accepting path for {schema!r}"
    json.loads(data)  # raises if the automaton produced non-JSON


@given(schema=_schemas())
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_the_schema_regex_and_python_re_agree_on_the_shortest_output(schema: dict) -> None:
    """The emitted pattern is checked against `re` as well as against the DFA.

    Two independent things could be wrong -- the schema-to-regex translation and
    the regex-to-DFA compiler -- and this pins them to each other.
    """
    pattern = schema_to_regex(schema)
    dfa = compile_schema(schema)
    data = _shortest_accepted(dfa)
    assert data is not None
    assert re.fullmatch(pattern.encode(), data), (
        f"DFA accepted {data!r} but `re` did not, for {pattern!r}"
    )


def _shortest_accepted(dfa, limit: int = 200) -> bytes | None:
    """Breadth-first search for the shortest string the DFA accepts."""
    seen = {dfa.start}
    queue: list[tuple[int, bytes]] = [(dfa.start, b"")]
    while queue and len(seen) < limit * 10:
        state, prefix = queue.pop(0)
        if state in dfa.accepting:
            return prefix
        if len(prefix) > limit:
            continue
        for byte, target in sorted(dfa.transitions[state].items()):
            if target not in seen:
                seen.add(target)
                queue.append((target, prefix + bytes([byte])))
    return None
