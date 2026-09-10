"""The regex parser: what it accepts, and what it refuses to pretend to support."""

from __future__ import annotations

import pytest

from stencil.fsm.parser import ByteSet, Concat, RegexError, parse


def test_a_multibyte_literal_becomes_several_byte_steps() -> None:
    """The reason the engine is byte-level at all.

    `é` is two bytes, so it is two mandatory transitions -- and a BPE token may
    end between them. An automaton over code points could not express that.
    """
    node = parse("é")
    assert isinstance(node, Concat)
    assert [sorted(p.allowed) for p in node.parts if isinstance(p, ByteSet)] == [[0xC3], [0xA9]]


def test_dot_excludes_newline_like_every_other_engine() -> None:
    node = parse(".")
    assert isinstance(node, ByteSet)
    assert 0x0A not in node.allowed
    assert len(node.allowed) == 255


def test_negated_class_covers_the_whole_byte_range() -> None:
    node = parse("[^a]")
    assert isinstance(node, ByteSet)
    assert len(node.allowed) == 255
    assert ord("a") not in node.allowed


def test_a_literal_brace_is_not_a_bound(kind: None = None) -> None:
    """JSON patterns contain `{`, and `{x}` is not a repetition."""
    assert parse(r"\{x\}") is not None
    assert parse("a{b}") is not None


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("(?=a)", "lookahead"),
        ("(?!a)", "negative lookahead"),
        (r"a\1", "backreference"),
        ("a*?", "lazy/possessive"),
        ("a*+", "lazy/possessive"),
        (r"a\b", "anchor"),
        ("[z-a]", "reversed range"),
        ("[]", "unterminated"),  # `]` first is a literal `]`, as in POSIX and `re`
        (r"[^\x00-\xff]", "at least one byte"),
        ("(a", "expected ')'"),
        ("a)", "unbalanced"),
        ("*a", "nothing to repeat"),
        ("a{3,1}", "upper bound below"),
    ],
)
def test_non_regular_or_malformed_constructs_are_refused(pattern: str, expected: str) -> None:
    """Each refusal names *why*, because "invalid pattern" helps nobody.

    The non-regular ones matter most: a backreference cannot be compiled to a
    DFA at all, so accepting it would mean quietly enforcing something weaker
    than what the caller wrote.
    """
    with pytest.raises(RegexError) as exc:
        parse(pattern)
    assert expected in str(exc.value)


def test_a_leading_bracket_in_a_class_is_a_literal() -> None:
    """`[]]` is a class containing `]`, matching POSIX and Python's `re`."""
    node = parse("[]]")
    assert isinstance(node, ByteSet)
    assert node.allowed == frozenset({ord("]")})


def test_unicode_escapes_expand_to_utf8_bytes() -> None:
    node = parse(r"é")
    assert isinstance(node, Concat)
    assert [sorted(p.allowed)[0] for p in node.parts if isinstance(p, ByteSet)] == [0xC3, 0xA9]
