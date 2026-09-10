"""Why was that token blocked?

A constrained decoder that silently masks 149,000 of 150,000 tokens is very hard
to debug when it masks the wrong one. The failure looks like a model problem --
generation stalls, or the output is oddly stilted -- when the actual cause is a
schema that says something slightly different from what its author meant.

So every decision here is explainable after the fact: given a token, this module
replays it one byte at a time against the automaton and reports exactly which
byte died and which bytes would have been legal instead. That turns "the model
won't produce a closing brace" into "byte 3 of ` }` is `}`, but this state only
accepts `,` or a digit, because `age` has been opened and not yet given a value".
"""

from __future__ import annotations

from dataclasses import dataclass

from stencil.fsm.dfa import DFA
from stencil.guide import Generation, Stencil

#: Long byte sets are summarised rather than listed: "any of 254 bytes" is more
#: informative than four lines of hex.
_SUMMARY_THRESHOLD = 12


@dataclass(slots=True, frozen=True)
class TokenExplanation:
    """The verdict on one candidate token, with the evidence behind it."""

    token_id: int
    token_bytes: bytes
    allowed: bool
    #: The leading bytes of the token that the automaton did accept.
    consumed: bytes
    #: The first byte that had no transition, when the token was rejected.
    failing_byte: int | None
    #: What that position would have accepted instead.
    expected: frozenset[int]
    next_state: int | None

    @property
    def reason(self) -> str:
        if self.allowed:
            return (
                f"allowed: all {len(self.token_bytes)} byte(s) have transitions, "
                f"ending in state {self.next_state}"
            )
        assert self.failing_byte is not None
        position = len(self.consumed)
        return (
            f"blocked at byte {position} ({_show_byte(self.failing_byte)}); "
            f"after {self.consumed!r} this state accepts {describe_bytes(self.expected)}"
        )

    def __str__(self) -> str:
        verdict = "ALLOW" if self.allowed else "BLOCK"
        return f"{verdict} {self.token_id:>7} {self.token_bytes!r:<20} {self.reason}"


@dataclass(slots=True, frozen=True)
class StateDescription:
    """What the automaton is waiting for, in one place."""

    state: int
    expected: frozenset[int]
    may_stop: bool
    allowed_token_count: int
    vocab_size: int

    @property
    def blocked_fraction(self) -> float:
        return 1.0 - (self.allowed_token_count / self.vocab_size) if self.vocab_size else 0.0

    def __str__(self) -> str:
        stop = "may stop here" if self.may_stop else "must continue"
        return (
            f"state {self.state}: expects {describe_bytes(self.expected)}; {stop}; "
            f"{self.allowed_token_count:,} of {self.vocab_size:,} tokens allowed "
            f"({self.blocked_fraction:.1%} blocked)"
        )


def explain_token(generation: Generation, token_id: int) -> TokenExplanation:
    """Replay ``token_id`` byte by byte against the current state."""
    return explain_token_at(generation.stencil, generation.state, token_id)


def explain_token_at(stencil: Stencil, state: int, token_id: int) -> TokenExplanation:
    data = stencil.vocab.bytes_of(token_id)
    dfa = stencil.dfa
    current = state
    for offset, byte in enumerate(data):
        nxt = dfa.step(current, byte)
        if nxt is None:
            return TokenExplanation(
                token_id=token_id,
                token_bytes=data,
                allowed=False,
                consumed=data[:offset],
                failing_byte=byte,
                expected=dfa.allowed_bytes(current),
                next_state=None,
            )
        current = nxt
    return TokenExplanation(
        token_id=token_id,
        token_bytes=data,
        allowed=True,
        consumed=data,
        failing_byte=None,
        expected=dfa.allowed_bytes(current),
        next_state=current,
    )


def describe_state(stencil: Stencil, state: int) -> StateDescription:
    return StateDescription(
        state=state,
        expected=stencil.dfa.allowed_bytes(state),
        may_stop=stencil.may_stop(state),
        allowed_token_count=len(stencil.allowed(state)),
        vocab_size=len(stencil.vocab),
    )


def why_stuck(generation: Generation) -> str:
    """Diagnose a generation that has no legal continuation.

    This should be impossible -- the DFA is minimised, so every reachable state
    can still reach an accepting one -- which is exactly why it is worth
    reporting loudly rather than looping forever. In practice it means the
    vocabulary cannot spell what the constraint demands: a schema requiring a
    literal the tokenizer has no way to produce.
    """
    described = describe_state(generation.stencil, generation.state)
    if described.allowed_token_count:
        return f"not stuck; {described}"
    needed = describe_bytes(described.expected)
    return (
        f"no token can continue {generation.text!r}. The automaton wants {needed}, but no "
        f"token in the {len(generation.stencil.vocab):,}-token vocabulary starts with a byte "
        f"it accepts. This is a vocabulary/constraint mismatch, not a model failure."
    )


def trace(generation: Generation) -> list[StateDescription]:
    """Replay the accepted tokens and describe the state after each one."""
    stencil = generation.stencil
    state = stencil.initial_state()
    out = [describe_state(stencil, state)]
    for token_id in generation.tokens:
        state = stencil.advance(state, token_id)
        out.append(describe_state(stencil, state))
    return out


# --- rendering -------------------------------------------------------------


def describe_bytes(allowed: frozenset[int]) -> str:
    """Render a byte set the way a person reads it: ranges, not 254 hex pairs."""
    if not allowed:
        return "nothing (dead state)"
    if len(allowed) > 256 - _SUMMARY_THRESHOLD:
        excluded = frozenset(range(256)) - allowed
        return f"any byte except {_render_ranges(sorted(excluded))}"
    if len(allowed) > _SUMMARY_THRESHOLD:
        return f"{len(allowed)} bytes: {_render_ranges(sorted(allowed))}"
    return _render_ranges(sorted(allowed))


def _render_ranges(values: list[int]) -> str:
    groups: list[tuple[int, int]] = []
    for value in values:
        if groups and value == groups[-1][1] + 1:
            groups[-1] = (groups[-1][0], value)
        else:
            groups.append((value, value))
    parts = [
        _show_byte(lo) if lo == hi else f"{_show_byte(lo)}-{_show_byte(hi)}" for lo, hi in groups
    ]
    return " ".join(parts)


def _show_byte(byte: int) -> str:
    if 0x20 <= byte < 0x7F:
        return repr(chr(byte))
    return {0x09: r"'\t'", 0x0A: r"'\n'", 0x0D: r"'\r'"}.get(byte, f"0x{byte:02x}")


def render_table(generation: Generation, token_ids: list[int]) -> str:
    """One line per candidate token -- what a sampler saw and why."""
    return "\n".join(str(explain_token(generation, t)) for t in token_ids)


def _dfa_summary(dfa: DFA) -> str:  # pragma: no cover - used by the CLI
    edges = sum(len(t) for t in dfa.transitions)
    return f"{dfa.state_count} states, {edges} byte transitions, {len(dfa.accepting)} accepting"


__all__ = [
    "StateDescription",
    "TokenExplanation",
    "describe_bytes",
    "describe_state",
    "explain_token",
    "explain_token_at",
    "render_table",
    "trace",
    "why_stuck",
]
