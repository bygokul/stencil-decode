"""The runtime: what may be emitted next, and where that leaves us.

:class:`Stencil` is the compiled artefact -- schema or regex, plus a DFA, plus a
token index over one vocabulary. It is immutable, safe to share, and the thing
worth caching: compilation is the expensive step and it amortises across every
generation that uses the same schema.

:class:`Generation` is the mutable cursor for one output. It holds a DFA state
and the tokens accepted so far, and it is the object a sampling loop talks to.

The central design choice is that **stopping is a separate question from
continuing**. ``allowed()`` never includes EOS; ``may_stop()`` answers that
separately. Folding them together is how a decoder ends up emitting a
truncated-but-plausible object -- `{"name":"Ada"` is a legal *prefix* and an
illegal *document*, and only one of those is a valid place to stop.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableSequence, Sequence
from dataclasses import dataclass, field
from typing import Any

from stencil.fsm.dfa import DFA, compile_pattern
from stencil.index import DEAD, TokenIndex
from stencil.schema import JsonSchema, SchemaOptions, compile_schema, schema_to_regex
from stencil.vocab import Vocabulary


class ConstraintViolation(RuntimeError):
    """A token was accepted that the constraint does not permit.

    Raised rather than ignored: if this fires, either the sampler is not
    applying the mask or the mask is wrong, and both are bugs that must not be
    papered over by silently resetting the automaton.
    """


@dataclass(slots=True, frozen=True)
class Stencil:
    """A compiled constraint, bound to one vocabulary."""

    dfa: DFA
    index: TokenIndex
    #: The regex the constraint compiled to. Kept for `explain` and for the
    #: rather important ability to check by eye what you actually asked for.
    pattern: str
    source: str = "regex"

    # -- constructors ------------------------------------------------------

    @classmethod
    def from_regex(cls, pattern: str, vocab: Vocabulary) -> Stencil:
        dfa = compile_pattern(pattern)
        return cls(dfa, TokenIndex(dfa, vocab), pattern, "regex")

    @classmethod
    def from_schema(
        cls,
        schema: JsonSchema,
        vocab: Vocabulary,
        options: SchemaOptions | None = None,
    ) -> Stencil:
        pattern = schema_to_regex(schema, options)
        dfa = compile_schema(schema, options)
        return cls(dfa, TokenIndex(dfa, vocab), pattern, "schema")

    @classmethod
    def from_choices(cls, choices: Iterable[str], vocab: Vocabulary) -> Stencil:
        """Constrain output to one of a fixed set of strings.

        The classifier case, and the one where constrained decoding is most
        obviously correct: the model cannot answer "Positive!" when the options
        are `positive` and `negative`.
        """
        options = list(choices)
        if not options:
            raise ValueError("from_choices needs at least one choice")
        escaped = "|".join(
            "".join("\\" + c if c in r".^$*+?()[]{}|\\/" else c for c in choice)
            for choice in options
        )
        return cls.from_regex(f"({escaped})", vocab)

    # -- properties --------------------------------------------------------

    @property
    def vocab(self) -> Vocabulary:
        return self.index.vocab

    @property
    def state_count(self) -> int:
        return self.dfa.state_count

    # -- stateless queries -------------------------------------------------

    def initial_state(self) -> int:
        return self.dfa.start

    def allowed(self, state: int) -> Mapping[int, int]:
        """Token ids legal in ``state``, mapped to the resulting state."""
        return self.index.allowed(state)

    def advance(self, state: int, token_id: int) -> int:
        nxt = self.index.advance(state, token_id)
        if nxt == DEAD:
            raise ConstraintViolation(
                f"token {token_id} ({self.vocab.bytes_of(token_id)!r}) is not permitted in "
                f"state {state}. Either the mask was not applied before sampling, or it was "
                f"applied to a different state than the one advanced."
            )
        return nxt

    def may_stop(self, state: int) -> bool:
        return self.index.may_stop(state)

    def is_terminal(self, state: int) -> bool:
        """Accepting, with nothing legal after it: generation is finished."""
        return self.index.is_terminal(state)

    # -- masks -------------------------------------------------------------

    def mask_into(self, state: int, logits: MutableSequence[float], *, blocked: float) -> None:
        """Set every disallowed position in ``logits`` to ``blocked``, in place.

        Works on a Python list, a numpy array or a 1-D torch tensor alike.

        Blank-then-restore rather than a loop over the vocabulary, because the
        loop is the wrong shape: a tight constraint allows a handful of tokens
        out of 150,000, so touching every position in Python costs ~5ms per
        sampled token -- more than the model's forward pass on small models. The
        blanking is one vectorised store and the restore is proportional to what
        is *allowed*, which is the small number.
        """
        width = len(logits)
        restore, ids = self.index.mask_plan(state, width, self.vocab.eos_id)
        if not restore:
            for token_id in ids:
                logits[token_id] = blocked
            return
        if hasattr(logits, "index_select"):
            # A scalar tensor index gives a view. Indexing with a list copies the scores.
            tensor: Any = logits
            kept = tensor[ids]
            tensor[:] = blocked
            tensor[ids] = kept
            return
        saved = [logits[t] for t in ids]
        try:
            # NumPy broadcasts a scalar across the slice. A plain list
            # rejects it, and the fallback is still one C-level store.
            logits[:] = blocked  # type: ignore[call-overload]
        except (TypeError, ValueError):
            logits[:] = [blocked] * width
        for token_id, value in zip(ids, saved, strict=True):
            logits[token_id] = value

    def bitmask(self, state: int) -> bytearray:
        """A 1-byte-per-token allow mask, for callers that want to do their own maths."""
        mask = bytearray(self.vocab.size)
        for token_id in self.index.allowed(state):
            if token_id < len(mask):
                mask[token_id] = 1
        eos = self.vocab.eos_id
        if self.may_stop(state) and eos is not None and eos < len(mask):
            mask[eos] = 1
        return mask

    # -- generation --------------------------------------------------------

    def start(self) -> Generation:
        return Generation(self, self.initial_state())

    def accepts(self, text: str | bytes) -> bool:
        """True when ``text`` is a complete match. Mostly for tests and sanity."""
        data = text.encode("utf-8") if isinstance(text, str) else text
        return self.dfa.matches(data)

    def accepts_prefix(self, text: str | bytes) -> bool:
        """True when ``text`` could still be extended into a match."""
        data = text.encode("utf-8") if isinstance(text, str) else text
        return self.dfa.is_prefix(data)


@dataclass(slots=True)
class Generation:
    """A cursor over one output: the DFA state plus the tokens accepted so far."""

    stencil: Stencil
    state: int
    tokens: list[int] = field(default_factory=list)
    stopped: bool = False

    # -- reading -----------------------------------------------------------

    @property
    def data(self) -> bytes:
        return self.stencil.vocab.decode(self.tokens)

    @property
    def text(self) -> str:
        """The output so far, with a partial trailing character left off.

        A token may end mid-character, so the raw bytes are not always decodable.
        Replacing the tail rather than raising is right here: this is a progress
        view, and the next token will complete it.
        """
        return self.data.decode("utf-8", errors="replace")

    @property
    def done(self) -> bool:
        return self.stopped or self.stencil.is_terminal(self.state)

    def may_stop(self) -> bool:
        return self.stencil.may_stop(self.state)

    def allowed(self) -> Mapping[int, int]:
        return self.stencil.allowed(self.state)

    def allowed_bytes(self) -> set[bytes]:
        """The distinct byte strings that could come next. Handy in tests and docs."""
        return {self.stencil.vocab.bytes_of(t) for t in self.allowed()}

    def bitmask(self) -> bytearray:
        return self.stencil.bitmask(self.state)

    def mask_into(self, logits: MutableSequence[float], *, blocked: float = float("-inf")) -> None:
        self.stencil.mask_into(self.state, logits, blocked=blocked)

    # -- writing -----------------------------------------------------------

    def accept(self, token_id: int) -> Generation:
        """Advance by one token and return self. No further tokens are valid after EOS."""
        if self.stopped:
            raise ConstraintViolation("Cannot accept another token after EOS")
        if token_id == self.stencil.vocab.eos_id:
            if not self.may_stop():
                raise ConstraintViolation(
                    f"EOS was sampled after {self.text!r}, which is a valid *prefix* but not a "
                    "complete match. The mask must block EOS until may_stop() is true."
                )
            self.stopped = True
            return self
        self.state = self.stencil.advance(self.state, token_id)
        self.tokens.append(token_id)
        return self

    def feed(self, tokens: Iterable[int]) -> Generation:
        for token_id in tokens:
            self.accept(token_id)
        return self

    def copy(self) -> Generation:
        """An independent cursor at the same position -- for beam search."""
        return Generation(self.stencil, self.state, list(self.tokens), self.stopped)

    # -- diagnostics -------------------------------------------------------

    def explain(self, token_id: int) -> Any:
        from stencil.explain import explain_token

        return explain_token(self, token_id)


def _unused(*_args: Sequence[Any]) -> None:  # pragma: no cover - keeps imports honest
    pass


__all__ = ["ConstraintViolation", "Generation", "Stencil"]
