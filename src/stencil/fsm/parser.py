"""A regex parser that works over *bytes*, not characters.

Why bytes: every tokenizer worth supporting is byte-level underneath. A BPE
token is a byte string -- often not valid UTF-8 on its own, because a multi-byte
character can be split across two tokens. An automaton over Unicode code points
therefore cannot answer the only question that matters here ("can this token be
appended?"), so the whole engine works one byte at a time and lets multi-byte
characters fall out as sequences of byte edges.

The supported syntax is deliberately a subset -- enough to compile JSON Schema
and the patterns people actually put in `"pattern"` fields, and nothing whose
semantics would be ambiguous once determinised:

    literal   a  \\n  \\x41  \\u00e9 (expanded to its UTF-8 bytes)
    class     [a-z]  [^0-9]  \\d \\w \\s \\D \\W \\S
    any       .          (any byte except \\n, matching the usual convention)
    group     (...)  (?:...)
    alternate a|b
    repeat    a*  a+  a?  a{2}  a{2,}  a{2,5}

Deliberately absent: backreferences, lookaround, and lazy quantifiers. None of
them are regular, so none of them can be compiled into the DFA this engine
exists to produce. They raise rather than silently doing something else.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- the AST ---------------------------------------------------------------
#
# Kept minimal on purpose: five node kinds is all a regular language needs, and
# a small AST is a small surface for the compiler in nfa.py to get right.


@dataclass(slots=True, frozen=True)
class Empty:
    """Matches the empty string."""


@dataclass(slots=True, frozen=True)
class ByteSet:
    """Matches exactly one byte drawn from ``allowed``."""

    allowed: frozenset[int]

    def __post_init__(self) -> None:
        if not self.allowed:
            raise RegexError("a character class must allow at least one byte")


@dataclass(slots=True, frozen=True)
class Concat:
    parts: tuple[Node, ...]


@dataclass(slots=True, frozen=True)
class Alt:
    options: tuple[Node, ...]


@dataclass(slots=True, frozen=True)
class Repeat:
    """``node`` repeated between ``lo`` and ``hi`` times; ``hi=None`` is unbounded."""

    node: Node
    lo: int
    hi: int | None


Node = Empty | ByteSet | Concat | Alt | Repeat


class RegexError(ValueError):
    """The pattern is malformed, or uses a construct that is not regular."""


# --- byte classes ----------------------------------------------------------

_ALL_BYTES = frozenset(range(256))
_DIGITS = frozenset(range(0x30, 0x3A))
_WORD = _DIGITS | frozenset(range(0x41, 0x5B)) | frozenset(range(0x61, 0x7B)) | {0x5F}
_SPACE = frozenset(b" \t\n\r\f\v")
_DOT = _ALL_BYTES - {0x0A}

_CLASS_ESCAPES: dict[str, frozenset[int]] = {
    "d": _DIGITS,
    "D": _ALL_BYTES - _DIGITS,
    "w": _WORD,
    "W": _ALL_BYTES - _WORD,
    "s": _SPACE,
    "S": _ALL_BYTES - _SPACE,
}

_SIMPLE_ESCAPES: dict[str, int] = {
    "n": 0x0A,
    "r": 0x0D,
    "t": 0x09,
    "f": 0x0C,
    "v": 0x0B,
    "0": 0x00,
    "a": 0x07,
    "e": 0x1B,
}

#: Constructs that are not regular. Caught by name so the error can say *why*
#: rather than dying somewhere in the middle of the parse.
_UNSUPPORTED = {
    "(?=": "lookahead",
    "(?!": "negative lookahead",
    "(?<": "lookbehind or named group",
    "(?P": "named group",
}


@dataclass(slots=True)
class _Parser:
    src: str
    pos: int = 0
    _group_depth: int = field(default=0, repr=False)

    # -- lexing helpers ----------------------------------------------------

    def peek(self) -> str | None:
        return self.src[self.pos] if self.pos < len(self.src) else None

    def eat(self) -> str:
        if self.pos >= len(self.src):
            raise RegexError(f"unexpected end of pattern at {self.pos}")
        ch = self.src[self.pos]
        self.pos += 1
        return ch

    def expect(self, ch: str) -> None:
        if self.peek() != ch:
            raise RegexError(f"expected {ch!r} at offset {self.pos} in {self.src!r}")
        self.pos += 1

    # -- grammar -----------------------------------------------------------
    #
    #   alternation := concat ( '|' concat )*
    #   concat      := repeat*
    #   repeat      := atom quantifier?
    #   atom        := group | class | dot | literal

    def parse(self) -> Node:
        node = self.alternation()
        if self.pos != len(self.src):
            raise RegexError(f"unbalanced ')' at offset {self.pos} in {self.src!r}")
        return node

    def alternation(self) -> Node:
        options = [self.concat()]
        while self.peek() == "|":
            self.eat()
            options.append(self.concat())
        return options[0] if len(options) == 1 else Alt(tuple(options))

    def concat(self) -> Node:
        parts: list[Node] = []
        while (ch := self.peek()) is not None and ch not in "|)":
            parts.append(self.repeat())
        if not parts:
            return Empty()
        return parts[0] if len(parts) == 1 else Concat(tuple(parts))

    def repeat(self) -> Node:
        node = self.atom()
        while (ch := self.peek()) is not None and ch in "*+?{":
            if ch == "{" and not self._looks_like_bound():
                break  # a literal '{', which JSON patterns do contain
            node = self.quantify(node)
            if self.peek() in {"?", "+"}:
                # `a*?` (lazy) and `a*+` (possessive) describe *which* match to
                # prefer. There is no such choice here -- we are deciding which
                # bytes are legal, not picking one match out of many -- so
                # accepting them would quietly mean something else.
                raise RegexError(
                    f"lazy/possessive quantifier at offset {self.pos} is not supported: "
                    "constrained decoding has no match to prefer, only bytes to allow"
                )
        return node

    def _looks_like_bound(self) -> bool:
        """True when `{` starts a `{m}` / `{m,}` / `{m,n}` and not a literal."""
        scan = self.pos + 1
        digits = 0
        while scan < len(self.src) and self.src[scan].isdigit():
            scan += 1
            digits += 1
        if digits == 0:
            return False
        if scan < len(self.src) and self.src[scan] == ",":
            scan += 1
            while scan < len(self.src) and self.src[scan].isdigit():
                scan += 1
        return scan < len(self.src) and self.src[scan] == "}"

    def quantify(self, node: Node) -> Node:
        ch = self.eat()
        if ch == "*":
            return Repeat(node, 0, None)
        if ch == "+":
            return Repeat(node, 1, None)
        if ch == "?":
            return Repeat(node, 0, 1)
        lo_text = ""
        while (c := self.peek()) is not None and c.isdigit():
            lo_text += self.eat()
        lo = int(lo_text)
        hi: int | None = lo
        if self.peek() == ",":
            self.eat()
            hi_text = ""
            while (c := self.peek()) is not None and c.isdigit():
                hi_text += self.eat()
            hi = int(hi_text) if hi_text else None
        self.expect("}")
        if hi is not None and hi < lo:
            raise RegexError(f"{{{lo},{hi}}} has an upper bound below its lower bound")
        return Repeat(node, lo, hi)

    def atom(self) -> Node:
        for prefix, name in _UNSUPPORTED.items():
            if self.src.startswith(prefix, self.pos):
                raise RegexError(
                    f"{name} at offset {self.pos} is not a regular construct and "
                    "cannot be compiled to a DFA"
                )
        ch = self.peek()
        if ch == "(":
            self.eat()
            if self.src.startswith("?:", self.pos):
                self.pos += 2
            node = self.alternation()
            self.expect(")")
            return node
        if ch == "[":
            return self.char_class()
        if ch == ".":
            self.eat()
            return ByteSet(_DOT)
        if ch in {"^", "$"}:
            # Anchors are implicit: the whole pattern must match the whole
            # output, because there is nothing else for the model to emit.
            self.eat()
            return Empty()
        if ch == "\\":
            return self.escape()
        if ch in {"*", "+", "?"}:
            raise RegexError(f"quantifier at offset {self.pos} has nothing to repeat")
        return self.literal(self.eat())

    def literal(self, ch: str) -> Node:
        """One source character becomes one *or several* byte edges."""
        encoded = ch.encode("utf-8")
        if len(encoded) == 1:
            return ByteSet(frozenset(encoded))
        # é is two bytes, so it is two mandatory steps of the automaton. This is
        # the whole reason the engine is byte-level: a token may end between them.
        return Concat(tuple(ByteSet(frozenset({b})) for b in encoded))

    def escape(self) -> Node:
        self.expect("\\")
        ch = self.eat()
        if ch in _CLASS_ESCAPES:
            return ByteSet(_CLASS_ESCAPES[ch])
        if ch in {"b", "B", "A", "Z", "z"}:
            raise RegexError(f"anchor \\{ch} is not supported; patterns are always fully anchored")
        if ch.isdigit() and ch != "0":
            raise RegexError(f"backreference \\{ch} is not a regular construct")
        encoded = self._escaped_bytes(ch)
        if len(encoded) == 1:
            return ByteSet(frozenset(encoded))
        return Concat(tuple(ByteSet(frozenset({b})) for b in encoded))

    def _escaped_bytes(self, ch: str) -> bytes:
        """The bytes an escape stands for.

        The `\\xNN` / `\\uNNNN` split is the one place where "byte-level" has to be
        said out loud. In a byte engine `\\xff` means *the byte* 0xff -- so that
        `[\\x80-\\xff]` is a usable range -- while `\\u00ff` means the character,
        which is two UTF-8 bytes. Treating `\\xff` as a character would make that
        range silently mean something else.
        """
        if ch in _SIMPLE_ESCAPES:
            return bytes([_SIMPLE_ESCAPES[ch]])
        if ch == "x":
            return bytes([int(self._take_hex(2), 16)])
        if ch == "u":
            if self.peek() == "{":
                self.eat()
                digits = ""
                while self.peek() != "}":
                    digits += self.eat()
                self.expect("}")
                return chr(int(digits, 16)).encode("utf-8")
            return chr(int(self._take_hex(4), 16)).encode("utf-8")
        if ch == "U":
            return chr(int(self._take_hex(8), 16)).encode("utf-8")
        return ch.encode("utf-8")  # \\. \\+ \\\\ and friends: the character itself

    def _take_hex(self, count: int) -> str:
        digits = self.src[self.pos : self.pos + count]
        if len(digits) != count or any(c not in "0123456789abcdefABCDEF" for c in digits):
            raise RegexError(f"expected {count} hex digits at offset {self.pos}")
        self.pos += count
        return digits

    def char_class(self) -> Node:
        self.expect("[")
        negated = self.peek() == "^"
        if negated:
            self.eat()
        allowed: set[int] = set()
        first = True
        while True:
            ch = self.peek()
            if ch is None:
                raise RegexError(f"unterminated character class in {self.src!r}")
            if ch == "]" and not first:
                self.eat()
                break
            first = False
            allowed |= self._class_member()
        if not allowed:
            raise RegexError("empty character class")
        return ByteSet(frozenset(_ALL_BYTES - allowed if negated else allowed))

    def _class_member(self) -> set[int]:
        """One entry inside `[...]`: a byte, a shorthand class, or a range."""
        if self.peek() == "\\":
            self.eat()
            ch = self.eat()
            if ch in _CLASS_ESCAPES:
                return set(_CLASS_ESCAPES[ch])
            low = self._escaped_bytes(ch)
        else:
            low = self.eat().encode("utf-8")

        if self.peek() == "-" and self.pos + 1 < len(self.src) and self.src[self.pos + 1] != "]":
            self.eat()
            if self.peek() == "\\":
                self.eat()
                high = self._escaped_bytes(self.eat())
            else:
                high = self.eat().encode("utf-8")
            if len(low) > 1 or len(high) > 1:
                # A range like [é-ü] is a range over code *points*, which is not
                # a range over bytes -- it would have to become an alternation of
                # byte sequences. Correct to implement, but refusing beats
                # quietly enforcing the wrong set.
                raise RegexError(
                    f"non-ASCII range [{low.decode('utf-8', 'replace')}-"
                    f"{high.decode('utf-8', 'replace')}] is not supported; "
                    "list the characters individually"
                )
            if low[0] > high[0]:
                raise RegexError(
                    f"reversed range [{low.decode('latin-1')}-{high.decode('latin-1')}]"
                )
            return set(range(low[0], high[0] + 1))

        return set(low)


def parse(pattern: str) -> Node:
    """Parse ``pattern`` into a byte-level AST, or raise :class:`RegexError`."""
    return _Parser(pattern).parse()
