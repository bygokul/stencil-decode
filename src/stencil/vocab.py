"""The vocabulary: token id -> the exact bytes that token contributes.

Everything downstream depends on that mapping being *byte-exact*. It is easy to
get almost right and thereby produce a decoder that is subtly wrong -- the
classic failure is round-tripping through ``tokenizer.decode``, which is lossy:
a token holding one half of a multi-byte character decodes to U+FFFD, and the
automaton is then asked about the wrong bytes.

So the primitive here is a plain ``{id: bytes}`` mapping, which is fully
testable with no model, no tokenizer and no network. The tokenizer adapters are
thin translations onto it, and each one documents the encoding quirk it undoes.

The trie is the reason this module exists rather than a dict. Answering "which
of 150,000 tokens may follow?" one token at a time re-walks shared prefixes
thousands of times; walking a trie and the DFA in lockstep visits each shared
prefix once. See :mod:`stencil.index`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any


#: GPT-2 style byte-level BPE renders bytes as printable characters so the
#: vocabulary is valid text. This is the inverse of that mapping; see
#: `bytes_to_unicode` in the original GPT-2 code, reproduced rather than
#: imported so the core stays dependency-free.
def _byte_decoder() -> dict[str, int]:
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    mapped = list(printable)
    spare = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            mapped.append(256 + spare)
            spare += 1
    return {chr(u): b for b, u in zip(printable, mapped, strict=True)}


_BYTE_DECODER = _byte_decoder()

#: SentencePiece writes a leading space as U+2581 and raw bytes as `<0x0A>`.
_SP_SPACE = "▁"


class VocabularyError(ValueError):
    """A tokenizer could not be translated into exact bytes."""


@dataclass(slots=True)
class Vocabulary:
    """Token ids and their byte strings, plus a trie over them.

    ``specials`` are ids that do not stand for literal text -- ``<|endoftext|>``
    and friends. They are excluded from the trie entirely: allowing a control
    token because its *spelling* happened to fit the pattern is the kind of bug
    that only shows up in production output.
    """

    tokens: Mapping[int, bytes]
    eos_id: int | None = None
    specials: frozenset[int] = frozenset()
    name: str = "custom"

    # Flat trie. children[node] maps a byte to a child index; terminal[node] is
    # the token id ending there, if any. Flat lists rather than objects because
    # this is walked once per DFA state and allocation dominates.
    _children: list[dict[int, int]] = field(default_factory=list, init=False, repr=False)
    _terminal: list[int | None] = field(default_factory=list, init=False, repr=False)
    # Subtree annotations; see _build_subtrees.
    _subtree_mask: list[int] = field(default_factory=list, init=False, repr=False)
    _range: list[tuple[int, int]] = field(default_factory=list, init=False, repr=False)
    _order: list[int] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._children = [{}]
        self._terminal = [None]
        for token_id, data in self.tokens.items():
            if token_id in self.specials or not data:
                continue
            node = 0
            for byte in data:
                child = self._children[node].get(byte)
                if child is None:
                    child = len(self._children)
                    self._children.append({})
                    self._terminal.append(None)
                    self._children[node][byte] = child
                node = child
            # Two ids with identical bytes is legal in some vocabularies. Keep
            # the lower id: it is the one a tokenizer would actually emit.
            existing = self._terminal[node]
            if existing is None or token_id < existing:
                self._terminal[node] = token_id
        self._build_subtrees()

    def _build_subtrees(self) -> None:
        """Annotate each trie node with what its whole subtree contains.

        Two annotations, both used for the same shortcut in :mod:`stencil.index`:

        ``_subtree_mask[node]``
            a 256-bit set of every byte appearing anywhere beneath the node.
        ``_range[node]``
            the half-open span of ``_order`` holding every token beneath it.

        Together they let the index answer "is this entire subtree allowed?"
        without descending into it -- which is what rescues the permissive
        states, where descending means visiting essentially the whole trie to
        conclude that essentially the whole vocabulary is fine.

        Tokens land in ``_order`` in depth-first order, which is exactly what
        makes every subtree a contiguous range.
        """
        count = len(self._children)
        self._subtree_mask = [0] * count
        self._range = [(0, 0)] * count
        self._order = []

        # Iterative post-order: the annotation of a node needs its children's.
        stack: list[tuple[int, bool]] = [(0, False)]
        starts: dict[int, int] = {}
        while stack:
            node, expanded = stack.pop()
            if not expanded:
                starts[node] = len(self._order)
                token_id = self._terminal[node]
                if token_id is not None:
                    self._order.append(token_id)
                stack.append((node, True))
                for byte, child in self._children[node].items():
                    self._subtree_mask[node] |= 1 << byte
                    stack.append((child, False))
                continue
            for child in self._children[node].values():
                self._subtree_mask[node] |= self._subtree_mask[child]
            self._range[node] = (starts[node], len(self._order))

    # -- trie access used by the index ------------------------------------

    def subtree_mask(self, node: int) -> int:
        """Every byte appearing anywhere in this node's subtree, as a bitmask."""
        return self._subtree_mask[node]

    def subtree_tokens(self, node: int) -> list[int]:
        lo, hi = self._range[node]
        return self._order[lo:hi]

    @property
    def trie_root(self) -> int:
        return 0

    def trie_children(self, node: int) -> Mapping[int, int]:
        return self._children[node]

    def trie_token(self, node: int) -> int | None:
        return self._terminal[node]

    @property
    def trie_size(self) -> int:
        return len(self._children)

    # -- ordinary access ---------------------------------------------------

    def __len__(self) -> int:
        return len(self.tokens)

    def __iter__(self) -> Iterator[int]:
        return iter(self.tokens)

    def bytes_of(self, token_id: int) -> bytes:
        return self.tokens[token_id]

    @property
    def size(self) -> int:
        """One past the highest id -- the width a logits vector must have."""
        return max(self.tokens) + 1 if self.tokens else 0

    def decode(self, ids: Iterable[int]) -> bytes:
        return b"".join(self.tokens.get(i, b"") for i in ids)

    # -- constructors ------------------------------------------------------

    @classmethod
    def from_mapping(
        cls,
        tokens: Mapping[int, bytes],
        *,
        eos_id: int | None = None,
        specials: Iterable[int] = (),
        name: str = "custom",
    ) -> Vocabulary:
        return cls(dict(tokens), eos_id, frozenset(specials), name)

    @classmethod
    def from_strings(cls, strings: Iterable[str], **kwargs: Any) -> Vocabulary:
        """Convenience for tests and toy models: UTF-8 encode a list of pieces."""
        return cls.from_mapping({i: s.encode("utf-8") for i, s in enumerate(strings)}, **kwargs)

    @classmethod
    def from_huggingface(cls, tokenizer: Any) -> Vocabulary:
        """Translate a `transformers` tokenizer into exact bytes.

        Handles the two encodings in the wild: GPT-2 byte-level BPE (bytes
        rendered as printable characters) and SentencePiece (U+2581 for a
        leading space, `<0xNN>` for raw bytes). Anything else raises rather than
        guessing, because a silently wrong byte mapping produces a decoder that
        is confidently, invisibly broken.
        """
        vocab: Mapping[str, int] = tokenizer.get_vocab()
        added = {
            piece
            for piece in getattr(tokenizer, "all_special_tokens", [])
            if isinstance(piece, str)
        }
        added |= {
            str(tok.content) for tok in getattr(tokenizer, "added_tokens_decoder", {}).values()
        }

        tokens: dict[int, bytes] = {}
        specials: set[int] = set()
        style = _detect_style(vocab)
        for piece, token_id in vocab.items():
            if piece in added:
                specials.add(token_id)
                tokens[token_id] = b""
                continue
            try:
                tokens[token_id] = _piece_to_bytes(piece, style)
            except KeyError as exc:  # a character outside the expected encoding
                raise VocabularyError(
                    f"token {token_id} ({piece!r}) is not decodable as {style} bytes; "
                    "this tokenizer needs its own adapter rather than a guess"
                ) from exc

        return cls(
            tokens,
            eos_id=getattr(tokenizer, "eos_token_id", None),
            specials=frozenset(specials),
            name=getattr(tokenizer, "name_or_path", "huggingface"),
        )


def _detect_style(vocab: Mapping[str, int]) -> str:
    """Byte-level BPE and SentencePiece are told apart by their space marker."""
    sample = list(vocab)[:4096]
    if any(piece.startswith(_SP_SPACE) for piece in sample):
        return "sentencepiece"
    if any(piece.startswith("Ġ") for piece in sample):  # 'Ġ', byte-level space
        return "bytelevel"
    # No leading-space marker seen: byte-level is the safer default, since its
    # decoder is a strict superset of ASCII and will raise on anything odd.
    return "bytelevel"


def _piece_to_bytes(piece: str, style: str) -> bytes:
    if style == "sentencepiece":
        if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
            return bytes([int(piece[3:5], 16)])
        return piece.replace(_SP_SPACE, " ").encode("utf-8")
    return bytes(_BYTE_DECODER[ch] for ch in piece)


__all__ = ["Vocabulary", "VocabularyError"]
