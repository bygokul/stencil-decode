"""Shared fixtures.

The vocabularies here are hand-built rather than downloaded. That is a
deliberate constraint on the whole suite: correctness of a constrained decoder
is a property of the automaton and the byte mapping, and neither needs a model.
A test that requires a 2GB download is a test that does not run in CI.
"""

from __future__ import annotations

import pytest

from stencil.vocab import Vocabulary

#: A small vocabulary shaped like a real BPE one: overlapping prefixes, multi-byte
#: pieces, punctuation both alone and glued to text. The overlaps are the point --
#: they are what makes the trie walk non-trivial.
JSON_PIECES = [
    "",  # id 0 is a placeholder, as it is in many real vocabularies
    "{",
    "}",
    "[",
    "]",
    '"',
    ":",
    ",",
    " ",
    "  ",
    "-",
    ".",
    "0",
    "1",
    "2",
    "12",
    "123",
    "42",
    "true",
    "false",
    "null",
    "name",
    "nam",
    "na",
    "n",
    "age",
    "ag",
    "a",
    "Ada",
    "Adam",
    "Lovelace",
    '{"',
    '"}',
    '":',
    '","',
    '",',
    ':"',
    "é",
    "éé",
    "\\u00e9",
]

# Every printable ASCII character as its own token. Real BPE vocabularies all
# carry single-character (or byte) fallbacks, and for good reason: without them
# a constrained decoder can paint itself into a corner. Emit `n` toward `"name"`
# with no way to spell `ame`, and generation is stuck -- not because the model
# failed, but because the vocabulary cannot express what the constraint demands.
JSON_PIECES += [chr(c) for c in range(0x20, 0x7F) if chr(c) not in JSON_PIECES]
JSON_PIECES.append("<eos>")

EOS_ID = len(JSON_PIECES) - 1


@pytest.fixture(scope="session")
def vocab() -> Vocabulary:
    return Vocabulary.from_strings(JSON_PIECES, eos_id=EOS_ID, specials=[EOS_ID], name="toy")


@pytest.fixture(scope="session")
def byte_vocab() -> Vocabulary:
    """Every single byte as its own token, plus an EOS.

    The worst case for the index and the best case for coverage: if a constraint
    is satisfiable at all, this vocabulary can spell it, so a stuck generation
    here is unambiguously an automaton bug.
    """
    tokens = {i: bytes([i]) for i in range(256)}
    tokens[256] = b""
    return Vocabulary.from_mapping(tokens, eos_id=256, specials=[256], name="bytes")
