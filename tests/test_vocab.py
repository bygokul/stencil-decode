"""The byte mapping. Everything downstream is wrong if this is wrong."""

from __future__ import annotations

from typing import ClassVar

import pytest

from stencil.vocab import Vocabulary, VocabularyError, _byte_decoder


def test_the_trie_shares_prefixes() -> None:
    """Sharing is the point: it is what makes the index walk cheap."""
    shared = Vocabulary.from_strings(["a", "ab", "abc", "abcd"])
    separate = Vocabulary.from_strings(["a", "bb", "ccc", "dddd"])
    assert shared.trie_size < separate.trie_size


def test_special_tokens_are_kept_out_of_the_trie() -> None:
    """A control token must never be allowed because its *spelling* fits.

    `<eos>` looks like the seven bytes `<`, `e`, `o`, `s`, `>`... and if it were
    in the trie, a schema permitting those characters would happily emit the
    control token in the middle of a string.
    """
    vocab = Vocabulary.from_strings(["a", "<eos>", "b"], eos_id=1, specials=[1])
    node = vocab.trie_root
    assert ord("<") not in vocab.trie_children(node)
    assert ord("a") in vocab.trie_children(node)


def test_duplicate_byte_strings_keep_the_lower_id() -> None:
    """Some vocabularies really do contain two ids for the same bytes.

    The lower one is what a tokenizer would emit, so it is the one to offer.
    """
    vocab = Vocabulary.from_mapping({7: b"x", 3: b"x"})
    node = vocab.trie_children(vocab.trie_root)[ord("x")]
    assert vocab.trie_token(node) == 3


def test_multibyte_pieces_become_several_trie_edges() -> None:
    vocab = Vocabulary.from_strings(["é"])
    first = vocab.trie_children(vocab.trie_root)
    assert list(first) == [0xC3]
    assert list(vocab.trie_children(first[0xC3])) == [0xA9]


def test_size_is_one_past_the_highest_id_not_the_count() -> None:
    """Logit vectors are indexed by id, so gaps still take up room."""
    vocab = Vocabulary.from_mapping({0: b"a", 99: b"b"})
    assert len(vocab) == 2
    assert vocab.size == 100


# --- tokenizer adapters ----------------------------------------------------


class _FakeByteLevel:
    """Enough of a `transformers` tokenizer to exercise the adapter."""

    name_or_path = "fake/bytelevel"
    eos_token_id = 2
    all_special_tokens: ClassVar[list[str]] = ["<|endoftext|>"]
    added_tokens_decoder: ClassVar[dict] = {}

    def get_vocab(self) -> dict[str, int]:
        encoder = {b: u for u, b in _byte_decoder().items()}
        return {
            "hello": 0,
            encoder[ord(" ")] + "world": 1,  # 'Ġworld'
            "<|endoftext|>": 2,
            encoder[0xC3] + encoder[0xA9]: 3,  # 'é' as two raw bytes
        }


class _FakeSentencePiece:
    name_or_path = "fake/sp"
    eos_token_id = 1
    all_special_tokens: ClassVar[list[str]] = ["</s>"]
    added_tokens_decoder: ClassVar[dict] = {}

    def get_vocab(self) -> dict[str, int]:
        return {"▁hello": 0, "</s>": 1, "<0x0A>": 2, "▁world": 3}


def test_bytelevel_bpe_is_decoded_to_exact_bytes() -> None:
    """`Ġ` is a rendered space, not the letter G with a dot.

    Round-tripping through `tokenizer.decode` instead would lose the distinction
    for any token holding half a character -- and produce an automaton walking
    the wrong bytes.
    """
    vocab = Vocabulary.from_huggingface(_FakeByteLevel())
    assert vocab.bytes_of(0) == b"hello"
    assert vocab.bytes_of(1) == b" world"
    assert vocab.bytes_of(3) == "é".encode()
    assert vocab.eos_id == 2
    assert 2 in vocab.specials


def test_sentencepiece_markers_and_byte_fallbacks_are_decoded() -> None:
    vocab = Vocabulary.from_huggingface(_FakeSentencePiece())
    assert vocab.bytes_of(0) == b" hello"
    assert vocab.bytes_of(2) == b"\n"
    assert vocab.eos_id == 1


def test_an_undecodable_tokenizer_raises_rather_than_guessing() -> None:
    """A silently wrong byte mapping is the worst failure mode available.

    It produces a decoder that is confident, plausible and enforcing the wrong
    language -- so the adapter refuses instead.
    """

    class _Weird(_FakeByteLevel):
        def get_vocab(self) -> dict[str, int]:
            return {"中": 0}  # not in the byte-level alphabet

    with pytest.raises(VocabularyError, match="needs its own adapter"):
        Vocabulary.from_huggingface(_Weird())
