"""Exercise both generation callbacks with synthetic token IDs and scores."""

import pytest

from stencil import ConstraintViolation, Stencil, Vocabulary
from stencil.drivers.transformers import constrain

torch = pytest.importorskip("torch")

A, B, C, D, EOS, PAD = range(6)
VOCAB = Vocabulary.from_strings(["a", "b", "c", "d", "<eos>", "<pad>"], eos_id=EOS, specials=[PAD])


def test_rows_finish_on_the_step_that_supplies_the_last_token() -> None:
    processor, stop = constrain(Stencil.from_choices(["a", "bcd"], VOCAB))
    prompt = torch.tensor([[EOS, PAD], [PAD, A]])
    scores = torch.arange(12, dtype=torch.float).reshape(2, 6)
    processor(prompt, scores.clone())

    ids = torch.tensor([[EOS, PAD, A], [PAD, A, B]])
    finished = stop(ids, None)
    assert finished.dtype == torch.bool and finished.device == ids.device
    assert finished.tolist() == [True, False]
    assert [processor.text(i) for i in range(2)] == ["a", "b"]

    scores[0, EOS] = float("-inf")
    masked = processor(ids, scores.clone())
    assert torch.isfinite(masked[0]).nonzero().flatten().tolist() == [EOS]
    assert torch.isfinite(masked[1]).nonzero().flatten().tolist() == [C]
    assert masked[1, C] == scores[1, C]

    ids = torch.tensor([[EOS, PAD, A, PAD], [PAD, A, B, C]])
    assert stop(ids, None).tolist() == [True, False]
    processor(ids, scores.clone())
    ids = torch.tensor([[EOS, PAD, A, PAD, PAD], [PAD, A, B, C, D]])
    assert stop(ids, None).tolist() == [True, True]
    assert [processor.text(i) for i in range(2)] == ["a", "bcd"]


def test_eos_can_end_an_extendable_match_even_when_rows_reorder() -> None:
    processor, stop = constrain(Stencil.from_choices(["a", "abc"], VOCAB))
    processor(torch.tensor([[PAD]]), torch.ones(1, 6))
    assert stop(torch.tensor([[PAD, A]]), None).tolist() == [False]

    ids = torch.tensor([[PAD, A, EOS], [PAD, A, B]])
    assert stop(ids, None).tolist() == [True, False]
    masked = processor(ids, torch.ones(2, 6))
    assert torch.isfinite(masked[0]).nonzero().flatten().tolist() == [EOS]
    assert stop(ids.flip(0), None).tolist() == [False, True]
    assert [processor.text(i) for i in range(2)] == ["ab", "a"]
    assert stop(torch.tensor([[PAD, A, B, C], [PAD, A, EOS, PAD]]), None).all()
    assert processor.text(1) == "a"


def test_premature_eos_is_an_error() -> None:
    processor, stop = constrain(Stencil.from_choices(["ab"], VOCAB))
    processor(torch.tensor([[PAD]]), torch.ones(1, 6))
    with pytest.raises(ConstraintViolation, match="EOS"):
        stop(torch.tensor([[PAD, A, EOS]]), None)


def test_finished_row_without_eos_keeps_usable_scores() -> None:
    vocab = Vocabulary.from_strings(["a", "b"])
    processor, stop = constrain(Stencil.from_choices(["a", "bb"], vocab))
    processor(torch.tensor([[A], [A]]), torch.ones(2, 2))
    ids = torch.tensor([[A, A], [A, B]])
    assert stop(ids, None).tolist() == [True, False]
    assert torch.isfinite(processor(ids, torch.ones(2, 2))[0]).all()


def test_stopper_needs_the_original_prompt_width() -> None:
    processor, stop = constrain(Stencil.from_choices(["a"], VOCAB))
    with pytest.raises(ValueError, match="prompt"):
        stop(torch.tensor([[A]]), None)
    processor(torch.tensor([[PAD, A]]), torch.ones(1, 6))
    with pytest.raises(ValueError, match="prompt"):
        stop(torch.tensor([[A]]), None)
