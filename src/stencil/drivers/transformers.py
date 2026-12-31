"""Plug a :class:`~stencil.guide.Stencil` into `transformers.generate`.

This is the whole integration: a ``LogitsProcessor`` that masks, plus a
``StoppingCriteria`` that knows when the constraint is satisfied. It is
deliberately the *only* place `torch` is imported, so the engine keeps working
-- and keeps being testable -- with neither torch nor a model installed.

The processor sees the batch before sampling. The stopper sees it just after.
Both synchronize from the generated tokens following the original prompt.
Use a fresh pair for each call to ``generate``.
"""

from __future__ import annotations

from typing import Any

from stencil.guide import ConstraintViolation, Generation, Stencil


class StencilLogitsProcessor:
    """Masks the logits so only schema-legal tokens can be sampled.

    One instance tracks one batch. Each row keeps its own :class:`Generation`,
    because rows diverge immediately and sharing state across them is the
    classic way this integration goes quietly wrong.
    """

    def __init__(self, stencil: Stencil, *, batch_size: int = 1) -> None:
        self.stencil = stencil
        self.generations: list[Generation] = [stencil.start() for _ in range(batch_size)]
        self._prompt_length: int | None = None

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        if self._prompt_length is None:
            self._prompt_length = int(input_ids.shape[1])

        eos = self.stencil.vocab.eos_id
        for row, generation in enumerate(self._sync_rows(input_ids)):
            if generation.done:
                # Sampling still runs on finished rows before padding replaces the result.
                if eos is not None:
                    scores[row].fill_(float("-inf"))
                    scores[row, eos] = 0
                continue

            mask = torch.full_like(scores[row], float("-inf"))
            allowed = list(generation.allowed())
            if allowed:
                index = torch.tensor(allowed, device=scores.device, dtype=torch.long)
                mask[index] = scores[row][index]
            if eos is not None and generation.may_stop():
                mask[eos] = scores[row][eos]
            scores[row] = mask
        return scores

    def _sync_rows(self, input_ids: Any) -> list[Generation]:
        """Consume new tokens, replaying from the start only when a row changes history."""
        if self._prompt_length is None or input_ids.shape[1] < self._prompt_length:
            raise ValueError(
                "Run the logits processor on the full prompt before checking completion"
            )

        rows = input_ids[:, self._prompt_length :].tolist()
        while len(self.generations) < len(rows):
            self.generations.append(self.stencil.start())

        eos = self.stencil.vocab.eos_id
        for row, produced in enumerate(rows):
            generation = self.generations[row]
            n = len(generation.tokens)
            # EOS is recorded by stopped, not in tokens. A reordered row can
            # share all the text but continue where this one previously stopped.
            if produced[:n] != generation.tokens or (
                generation.stopped and produced[n : n + 1] != [eos]
            ):
                generation = self.stencil.start()
                n = 0
            for token in produced[n:]:
                if generation.done:
                    break  # Remaining positions are padding for this row.
                try:
                    generation.accept(token)
                except ConstraintViolation as exc:
                    raise ConstraintViolation(f"Row {row} bypassed the mask: {exc}") from exc
            self.generations[row] = generation
        return self.generations[: len(rows)]

    # -- inspection --------------------------------------------------------

    def text(self, row: int = 0) -> str:
        return self.generations[row].text

    def done(self, row: int = 0) -> bool:
        return self.generations[row].done


class StencilStoppingCriteria:
    """Report each finished row as soon as it reaches a terminal match or emits EOS."""

    def __init__(self, processor: StencilLogitsProcessor) -> None:
        self.processor = processor

    def __call__(self, input_ids: Any, scores: Any, **_: Any) -> Any:
        import torch

        finished = [g.done for g in self.processor._sync_rows(input_ids)]
        return torch.tensor(finished, device=input_ids.device, dtype=torch.bool)


def constrain(
    stencil: Stencil, *, batch_size: int = 1
) -> tuple[StencilLogitsProcessor, StencilStoppingCriteria]:
    """Build the pair to hand to `model.generate`.

    The stopper recognizes terminal matches and explicit EOS. It ignores subsequent
    padding for those rows. It cannot detect rows stopped mid-match by other criteria.

    Example::

        processor, stopper = constrain(stencil)
        model.generate(
            **inputs,
            logits_processor=[processor],
            stopping_criteria=[stopper],
            max_new_tokens=128,
        )
    """
    processor = StencilLogitsProcessor(stencil, batch_size=batch_size)
    return processor, StencilStoppingCriteria(processor)


__all__ = ["StencilLogitsProcessor", "StencilStoppingCriteria", "constrain"]
