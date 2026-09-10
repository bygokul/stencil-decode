"""Plug a :class:`~stencil.guide.Stencil` into `transformers.generate`.

This is the whole integration: a ``LogitsProcessor`` that masks, plus a
``StoppingCriteria`` that knows when the constraint is satisfied. It is
deliberately the *only* place `torch` is imported, so the engine keeps working
-- and keeps being testable -- with neither torch nor a model installed.

The subtlety worth knowing about is that `generate` calls a processor with the
whole sequence so far, not with the newest token. Tracking "which tokens are
mine" by position is the only reliable way to stay in sync, because the prompt
length is fixed but the batch may reorder under beam search.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from stencil.guide import ConstraintViolation, Generation, Stencil

if TYPE_CHECKING:  # pragma: no cover
    pass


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
            # The first call happens before anything has been generated, so the
            # current width *is* the prompt. Anchoring here rather than at
            # construction keeps the processor reusable across prompts.
            self._prompt_length = int(input_ids.shape[1])
        rows = int(input_ids.shape[0])
        while len(self.generations) < rows:
            # Beam search expands the batch mid-flight; new rows start from the
            # sequence they were expanded from, which `sync` reconstructs.
            self.generations.append(self.stencil.start())

        for row in range(rows):
            generation = self.generations[row]
            self._sync(generation, input_ids[row, self._prompt_length :].tolist())
            mask = torch.full_like(scores[row], float("-inf"))
            allowed = list(generation.allowed())
            if allowed:
                index = torch.tensor(allowed, device=scores.device, dtype=torch.long)
                mask[index] = scores[row][index]
            eos = self.stencil.vocab.eos_id
            if eos is not None and generation.may_stop():
                mask[eos] = scores[row][eos]
            scores[row] = mask
        return scores

    def _sync(self, generation: Generation, produced: list[int]) -> None:
        """Replay any tokens the sampler accepted since the last call.

        Usually exactly one. It can be zero on the first call and more than one
        if the caller batched, and it can be a *different* sequence entirely
        under beam search -- in which case the generation is rebuilt rather than
        patched, because a half-correct automaton state is worse than a slow one.
        """
        eos = self.stencil.vocab.eos_id
        produced = [t for t in produced if t != eos]
        if produced[: len(generation.tokens)] == generation.tokens:
            for token_id in produced[len(generation.tokens) :]:
                generation.accept(token_id)
            return
        rebuilt = self.stencil.start()
        try:
            rebuilt.feed(produced)
        except ConstraintViolation as exc:  # pragma: no cover - sampler bug
            raise ConstraintViolation(
                "the sequence in `input_ids` is not reachable under this constraint, which "
                "means something bypassed the mask (a `forced_*_token_id`, a custom "
                "processor ordered after this one, or `do_sample` with a modified score)"
            ) from exc
        generation.state = rebuilt.state
        generation.tokens = rebuilt.tokens

    # -- inspection --------------------------------------------------------

    def text(self, row: int = 0) -> str:
        return self.generations[row].text

    def done(self, row: int = 0) -> bool:
        return self.generations[row].done


class StencilStoppingCriteria:
    """Stops as soon as the constraint is satisfied and nothing may follow.

    Without this, a model that has emitted a complete object keeps going until
    it happens to sample EOS -- which the mask permits, but which wastes tokens
    on a decision already made.
    """

    def __init__(self, processor: StencilLogitsProcessor) -> None:
        self.processor = processor

    def __call__(self, input_ids: Any, scores: Any, **_: Any) -> Any:
        import torch

        finished = [
            self.processor.stencil.is_terminal(g.state) or g.stopped
            for g in self.processor.generations[: int(input_ids.shape[0])]
        ]
        return torch.tensor(finished, device=input_ids.device, dtype=torch.bool)


def constrain(
    stencil: Stencil, *, batch_size: int = 1
) -> tuple[StencilLogitsProcessor, StencilStoppingCriteria]:
    """Build the pair to hand to `model.generate`.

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
