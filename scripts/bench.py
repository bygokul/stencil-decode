#!/usr/bin/env python
"""Measure the things the README claims, so the numbers are reproducible.

Three separate questions, deliberately kept apart:

1. **Does it work?**  Validity rate, constrained vs unconstrained, on a real
   model. This is the only number a user actually cares about.
2. **What does it cost?**  Compile time, index build time, per-step mask latency.
3. **Was the trie worth it?**  Lockstep walk vs the naive per-token walk it
   replaces -- the one optimisation in the library that needs justifying.

Usage:
    python scripts/bench.py                # engine benchmarks only, no model
    python scripts/bench.py --model        # add the end-to-end validity run
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from typing import Any

from stencil.guide import Stencil
from stencil.index import TokenIndex
from stencil.vocab import Vocabulary

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

SCHEMAS: dict[str, dict[str, Any]] = {
    "person": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "email": {"type": "string", "format": "email"},
        },
        "required": ["name", "age"],
    },
    "sentiment": {
        "type": "object",
        "properties": {
            "label": {"enum": ["positive", "negative", "neutral"]},
            "confidence": {"type": "number"},
        },
        "required": ["label", "confidence"],
    },
    "ticket": {
        "type": "object",
        "properties": {
            "id": {"type": "string", "format": "uuid"},
            "title": {"type": "string", "maxLength": 60},
            "priority": {"enum": ["low", "medium", "high"]},
            "labels": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
            "opened": {"type": "string", "format": "date"},
        },
        "required": ["id", "title", "priority"],
    },
}

PROMPTS = {
    "person": "Ada Lovelace is 36 years old, reachable at ada@example.com.",
    "sentiment": "Review: the battery lasts two days and the screen is gorgeous.",
    "ticket": "Login page 500s after the SSO change. Opened 2026-09-09. Urgent.",
}


def load_vocab() -> tuple[Vocabulary, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    return Vocabulary.from_huggingface(tokenizer), tokenizer


def bench_engine(vocab: Vocabulary) -> None:
    print(f"\nvocabulary: {len(vocab):,} tokens, {vocab.trie_size:,} trie nodes\n")
    header = (
        f"| {'schema':10} | {'states':>6} | {'compile':>8} "
        f"| {'1st state':>9} | {'all states':>10} |"
    )
    print(header)
    print("|" + "-" * (len(header) - 2) + "|")
    for name, schema in SCHEMAS.items():
        start = time.perf_counter()
        stencil = Stencil.from_schema(schema, vocab)
        compile_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        stencil.allowed(stencil.initial_state())
        first_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        stencil.index.prefetch()
        all_ms = (time.perf_counter() - start) * 1000
        print(
            f"| {name:10} | {stencil.state_count:6} | {compile_ms:7.1f}ms "
            f"| {first_ms:8.2f}ms | {all_ms:9.0f}ms |"
        )


def bench_trie(vocab: Vocabulary) -> None:
    """The lockstep walk against the naive per-token walk it replaces.

    Reported per *permissiveness bucket* rather than as one number, because the
    single number is misleading in both directions. The trie's advantage comes
    entirely from pruning dead prefixes, so it is enormous where the constraint
    bites and roughly nothing where the state allows most of the vocabulary --
    and averaging those together tells you about the schema, not the algorithm.
    """
    print("\nindex build: stencil vs a naive per-token walk, by state permissiveness:\n")
    stencil = Stencil.from_schema(SCHEMAS["ticket"], vocab)
    dfa = stencil.dfa
    step = max(dfa.state_count // 24, 1)
    states = list(range(0, dfa.state_count, step))[:24]

    rows: list[tuple[float, float, float]] = []
    for state in states:
        index = TokenIndex(dfa, vocab)
        start = time.perf_counter()
        allowed = index.allowed(state)
        fast = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        for token_id in vocab:
            dfa.walk(state, vocab.bytes_of(token_id))
        naive = (time.perf_counter() - start) * 1000
        rows.append((len(allowed) / len(vocab), fast, naive))

    buckets = {
        "tight (<1% allowed)": [r for r in rows if r[0] < 0.01],
        "narrow (1-50%)": [r for r in rows if 0.01 <= r[0] < 0.5],
        "permissive (>50%)": [r for r in rows if r[0] >= 0.5],
    }
    header = f"| {'state kind':22} | {'n':>3} | {'stencil':>9} | {'naive':>9} | {'speed-up':>8} |"
    print(header)
    print("|" + "-" * (len(header) - 2) + "|")
    for label, group in buckets.items():
        if not group:
            continue
        fast = statistics.median(r[1] for r in group)
        naive = statistics.median(r[2] for r in group)
        print(
            f"| {label:22} | {len(group):3} | {fast:8.2f}ms | {naive:8.2f}ms "
            f"| {naive / fast:7.0f}x |"
        )


def bench_mask(vocab: Vocabulary) -> None:
    print("\nper-step mask latency (the cost added to every sampled token):\n")
    for name, schema in SCHEMAS.items():
        stencil = Stencil.from_schema(schema, vocab)
        stencil.index.prefetch()  # steady state: measure the mask, not the build
        logits = [0.0] * vocab.size
        samples = []
        generation = stencil.start()
        for _ in range(60):
            start = time.perf_counter()
            stencil.mask_into(generation.state, logits, blocked=float("-inf"))
            samples.append((time.perf_counter() - start) * 1000)
            allowed = generation.allowed()
            if not allowed:
                break
            generation.accept(next(iter(allowed)))
        print(f"  {name:10} median {statistics.median(samples):5.2f} ms/token")


def bench_validity(vocab: Vocabulary, tokenizer: Any, trials: int = 12) -> None:
    """The headline: does the output actually conform to the schema?

    Two things this measures that "is it JSON?" does not.

    **Conformance, not syntax.** A modern instruct model asked for JSON usually
    produces JSON. What it does not reliably produce is a value drawn from an
    `enum`, or a string matching `format: uuid`. Validation is delegated to
    `jsonschema` -- an independent implementation, which is the point.

    **Temperature.** At low temperature a good model looks like it does not need
    this. The gap is a function of how far you push the sampler, so the sweep is
    part of the measurement rather than a footnote.
    """
    import torch
    from jsonschema import ValidationError, validate
    from transformers import AutoModelForCausalLM

    from stencil.drivers.transformers import constrain

    model = AutoModelForCausalLM.from_pretrained(MODEL)
    model.eval()
    print(f"\nschema conformance on {MODEL}, {trials} samples per cell:\n")
    header = (
        f"| {'schema':10} | {'temp':>4} | {'unconstrained':>13} "
        f"| {'constrained':>11} | {'tokens':>13} |"
    )
    print(header)
    print("|" + "-" * (len(header) - 2) + "|")

    def conforms(text: str, schema: dict[str, Any]) -> int:
        try:
            validate(json.loads(text.strip()), schema)
        except (json.JSONDecodeError, ValidationError, ValueError):
            return 0
        return 1

    for name, schema in SCHEMAS.items():
        stencil = Stencil.from_schema(schema, vocab)
        stencil.index.prefetch()
        prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": (
                        f"{PROMPTS[name]}\n\nReply with JSON matching this schema and "
                        f"nothing else:\n{json.dumps(schema)}"
                    ),
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt")

        for temperature in (0.7, 1.3):
            free_ok = free_tokens = held_ok = held_tokens = 0
            for trial in range(trials):
                for constrained in (False, True):
                    torch.manual_seed(trial)
                    extra: dict[str, Any] = {}
                    if constrained:
                        processor, stopper = constrain(stencil)
                        extra = {
                            "logits_processor": [processor],
                            "stopping_criteria": [stopper],
                        }
                    out = model.generate(
                        **inputs,
                        max_new_tokens=180,
                        do_sample=True,
                        temperature=temperature,
                        pad_token_id=tokenizer.eos_token_id,
                        **extra,
                    )
                    produced = out[0][inputs["input_ids"].shape[1] :]
                    text = tokenizer.decode(produced, skip_special_tokens=True)
                    if constrained:
                        held_tokens += len(produced)
                        held_ok += conforms(text, schema)
                    else:
                        free_tokens += len(produced)
                        free_ok += conforms(text, schema)
            print(
                f"| {name:10} | {temperature:4.1f} | {free_ok / trials:12.0%} "
                f"| {held_ok / trials:10.0%} | {free_tokens // trials:4} -> "
                f"{held_tokens // trials:4} |"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="also run the end-to-end validity run")
    parser.add_argument("--trials", type=int, default=12)
    args = parser.parse_args()

    vocab, tokenizer = load_vocab()
    bench_engine(vocab)
    bench_trie(vocab)
    bench_mask(vocab)
    if args.model:
        bench_validity(vocab, tokenizer, args.trials)
    return 0


if __name__ == "__main__":
    sys.exit(main())
