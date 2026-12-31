# stencil

**Constrained decoding that you can inspect.** Compile a JSON Schema or a regex into a byte-level DFA, index it against a tokenizer's vocabulary, and mask the logits so a language model *cannot* emit output that violates it. Then ask it why it blocked any particular token.

```
$ stencil check schema.json '{"label":"maybe"}'
rejected at byte 10
  accepted so far: '{"label":"'
  found:           'm'
  expected:        'n' 'p'
```

No API keys, no server, no model required to use the engine or run its tests. The core has **zero runtime dependencies** — a regex, an automaton and a vocabulary trie need nothing but the standard library.

## Try it

Use Git and [uv](https://docs.astral.sh/uv/) to run the CLI from this checkout.
The first run downloads dependencies. This example uses only a regular expression.

```bash
git clone https://github.com/bygokul/stencil-decode.git
cd stencil-decode
uv run --frozen --no-dev --extra cli stencil check --regex '[a-z]+' hello
```

Try `hello2` instead. The check rejects the digit at byte 5 and exits with status 1.

### Optional model integration

From the same directory, run `uv sync --frozen --no-dev --extra cli --extra hf`
and use the resulting virtual environment for the example below. This downloads
larger dependencies. Running the example also downloads model weights.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from stencil import Stencil, Vocabulary
from stencil.drivers.transformers import constrain

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

stencil = Stencil.from_schema(
    {
        "type": "object",
        "properties": {
            "label": {"enum": ["positive", "negative", "neutral"]},
            "confidence": {"type": "number"},
        },
        "required": ["label", "confidence"],
    },
    Vocabulary.from_huggingface(tokenizer),
)

processor, stopper = constrain(stencil)
model.generate(**inputs, logits_processor=[processor], stopping_criteria=[stopper])
# -> {"label":"positive","confidence":0.95}   always. by construction.
```

---

## Does it actually matter?

Measured on `Qwen/Qwen2.5-0.5B-Instruct`, 10 samples per cell, validated with the **`jsonschema`** library rather than by this project's own code:

| Schema | temp | unconstrained | constrained | tokens |
|---|--:|--:|--:|--:|
| `person` (string, integer, email) | 0.7 | 100% | **100%** | 28 → 21 |
| `person` | 1.3 | 100% | **100%** | 27 → 21 |
| `sentiment` (enum, number) | 0.7 | 60% | **100%** | 21 → 14 |
| `sentiment` | 1.3 | 60% | **100%** | 21 → 14 |
| `ticket` (uuid, date, enum, array) | 0.7 | 100% | **100%** | 71 → 73 |
| `ticket` | 1.3 | 80% | **100%** | 65 → 73 |

Three honest observations, because the interesting part is where the gap *isn't*:

**A modern instruct model is already good at braces.** Told to emit JSON, a 0.5B model emits JSON. If your schema is `{name, age}` and your temperature is low, you may not need this at all, and a README that showed you 40% and called it typical would be selling you something.

**The failures are not malformed JSON.** Every `sentiment` failure above was this:

````
```json
{"label": "positive", "confidence": 0.95}
```
````

Correct JSON, wrapped in a markdown fence — which is *worse* than a syntax error, because it looks right to a human and still breaks `json.loads`. A model that cannot emit a backtick cannot do that. You can strip fences with a regex; you cannot strip every preamble, apology and trailing explanation a model might invent, and each one is a separate patch you write after it bites you in production.

**100% observed is not 100% guaranteed.** The unconstrained column is ten samples. The constrained column is a property of the automaton: there is no sequence of masked choices that produces non-conforming output, at any temperature, for any prompt, on any model. That difference is the product.

---

## Design decisions worth arguing about

### 1. The automaton works on bytes, not characters

Every tokenizer worth supporting is byte-level underneath. A BPE token is a byte string, and a multi-byte character can be **split across two tokens** — `é` is `\xc3` then `\xa9`, and a vocabulary may well contain each half separately.

An automaton over Unicode code points cannot answer the only question that matters ("can this token be appended?"), because it has no state that means "halfway through an é". So the whole engine steps one byte at a time and multi-byte characters fall out as sequences of byte edges.

This is also why the byte mapping is built by hand instead of round-tripping through `tokenizer.decode`, which is lossy: a token holding half a character decodes to `U+FFFD`, and the automaton is then asked about the wrong bytes. The mapping is checked byte-for-byte against real tokenizer output. ([test](tests/test_vocab.py))

### 2. A schema of finite depth is a regular language

Arbitrary JSON is not regular — balanced braces need a stack. But a *schema* fixes the nesting in advance, so the braces unroll into the pattern and a DFA suffices.

That is why this works at all, and it is exactly why a recursive `$ref` is refused rather than approximated:

```
SchemaError: recursive $ref (#/$defs/node -> #/$defs/node): a self-referential
schema describes a context-free language, which no finite automaton can accept.
Bound the recursion by inlining it to a fixed depth.
```

The same principle refuses `minimum: 18`. A DFA counts states, not values; there is no arithmetic in it. Supporting the bound for `0..99` by unrolling digits and silently ignoring it for `0..1e9` would be worse than not supporting it, so it raises and tells you to validate the number afterwards.

### 3. Stopping is a separate question from continuing

Both the scan and the trie skip special tokens and empty pieces. If several text tokens spell the same bytes, only the lowest eligible ID is kept.

`allowed()` lists the text tokens that can come next. `may_stop()` tells you whether the output is complete. The mask enables the end-of-sequence token (EOS) only when `may_stop()` is true, even if you omit `eos_id` from `specials`.

Folding them together is how a constrained decoder emits `{"name":"Ada"` — a perfectly valid *prefix* and an invalid *document*. The mask must permit EOS only in an accepting state, and the two questions have different answers in almost every state. ([test](tests/test_index.py))

### 4. Optional properties are factored, not enumerated

An object with *n* optional properties has 2ⁿ possible shapes. Enumerating them makes 16 optional properties a 65,536-branch alternation.

Instead, once *something* has been emitted, an optional property becomes a skippable group followed by the **same** continuation either way — so the continuation is written once. The measured cost:

| Properties | 4 | 8 | 16 | 32 |
|---|--:|--:|--:|--:|
| all required (linear) | 103 | 203 | 409 | 825 chars |
| all optional (quadratic) | 280 | 1,004 | 3,877 | — |

The quadratic term only covers the run of optional properties *before* the first required one. ([test](tests/test_schema.py))

The honest cost of this design: **property order is fixed**. A parser must accept any key order; a *generator* picks one, and encoding all *n*! orders would blow up the automaton for nothing. Output is always valid against your schema — it just is not every document your schema permits.

### 5. There is no single best way to build the token index

For each DFA state we need the tokens whose bytes can be walked from it. Two algorithms, and the interesting result is that **neither wins everywhere**:

| State kind | n | stencil | naive per-token walk | speed-up |
|---|--:|--:|--:|--:|
| tight (<1% of tokens allowed) | 14 | 0.85 ms | 18.1 ms | **21×** |
| narrow (1–50%) | 8 | 3.8 ms | 18.8 ms | **5×** |
| permissive (>50%) | 2 | 42.2 ms | 40.6 ms | 1× |

Walking a vocabulary trie and the DFA in lockstep means a dead byte prunes every token sharing that prefix at once — huge where a constraint bites. But pruning is precisely what a permissive state does not offer, and there the walk pays 333,000 nodes of Python overhead to conclude that almost everything is fine. Measured on its own, the trie was **3× slower than the naive loop** in that regime.

So there are three mechanisms, and each exists because measurement demanded it:

- **the lockstep trie walk**, for states that prune;
- **a wholesale-subtree shortcut**, for the common permissive case — inside an unbounded JSON string the DFA self-loops on ~250 bytes, so one bitmask test at a shallow node admits most of the vocabulary at once (10 ms instead of 126 ms). It is *armed only where it can fire*: `maxLength` replaces the self-loop with a chain of counting states, and looking for a shortcut that cannot happen cost 55% extra;
- **a plain scan**, for permissive states the shortcut cannot rescue.

The dispatch between them is an optimisation, so a test pins the two builders to each other on every state of every pattern it tries. ([test](tests/test_index.py))

### 6. Everything is lazy, and the masking direction flips

A compiled schema may have hundreds of states; one generation visits a few dozen. States are built on arrival and memoised.

Masking flips direction by state, for the same reason:

- at `{`, 2 of 151,665 tokens are legal → blank the vector, restore 2 values;
- inside a string body, ~149,000 are legal → write only the ~2,600 blocked positions.

Doing it one way for both costs ~5 ms per sampled token — *more than the forward pass* on a small model. Choosing per state, and caching the choice, costs 0.05 ms.

### 7. Blocking 149,000 tokens has to be explainable

A decoder that silently masks 99% of the vocabulary is very hard to debug when it masks the wrong 99%. It looks like a model problem — generation stalls, output goes stilted — when the cause is a schema that says something slightly different from what you meant.

Use `explain()` to trace a token’s bytes through the automaton. Use `bitmask()` to check whether a particular ID can be sampled. The byte trace alone cannot distinguish a control token from ordinary text with the same spelling.

```python
>>> generation.explain(token_id)
BLOCK    1904 b'true'   blocked at byte 0 ('t'); after b'' this state
                        accepts '0'-'9' '}'
```

If a generation gets stuck, `why_stuck()` can show which bytes the automaton expects and whether the vocabulary can spell them. ([test](tests/test_explain.py))

---

## Correctness

A constrained decoder makes two promises, and both are falsifiable:

- **Soundness** — it never permits a token that makes the output invalid.
- **Completeness** — it never blocks a token that would have been fine.

Soundness alone is trivial (block everything). Completeness alone is trivial (block nothing). Only together do they mean anything, and only a *differential* test can check them, because a test written from the same mental model as the implementation shares its bugs.

The oracle is Python's own `re` module, run on bytes with `fullmatch` — written by other people, decades ago, from the same specification. `hypothesis` generates patterns and subjects; the DFA and `re` must agree on every one.

```
tests/test_fuzz.py
  the DFA agrees with Python `re`                          300 cases
  prefix acceptance is consistent with matching            300 cases
  the index never allows a token that breaks the prefix    300 cases
  the index blocks nothing a brute-force walk allows       300 cases
  anything the automaton accepts is valid JSON             200 schemas
  the schema regex and `re` agree on the shortest output   200 schemas
```

Plus the property a streaming consumer actually depends on: **no adversarial walk can ever leave a valid prefix.** A sampler picks whatever it likes inside the mask, including the most perverse choice available, and the output is a valid prefix at *every* step — strictly stronger than "the final output parses". ([test](tests/test_guide.py))

```bash
uv run pytest -q          # no model or network needed
uv run mypy               # strict
uv run ruff check .
```

---

## Benchmarks

`Qwen/Qwen2.5-0.5B-Instruct` vocabulary: 151,665 tokens, 333,010 trie nodes, built in 0.4s.

| Schema | DFA states | compile | first state | all states |
|---|--:|--:|--:|--:|
| `person` | 105 | 34 ms | 0.14 ms | 1.9 s |
| `sentiment` | 50 | 15 ms | 0.05 ms | 0.001 s |
| `ticket` | 507 | 427 ms | 0.49 ms | 3.5 s |

The earlier benchmark, recorded in the README at `b5d9685`, reported **0.05–1.3 ms/token** for a warm mask on a Python list. The tensor path was outside that measurement.

`ticket` is the expensive one, and the reason is worth knowing: `maxLength: 60` turns a string into 60 counting states. Bounded strings are the single biggest driver of automaton size — drop the bound and the same schema compiles to a fraction of that. Reproduce with `python scripts/bench.py --model`.

---

## What it does not do

- **No recursive schemas.** Context-free, not regular. Refused with the reason, never approximated.
- **No numeric bounds.** `minimum`/`maximum`/`multipleOf` are arithmetic. Refused; validate after.
- **Fixed property order.** Valid output, not every valid output. (§4)
- **No `allOf` with several branches.** That is schema intersection, which this does not implement.
- **A valid prefix is not a guaranteed completion.** The mask makes invalid output impossible; it cannot make a model *want* to stop. Point it at a 100k-parameter random model and you get a legal prefix that never closes its string. Bound your strings, or use a model that can finish a sentence.
- **Pure Python.** The mask is fast enough to disappear next to a forward pass, but if you are serving thousands of concurrent streams you want `xgrammar` or `llguidance`, which are C++ and Rust respectively.

## Prior art

[Outlines](https://github.com/dottxt-ai/outlines) established the FSM-over-vocabulary approach this builds on; [XGrammar](https://github.com/mlc-ai/xgrammar) and [llguidance](https://github.com/guidance-ai/llguidance) push it much further on speed, and both handle full context-free grammars rather than only the regular subset.

Stencil keeps the core small enough to study. You can trace byte transitions to see where a token stops matching and run the differential tests against an independent reference implementation.

## License

MIT.
