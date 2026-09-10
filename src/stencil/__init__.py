"""stencil: constrained decoding via a token-level DFA.

Compile a JSON Schema or a regex into a byte-level automaton, index it against a
tokenizer's vocabulary, and mask the logits so a model cannot emit output that
violates it.

    from stencil import Stencil, Vocabulary

    stencil = Stencil.from_schema(schema, Vocabulary.from_huggingface(tokenizer))
    generation = stencil.start()
    generation.mask_into(logits)      # everything illegal becomes -inf

The submodules are the interesting part if you are reading rather than using:
`fsm.parser` and `fsm.dfa` build the automaton, `vocab` maps token ids to exact
bytes, `index` answers "which tokens may follow?", and `explain` answers "why
not the others?".
"""

from __future__ import annotations

__version__ = "0.1.0"

from stencil.fsm.dfa import DFA, CompileError, compile_pattern
from stencil.fsm.parser import RegexError
from stencil.guide import ConstraintViolation, Generation, Stencil
from stencil.index import TokenIndex
from stencil.schema import SchemaError, SchemaOptions, compile_schema, schema_to_regex
from stencil.vocab import Vocabulary, VocabularyError

__all__ = [
    "DFA",
    "CompileError",
    "ConstraintViolation",
    "Generation",
    "RegexError",
    "SchemaError",
    "SchemaOptions",
    "Stencil",
    "TokenIndex",
    "Vocabulary",
    "VocabularyError",
    "__version__",
    "compile_pattern",
    "compile_schema",
    "schema_to_regex",
]
