"""JSON Schema -> regex, so a schema can become a DFA.

The whole approach rests on one observation: **a JSON Schema of finite depth
describes a regular language.** Arbitrary JSON does not -- balanced braces need
a stack -- but a schema fixes the nesting in advance, so the braces can be
unrolled into the pattern and a DFA suffices. That is why this file can exist
and why a recursive `$ref` is rejected instead of approximated.

Two limits are deliberate and worth knowing before you use this:

**Property order is fixed.** ``{"a": ..., "b": ...}`` is generated in the order
the schema declares. A parser must accept any order; a *generator* picks one,
and encoding all n! orders would blow up the automaton for no benefit. Output is
always valid against the schema -- it just is not every valid document.

**Optional properties are factored, not enumerated.** Each optional property
becomes a skippable group sharing one continuation, which keeps the pattern
linear in the number of properties rather than exponential.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from stencil.fsm.dfa import DFA, compile_pattern

JsonSchema = dict[str, Any]


class SchemaError(ValueError):
    """The schema cannot be compiled into a regular language."""


# --- primitive fragments ---------------------------------------------------
#
# Written out rather than generated so they can be read and checked against
# RFC 8259 by eye. These are the shapes the automaton ultimately enforces.

#: A JSON string body: any character except a control character, a quote or a
#: backslash, plus the two escape forms the spec allows.
STRING_BODY = r'([^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})'
STRING = f'"{STRING_BODY}*"'
INTEGER = r"-?(0|[1-9][0-9]*)"
NUMBER = r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?"
BOOLEAN = r"(true|false)"
NULL = r"null"

#: `format` keywords worth supporting, because these are what people actually
#: put in schemas and each one meaningfully narrows the output.
FORMATS: dict[str, str] = {
    "date": r"[0-9]{4}-[0-9]{2}-[0-9]{2}",
    "time": r"[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})?",
    "date-time": (
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})"
    ),
    "uuid": r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
    "email": r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,63}",
    "hostname": r"[A-Za-z0-9]([A-Za-z0-9\-]{0,61}[A-Za-z0-9])?(\.[A-Za-z0-9]"
    r"([A-Za-z0-9\-]{0,61}[A-Za-z0-9])?)*",
    "ipv4": r"((25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)",
    "uri": r"[A-Za-z][A-Za-z0-9+.\-]*:[^\x00-\x20\"<>\\^`{|}]*",
}

#: Whitespace JSON allows between structural characters. Configurable because
#: it is a real cost: permitting arbitrary runs multiplies states, and a model
#: that is *forced* to be compact wastes no tokens on indentation.
WHITESPACE_ANY = r"[ \t\n\r]*"
WHITESPACE_COMPACT = r""
WHITESPACE_SPACE = r" ?"

#: Guard against a schema that is technically finite but absurd.
MAX_PATTERN_LENGTH = 500_000


@dataclass(slots=True)
class SchemaOptions:
    """Knobs that change the *shape* of the generated language, not its validity."""

    #: Pattern placed between structural characters. Compact by default: it is
    #: the smallest automaton and the cheapest generation, and nothing about
    #: JSON requires whitespace.
    whitespace: str = WHITESPACE_COMPACT
    #: Cap on `maxItems`-less arrays and `maxLength`-less strings, so an
    #: unbounded repeat stays unbounded rather than being silently truncated.
    #: Set to an int to bound them instead.
    max_unbounded: int | None = None


@dataclass(slots=True)
class _Compiler:
    root: JsonSchema
    options: SchemaOptions
    #: `$ref` targets currently being expanded, to catch recursion.
    _stack: list[str] = field(default_factory=list, init=False)

    @property
    def ws(self) -> str:
        return self.options.whitespace

    def compile(self, schema: JsonSchema | bool) -> str:
        if schema is True or schema == {}:
            raise SchemaError(
                "an unconstrained schema describes all of JSON, which is not regular; "
                "give at least a `type`"
            )
        if schema is False:
            raise SchemaError("schema `false` accepts nothing, so there is nothing to generate")
        if not isinstance(schema, dict):
            raise SchemaError(f"expected a schema object, got {type(schema).__name__}")

        if "$ref" in schema:
            return self.compile_ref(schema["$ref"])
        for key in ("anyOf", "oneOf"):
            if key in schema:
                return _alt(self.compile(option) for option in schema[key])
        if "allOf" in schema:
            parts = list(schema["allOf"])
            if len(parts) != 1:
                raise SchemaError(
                    "`allOf` with several branches needs schema intersection, which this "
                    "compiler does not implement; merge the branches yourself"
                )
            return self.compile(parts[0])
        if "const" in schema:
            return _literal(json.dumps(schema["const"], separators=(",", ":")))
        if "enum" in schema:
            return _alt(_literal(json.dumps(v, separators=(",", ":"))) for v in schema["enum"])

        declared = schema.get("type")
        if declared is None:
            raise SchemaError(f"schema has no `type`, `enum`, `const` or `$ref`: {schema!r}")
        if isinstance(declared, list):
            return _alt(self.compile({**schema, "type": t}) for t in declared)

        handler = {
            "string": self.compile_string,
            "integer": self.compile_integer,
            "number": self.compile_number,
            "boolean": lambda _s: BOOLEAN,
            "null": lambda _s: NULL,
            "object": self.compile_object,
            "array": self.compile_array,
        }.get(declared)
        if handler is None:
            raise SchemaError(f"unknown type {declared!r}")
        return handler(schema)

    # -- scalars -----------------------------------------------------------

    def compile_string(self, schema: JsonSchema) -> str:
        if (pattern := schema.get("pattern")) is not None:
            # A `pattern` constrains the *contents*, so it goes inside the quotes.
            return f'"{_group(pattern)}"'
        if (fmt := schema.get("format")) is not None:
            if fmt not in FORMATS:
                raise SchemaError(
                    f"format {fmt!r} is not supported; supported: {', '.join(sorted(FORMATS))}"
                )
            return f'"{FORMATS[fmt]}"'
        lo = int(schema.get("minLength", 0))
        hi = schema.get("maxLength", self.options.max_unbounded)
        if lo == 0 and hi is None:
            return STRING
        bound = f"{{{lo},{'' if hi is None else int(hi)}}}"
        # minLength counts characters, not bytes; the automaton counts the
        # escape-or-character unit, which is the same thing for every string
        # JSON can represent.
        return f'"{STRING_BODY}{bound}"'

    def compile_integer(self, schema: JsonSchema) -> str:
        return self._bounded_number(schema, INTEGER)

    def compile_number(self, schema: JsonSchema) -> str:
        return self._bounded_number(schema, NUMBER)

    def _bounded_number(self, schema: JsonSchema, base: str) -> str:
        """Numeric bounds are *not* encoded into the automaton.

        `minimum: 18` is an arithmetic predicate, and a DFA counts states, not
        values. Encoding small integer ranges digit-by-digit is possible but the
        general case is not, so rather than support it for `0..99` and silently
        ignore it for `0..1e9`, it is refused outright when it would change the
        language and passed through when it would not.
        """
        keys = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
        present = keys & schema.keys()
        if not present:
            return base
        if schema.get("minimum") == 0 and len(present) == 1:
            return base.replace("-?", "", 1)  # non-negative is expressible
        raise SchemaError(
            f"numeric bound(s) {sorted(present)} cannot be enforced by an automaton "
            "(a DFA has no arithmetic); validate the value after generation instead"
        )

    # -- containers --------------------------------------------------------

    def compile_object(self, schema: JsonSchema) -> str:
        properties: dict[str, Any] = schema.get("properties") or {}
        required = set(schema.get("required") or ())
        extra = schema.get("additionalProperties", False)

        if not properties:
            if extra is False:
                return r"\{" + self.ws + r"\}"
            raise SchemaError(
                "an object with no `properties` and `additionalProperties` allowed is "
                "unconstrained; declare the properties you want"
            )
        if extra not in (False, None):
            raise SchemaError(
                "`additionalProperties` other than false would allow arbitrary keys, which "
                "defeats the point of constraining the output"
            )
        missing = required - properties.keys()
        if missing:
            raise SchemaError(f"required propert(ies) {sorted(missing)} are not declared")

        items = [(name, self.compile(sub), name in required) for name, sub in properties.items()]
        return r"\{" + self.ws + self._object_tail(items, 0, emitted=False) + self.ws + r"\}"

    def _object_tail(self, items: list[tuple[str, str, bool]], i: int, *, emitted: bool) -> str:
        """The rest of an object from property ``i`` onwards.

        The factoring that keeps this linear: once *something* has been emitted,
        an optional property is a skippable group followed by the **same**
        continuation either way -- so the continuation is written once. Only the
        run of optional properties before the first emitted one needs the
        branching form, which is why the cost is at worst quadratic and in
        practice linear.
        """
        if i >= len(items):
            return ""
        name, value, required = items[i]
        entry = (
            (("," + self.ws) if emitted else "")
            + _literal(json.dumps(name))
            + self.ws
            + ":"
            + self.ws
            + _group(value)
        )
        if emitted:
            tail = self._object_tail(items, i + 1, emitted=True)
            return (entry + tail) if required else (f"({entry})?" + tail)
        if required:
            return entry + self._object_tail(items, i + 1, emitted=True)
        taken = entry + self._object_tail(items, i + 1, emitted=True)
        skipped = self._object_tail(items, i + 1, emitted=False)
        return f"({taken}|{skipped})"

    def compile_array(self, schema: JsonSchema) -> str:
        items = schema.get("items")
        if items is None or items is True:
            raise SchemaError("an array needs `items` to be constrained")
        if isinstance(items, list):
            # Tuple form: a fixed sequence of differently-typed positions.
            parts = [_group(self.compile(sub)) for sub in items]
            body = ("," + self.ws).join(parts)
            return r"\[" + self.ws + body + self.ws + r"\]"

        element = _group(self.compile(items))
        lo = int(schema.get("minItems", 0))
        hi = schema.get("maxItems", self.options.max_unbounded)
        separator = "," + self.ws + element

        if hi is None:
            repeated = f"({separator})*"
            if lo <= 1:
                body = f"({element}{repeated})?" if lo == 0 else element + repeated
            else:
                body = element + f"({separator}){{{lo - 1},}}" + repeated
        else:
            hi = int(hi)
            if hi == 0:
                return r"\[" + self.ws + r"\]"
            body = element + f"({separator}){{{max(lo - 1, 0)},{hi - 1}}}"
            if lo == 0:
                body = f"({body})?"
        return r"\[" + self.ws + body + self.ws + r"\]"

    # -- refs --------------------------------------------------------------

    def compile_ref(self, ref: str) -> str:
        if not ref.startswith("#"):
            raise SchemaError(f"only local `$ref`s are supported, got {ref!r}")
        if ref in self._stack:
            chain = " -> ".join([*self._stack, ref])
            raise SchemaError(
                f"recursive $ref ({chain}): a self-referential schema describes a "
                "context-free language, which no finite automaton can accept. Bound the "
                "recursion by inlining it to a fixed depth."
            )
        target: Any = self.root
        for part in ref.lstrip("#/").split("/"):
            if not part:
                continue
            key = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or key not in target:
                raise SchemaError(f"$ref {ref!r} does not resolve")
            target = target[key]
        self._stack.append(ref)
        try:
            return self.compile(target)
        finally:
            self._stack.pop()


# --- helpers ---------------------------------------------------------------

_NEEDS_ESCAPE = set(r".^$*+?()[]{}|\\/")


def _literal(text: str) -> str:
    """Escape ``text`` so it matches itself, char by char."""
    return "".join("\\" + ch if ch in _NEEDS_ESCAPE else ch for ch in text)


def _group(pattern: str) -> str:
    """Wrap in a non-capturing-ish group unless it is already atomic.

    Purely a readability optimisation for the emitted pattern -- `(a)` and `a`
    compile to the same automaton, but the former makes `stencil explain` output
    unreadable when everything is nested five deep.
    """
    if len(pattern) == 1 or re.fullmatch(r"\\.", pattern):
        return pattern
    if pattern.startswith("(") and pattern.endswith(")") and _balanced(pattern[1:-1]):
        return pattern
    return f"({pattern})"


def _balanced(pattern: str) -> bool:
    depth = 0
    escaped = False
    for ch in pattern:
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _alt(patterns: Any) -> str:
    options = [_group(p) for p in patterns]
    if not options:
        raise SchemaError("an empty alternation accepts nothing")
    return options[0] if len(options) == 1 else "(" + "|".join(options) + ")"


# --- public API ------------------------------------------------------------


def schema_to_regex(schema: JsonSchema, options: SchemaOptions | None = None) -> str:
    """Compile a JSON Schema into an equivalent regex over JSON text."""
    compiler = _Compiler(schema, options or SchemaOptions())
    pattern = compiler.compile(schema)
    if len(pattern) > MAX_PATTERN_LENGTH:
        raise SchemaError(
            f"the compiled pattern is {len(pattern):,} characters, past the "
            f"{MAX_PATTERN_LENGTH:,} safety limit; the schema is probably deeper or "
            "wider than it looks"
        )
    return pattern


def compile_schema(schema: JsonSchema, options: SchemaOptions | None = None) -> DFA:
    """Compile a JSON Schema straight to a DFA."""
    return compile_pattern(schema_to_regex(schema, options))


__all__ = [
    "FORMATS",
    "WHITESPACE_ANY",
    "WHITESPACE_COMPACT",
    "SchemaError",
    "SchemaOptions",
    "compile_schema",
    "schema_to_regex",
]
