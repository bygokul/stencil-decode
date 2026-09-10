"""JSON Schema compilation: what it enforces, and what it refuses to fake."""

from __future__ import annotations

import itertools
import json

import pytest

from stencil.schema import (
    WHITESPACE_ANY,
    SchemaError,
    SchemaOptions,
    compile_schema,
    schema_to_regex,
)


def accepts(schema: dict, text: str, **kwargs) -> bool:
    return compile_schema(schema, SchemaOptions(**kwargs) if kwargs else None).matches(
        text.encode()
    )


# --- scalars ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("0", True),
        ("-17", True),
        ("42", True),
        ("00", False),
        ("01", False),  # JSON forbids leading zeros, and so must we
        ("1.5", False),
        ("+1", False),
        ("", False),
    ],
)
def test_integers_follow_the_json_grammar(text: str, ok: bool) -> None:
    assert accepts({"type": "integer"}, text) is ok


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ('""', True),
        ('"hi"', True),
        (r'"a\"b"', True),
        (r'"aéb"', True),
        (r'"tab\there"', True),
        ('"a', False),
        ('"a\x01b"', False),  # a raw control character is not legal in a JSON string
        (r'"a\qb"', False),  # \q is not an escape JSON defines
        ("'hi'", False),
    ],
)
def test_strings_follow_the_json_grammar(text: str, ok: bool) -> None:
    assert accepts({"type": "string"}, text) is ok


def test_a_pattern_constrains_the_contents_not_the_quotes() -> None:
    schema = {"type": "string", "pattern": r"[A-Z]{2}-[0-9]{4}"}
    assert accepts(schema, '"AB-1234"')
    assert not accepts(schema, '"ab-1234"')
    assert not accepts(schema, "AB-1234")


def test_formats_narrow_the_output() -> None:
    assert accepts({"type": "string", "format": "date"}, '"2026-09-09"')
    assert not accepts({"type": "string", "format": "date"}, '"yesterday"')
    assert accepts({"type": "string", "format": "uuid"}, '"123e4567-e89b-12d3-a456-426614174000"')


def test_an_unknown_format_is_refused_rather_than_ignored() -> None:
    """Silently dropping a constraint is worse than not supporting it.

    A caller who writes `format: "iban"` and gets unconstrained strings has been
    misled about what their schema is doing.
    """
    with pytest.raises(SchemaError, match="not supported"):
        schema_to_regex({"type": "string", "format": "iban"})


def test_enum_and_const_become_literal_alternatives() -> None:
    assert accepts({"enum": ["red", "green", 3, None]}, '"red"')
    assert accepts({"enum": ["red", "green", 3, None]}, "null")
    assert not accepts({"enum": ["red", "green"]}, '"blue"')
    assert accepts({"const": {"a": 1}}, '{"a":1}')


# --- objects ---------------------------------------------------------------


def test_required_properties_must_all_appear() -> None:
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    }
    assert accepts(schema, '{"a":1,"b":2}')
    assert not accepts(schema, '{"a":1}')
    assert not accepts(schema, "{}")


def test_optional_properties_may_be_skipped_in_any_combination() -> None:
    """The factored encoding has to stay correct for every subset.

    This is the test that catches an off-by-one in comma placement, which is the
    classic failure of the "optional property" construction.
    """
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"},
            "c": {"type": "integer"},
        },
        "required": ["b"],
    }
    for text in ['{"b":2}', '{"a":1,"b":2}', '{"b":2,"c":3}', '{"a":1,"b":2,"c":3}']:
        assert accepts(schema, text), text
        json.loads(text)
    for text in ['{"a":1}', '{"a":1,"c":3}', '{"b":2,}', '{,"b":2}', '{"c":3,"b":2}']:
        assert not accepts(schema, text), text


def _pattern_size(count: int, *, required: bool) -> int:
    schema = {
        "type": "object",
        "properties": {f"p{i}": {"type": "integer"} for i in range(count)},
        "required": [f"p{i}" for i in range(count)] if required else [],
    }
    return len(schema_to_regex(schema))


def test_required_properties_cost_linear_pattern_size() -> None:
    sizes = [_pattern_size(n, required=True) for n in (4, 8, 16, 32)]
    for smaller, larger in itertools.pairwise(sizes):
        assert larger < smaller * 2.5, "doubling the properties must roughly double the pattern"


def test_optional_properties_cost_quadratic_not_exponential() -> None:
    """The factoring exists to avoid a 2^n blow-up; this is what proves it did.

    Enumerating which subset of optional properties is present would make 16 of
    them a 65,536-branch alternation. Sharing one continuation across the
    take-it-or-skip-it choice brings that down to a quadratic cost, and the
    quadratic term only applies to the run of optional properties *before* the
    first required one -- an all-required object is linear (see above).
    """
    sizes = [_pattern_size(n, required=False) for n in (4, 8, 16)]
    ratios = [b / a for a, b in itertools.pairwise(sizes)]
    # Quadratic is ~4x per doubling. Exponential would be ~256x from 8 to 16.
    assert all(r < 5 for r in ratios), f"growth {ratios} is worse than quadratic"


def test_property_order_is_fixed_and_documented() -> None:
    """A generator picks an order; encoding all n! of them is not worth it.

    Asserted rather than left implicit, because it is the one place where valid
    JSON gets rejected and a user deserves to find that out from a test name.
    """
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    }
    assert accepts(schema, '{"a":1,"b":2}')
    assert not accepts(schema, '{"b":2,"a":1}')


def test_additional_properties_cannot_be_left_open() -> None:
    with pytest.raises(SchemaError, match="arbitrary keys"):
        schema_to_regex(
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "additionalProperties": True,
            }
        )


# --- arrays ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "ok"),
    [("[]", True), ("[1]", True), ("[1,2,3]", True), ("[1,]", False), ("[,1]", False)],
)
def test_arrays_of_integers(text: str, ok: bool) -> None:
    assert accepts({"type": "array", "items": {"type": "integer"}}, text) is ok


def test_item_bounds_are_enforced() -> None:
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3}
    assert not accepts(schema, "[1]")
    assert accepts(schema, "[1,2]")
    assert accepts(schema, "[1,2,3]")
    assert not accepts(schema, "[1,2,3,4]")


def test_tuple_form_arrays_fix_the_type_of_each_position() -> None:
    schema = {"type": "array", "items": [{"type": "integer"}, {"type": "string"}]}
    assert accepts(schema, '[1,"a"]')
    assert not accepts(schema, '["a",1]')
    assert not accepts(schema, "[1]")


# --- refs and limits -------------------------------------------------------


def test_local_refs_are_inlined() -> None:
    schema = {
        "$defs": {"id": {"type": "string", "pattern": "[0-9]+"}},
        "type": "object",
        "properties": {"id": {"$ref": "#/$defs/id"}},
        "required": ["id"],
    }
    assert accepts(schema, '{"id":"123"}')
    assert not accepts(schema, '{"id":"abc"}')


def test_a_recursive_ref_is_refused_with_the_reason() -> None:
    """The honest limit of the whole approach, stated where a user will hit it.

    A self-referential schema is context-free, and no finite automaton accepts a
    context-free language. Approximating it to some depth silently would mean
    rejecting documents the schema calls valid.
    """
    schema = {
        "$defs": {
            "node": {
                "type": "object",
                "properties": {"child": {"$ref": "#/$defs/node"}},
                "required": [],
            }
        },
        "$ref": "#/$defs/node",
    }
    with pytest.raises(SchemaError, match="context-free"):
        schema_to_regex(schema)


def test_numeric_bounds_are_refused_not_ignored() -> None:
    """A DFA has no arithmetic, and pretending otherwise is the dangerous option."""
    with pytest.raises(SchemaError, match="no arithmetic"):
        schema_to_regex({"type": "integer", "minimum": 18})
    # ...except the one bound that *is* expressible.
    assert accepts({"type": "integer", "minimum": 0}, "5")
    assert not accepts({"type": "integer", "minimum": 0}, "-5")


def test_an_unconstrained_schema_is_refused() -> None:
    with pytest.raises(SchemaError, match="not regular"):
        schema_to_regex({})


# --- whitespace ------------------------------------------------------------


def test_whitespace_is_off_by_default_and_opt_in() -> None:
    """Compact output is the default because it is smaller *and* cheaper.

    Every permitted whitespace position multiplies states and lets the model
    spend tokens on indentation nobody reads.
    """
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    assert not accepts(schema, '{"a": 1}')
    assert accepts(schema, '{"a": 1}', whitespace=WHITESPACE_ANY)
    assert accepts(schema, '{\n  "a" : 1\n}', whitespace=WHITESPACE_ANY)

    # The cost shows up in *transitions*, not states: permitted whitespace is a
    # self-loop on a state that already exists, so minimisation folds it away.
    # Worth pinning, because "more states" is the intuitive-but-wrong guess.
    compact = compile_schema(schema)
    spacious = compile_schema(schema, SchemaOptions(whitespace=WHITESPACE_ANY))
    assert spacious.state_count == compact.state_count
    assert _edges(spacious) > _edges(compact)


def _edges(dfa) -> int:
    return sum(len(t) for t in dfa.transitions)
