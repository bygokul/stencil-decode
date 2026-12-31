"""`stencil` -- inspect a constraint before you trust a model to it.

The commands are all about *looking* at the compiled artefact, because that is
the part users cannot otherwise see. A schema becomes a regex becomes an
automaton becomes a mask over 150,000 tokens, and every one of those steps can
quietly say something other than what its author meant.

    stencil compile schema.json      what the schema actually compiled to
    stencil check schema.json '{..}' does this text satisfy it, and where not
    stencil explain schema.json '{"' what may come next, and why not the rest
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

try:
    import typer
    from rich.console import Console
    from rich.table import Table
except ModuleNotFoundError:  # pragma: no cover - the CLI is an optional extra
    print(
        "From the stencil-decode checkout, run: uv sync --frozen --no-dev --extra cli",
        file=sys.stderr,
    )
    raise SystemExit(1) from None

from stencil.explain import describe_bytes, describe_state, explain_token_at
from stencil.fsm.dfa import DFA, compile_pattern
from stencil.guide import Stencil
from stencil.schema import WHITESPACE_ANY, SchemaError, SchemaOptions, schema_to_regex
from stencil.vocab import Vocabulary

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()
errors = Console(stderr=True, soft_wrap=True)

SchemaArg = Annotated[Path, typer.Argument(help="A JSON Schema file, or a regex with --regex.")]
WhitespaceOpt = Annotated[bool, typer.Option("--whitespace", help="Permit JSON whitespace.")]
TokenizerOpt = Annotated[
    str | None,
    typer.Option("--tokenizer", "-t", help="A HuggingFace tokenizer id, for token-level output."),
]


def _load(source: Path, *, regex: bool, whitespace: bool) -> tuple[str, dict[str, Any] | None]:
    if regex:
        return str(source), None
    try:
        schema = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.print(f"[red]could not read schema:[/red] {exc}")
        raise typer.Exit(2) from exc
    options = SchemaOptions(whitespace=WHITESPACE_ANY if whitespace else "")
    try:
        return schema_to_regex(schema, options), schema
    except SchemaError as exc:
        errors.print(f"[red]schema cannot be compiled:[/red] {exc}")
        raise typer.Exit(2) from exc


def _vocab(tokenizer: str | None) -> Vocabulary | None:
    if tokenizer is None:
        return None
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError:
        errors.print(
            "[red]--tokenizer needs the hf extra.[/red] From the stencil-decode checkout, run: "
            "uv sync --frozen --no-dev --extra cli --extra hf"
        )
        raise typer.Exit(2) from None
    return Vocabulary.from_huggingface(AutoTokenizer.from_pretrained(tokenizer))


@app.command()
def compile(
    source: SchemaArg,
    regex: Annotated[bool, typer.Option("--regex", help="Treat the argument as a regex.")] = False,
    whitespace: WhitespaceOpt = False,
    tokenizer: TokenizerOpt = None,
    show_pattern: Annotated[bool, typer.Option("--pattern", help="Print the regex.")] = False,
) -> None:
    """Compile a constraint and report what it became."""
    pattern, _ = _load(source, regex=regex, whitespace=whitespace)
    dfa = compile_pattern(pattern)

    table = Table(show_header=False, box=None)
    table.add_row("pattern length", f"{len(pattern):,} chars")
    table.add_row("DFA states", f"{dfa.state_count:,}")
    table.add_row("byte transitions", f"{sum(len(t) for t in dfa.transitions):,}")
    table.add_row("accepting states", f"{len(dfa.accepting):,}")
    shortest = _shortest(dfa)
    table.add_row("shortest output", repr(shortest.decode("utf-8", "replace")) if shortest else "—")

    vocab = _vocab(tokenizer)
    if vocab is not None:
        stencil = Stencil.from_regex(pattern, vocab)
        allowed = stencil.allowed(stencil.initial_state())
        table.add_row("vocabulary", f"{len(vocab):,} tokens ({vocab.name})")
        table.add_row(
            "allowed at step 1",
            f"{len(allowed):,} tokens ({1 - len(allowed) / len(vocab):.2%} blocked)",
        )
    console.print(table)
    if show_pattern:
        console.print()
        console.print(pattern, highlight=False, soft_wrap=True)


@app.command()
def check(
    source: SchemaArg,
    text: Annotated[str, typer.Argument(help="The candidate output.")],
    regex: Annotated[bool, typer.Option("--regex")] = False,
    whitespace: WhitespaceOpt = False,
) -> None:
    """Say whether TEXT satisfies the constraint, and if not, exactly where it stops."""
    pattern, _ = _load(source, regex=regex, whitespace=whitespace)
    dfa = compile_pattern(pattern)
    data = text.encode("utf-8")

    if dfa.matches(data):
        console.print("[green]match[/green] — a complete, valid output")
        raise typer.Exit(0)

    # Walk to the first byte with no transition, which is the useful answer.
    state = dfa.start
    for offset, byte in enumerate(data):
        nxt = dfa.step(state, byte)
        if nxt is None:
            console.print(f"[red]rejected[/red] at byte {offset}")
            console.print(f"  accepted so far: {data[:offset].decode('utf-8', 'replace')!r}")
            console.print(f"  found:           {chr(byte)!r}")
            console.print(f"  expected:        {describe_bytes(dfa.allowed_bytes(state))}")
            raise typer.Exit(1)
        state = nxt
    console.print("[yellow]incomplete[/yellow] — a valid prefix, but not a complete output")
    console.print(f"  could continue with: {describe_bytes(dfa.allowed_bytes(state))}")
    raise typer.Exit(1)


@app.command()
def explain(
    source: SchemaArg,
    prefix: Annotated[str, typer.Argument(help="Output generated so far.")] = "",
    regex: Annotated[bool, typer.Option("--regex")] = False,
    whitespace: WhitespaceOpt = False,
    tokenizer: TokenizerOpt = None,
    limit: Annotated[int, typer.Option("--limit", "-n", help="Rows to show.")] = 15,
) -> None:
    """Show what may follow PREFIX -- and, with a tokenizer, why other tokens cannot."""
    pattern, _ = _load(source, regex=regex, whitespace=whitespace)
    dfa = compile_pattern(pattern)
    state = dfa.walk(dfa.start, prefix.encode("utf-8"))
    if state is None:
        errors.print(f"[red]{prefix!r} is not a valid prefix;[/red] run `stencil check` to see why")
        raise typer.Exit(1)

    console.print(f"after {prefix!r}: state {state}")
    console.print(f"  next byte must be: {describe_bytes(dfa.allowed_bytes(state))}")
    console.print(f"  may stop here:     {'yes' if state in dfa.accepting else 'no'}")

    vocab = _vocab(tokenizer)
    if vocab is None:
        return

    stencil = Stencil.from_regex(pattern, vocab)
    console.print(f"\n{describe_state(stencil, state)}\n")
    allowed = sorted(stencil.allowed(state))
    table = Table("verdict", "id", "bytes", "why")
    for token_id in allowed[:limit]:
        verdict = explain_token_at(stencil, state, token_id)
        table.add_row("[green]allow[/green]", str(token_id), repr(verdict.token_bytes), "")
    shown = {t for t in allowed[:limit]}
    for token_id in range(min(len(vocab), 4000)):
        if len(table.rows) >= limit * 2:
            break
        if token_id in shown or not vocab.bytes_of(token_id):
            continue
        verdict = explain_token_at(stencil, state, token_id)
        if verdict.allowed:
            continue
        table.add_row("[red]block[/red]", str(token_id), repr(verdict.token_bytes), verdict.reason)
    console.print(table)


def _shortest(dfa: DFA, limit: int = 400) -> bytes | None:
    seen = {dfa.start}
    queue: list[tuple[int, bytes]] = [(dfa.start, b"")]
    while queue:
        state, prefix = queue.pop(0)
        if state in dfa.accepting:
            return prefix
        if len(prefix) > limit:
            continue
        for byte, target in sorted(dfa.transitions[state].items()):
            if target not in seen:
                seen.add(target)
                queue.append((target, prefix + bytes([byte])))
    return None


if __name__ == "__main__":  # pragma: no cover
    app()
