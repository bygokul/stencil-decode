"""Compile a byte-level regex AST into a minimal DFA.

Thompson construction to an NFA, subset construction to a DFA, Hopcroft to
minimise. Textbook, and deliberately so: the interesting engineering in this
project is the *token* layer on top (see stencil/index.py), and the only way
that layer can be trusted is if the automaton underneath is boring and provably
right.

Two decisions are worth calling out.

**Transitions are stored as byte-class partitions, not 256 separate edges.** A
JSON string body is `[^"\\\\]`, i.e. 254 bytes that all behave identically. Keeping
them as one partition class is the difference between a table with millions of
entries and one with thousands, and it is what makes the token index cheap to
build later.

**There is no error state.** A missing transition means "dead", and a dead
transition means the byte is illegal. Materialising a sink state would double
the table for no information.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from stencil.fsm.parser import Alt, ByteSet, Concat, Empty, Node, RegexError, Repeat, parse

#: A regex whose repetition bounds expand past this is rejected rather than
#: silently eating all available memory: `a{1,10000}` is 10k NFA fragments.
MAX_REPEAT_EXPANSION = 1000

#: Subset construction on a pathological pattern can blow up exponentially.
#: Refusing loudly at a known limit beats an unkillable process.
MAX_DFA_STATES = 50_000


class CompileError(ValueError):
    """The pattern is valid but too large to compile within the safety limits."""


# ---------------------------------------------------------------------------
# NFA
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _NFA:
    """Thompson-style fragment set: states are ints, epsilon edges are explicit."""

    # state -> byte -> {states}. Byte edges only; epsilons live separately.
    moves: list[dict[int, set[int]]] = field(default_factory=list)
    epsilon: list[set[int]] = field(default_factory=list)
    start: int = 0
    accept: int = 0

    def new_state(self) -> int:
        self.moves.append({})
        self.epsilon.append(set())
        return len(self.moves) - 1

    def add_byte(self, src: int, byte: int, dst: int) -> None:
        self.moves[src].setdefault(byte, set()).add(dst)

    def add_epsilon(self, src: int, dst: int) -> None:
        self.epsilon[src].add(dst)

    def closure(self, states: frozenset[int]) -> frozenset[int]:
        """All states reachable from ``states`` without consuming a byte."""
        stack = list(states)
        seen = set(states)
        while stack:
            for nxt in self.epsilon[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return frozenset(seen)


def _build(nfa: _NFA, node: Node) -> tuple[int, int]:
    """Return (entry, exit) for ``node``, appending states to ``nfa``."""
    if isinstance(node, Empty):
        state = nfa.new_state()
        return state, state

    if isinstance(node, ByteSet):
        entry, exit_ = nfa.new_state(), nfa.new_state()
        for byte in node.allowed:
            nfa.add_byte(entry, byte, exit_)
        return entry, exit_

    if isinstance(node, Concat):
        if not node.parts:  # Concat(()) is the empty string
            state = nfa.new_state()
            return state, state
        entry, exit_ = _build(nfa, node.parts[0])
        for part in node.parts[1:]:
            p_entry, p_exit = _build(nfa, part)
            nfa.add_epsilon(exit_, p_entry)
            exit_ = p_exit
        return entry, exit_

    if isinstance(node, Alt):
        entry, exit_ = nfa.new_state(), nfa.new_state()
        for option in node.options:
            o_entry, o_exit = _build(nfa, option)
            nfa.add_epsilon(entry, o_entry)
            nfa.add_epsilon(o_exit, exit_)
        return entry, exit_

    if isinstance(node, Repeat):
        return _build_repeat(nfa, node)

    raise AssertionError(f"unhandled node {node!r}")


def _build_repeat(nfa: _NFA, node: Repeat) -> tuple[int, int]:
    """`a{lo,hi}` becomes `lo` mandatory copies then `hi-lo` optional ones.

    Copies rather than a counter because a DFA has no counter -- the bound has
    to live in the state graph. That is also why the expansion is capped.
    """
    lo, hi = node.lo, node.hi
    span = MAX_REPEAT_EXPANSION if hi is None else hi
    if lo > MAX_REPEAT_EXPANSION or span > MAX_REPEAT_EXPANSION:
        raise CompileError(
            f"repetition {{{lo},{'' if hi is None else hi}}} expands past the "
            f"{MAX_REPEAT_EXPANSION}-copy safety limit"
        )

    entry = nfa.new_state()
    cursor = entry
    for _ in range(lo):
        c_entry, c_exit = _build(nfa, node.node)
        nfa.add_epsilon(cursor, c_entry)
        cursor = c_exit

    exit_ = nfa.new_state()
    if hi is None:
        # Unbounded tail: one copy that loops back on itself.
        loop_entry, loop_exit = _build(nfa, node.node)
        nfa.add_epsilon(cursor, loop_entry)
        nfa.add_epsilon(loop_exit, loop_entry)
        nfa.add_epsilon(loop_exit, exit_)
        nfa.add_epsilon(cursor, exit_)
        return entry, exit_

    for _ in range(hi - lo):
        # Each optional copy may be skipped, so every one of them can exit.
        nfa.add_epsilon(cursor, exit_)
        c_entry, c_exit = _build(nfa, node.node)
        nfa.add_epsilon(cursor, c_entry)
        cursor = c_exit
    nfa.add_epsilon(cursor, exit_)
    return entry, exit_


# ---------------------------------------------------------------------------
# DFA
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class DFA:
    """A deterministic byte automaton.

    ``transitions[state]`` maps a byte to the next state. Absent means dead.
    Everything downstream treats a DFA as immutable and shareable, because a
    compiled schema is cached and reused across many generations.
    """

    #: state -> byte -> state
    transitions: tuple[dict[int, int], ...]
    start: int
    accepting: frozenset[int]
    #: The source pattern, kept for error messages and `stencil explain`.
    pattern: str = ""

    @property
    def state_count(self) -> int:
        return len(self.transitions)

    def step(self, state: int, byte: int) -> int | None:
        return self.transitions[state].get(byte)

    def walk(self, state: int, data: bytes) -> int | None:
        """Advance through every byte of ``data``, or None if it goes dead."""
        current: int | None = state
        for byte in data:
            if current is None:
                return None
            current = self.transitions[current].get(byte)
        return current

    def matches(self, data: bytes) -> bool:
        end = self.walk(self.start, data)
        return end is not None and end in self.accepting

    def is_prefix(self, data: bytes) -> bool:
        """True when ``data`` could still be extended into a match.

        This -- not `matches` -- is the question constrained decoding asks at
        every step, because generation is always looking at a partial string.
        """
        return self.walk(self.start, data) is not None

    def allowed_bytes(self, state: int) -> frozenset[int]:
        return frozenset(self.transitions[state])


def compile_pattern(pattern: str) -> DFA:
    """Compile a regex string straight to a minimal DFA."""
    return compile_ast(parse(pattern), pattern)


def compile_ast(node: Node, pattern: str = "") -> DFA:
    nfa = _NFA()
    start, accept = _build(nfa, node)
    nfa.start, nfa.accept = start, accept
    return _minimise(_determinise(nfa, pattern))


def _determinise(nfa: _NFA, pattern: str) -> DFA:
    """Subset construction, grouping bytes that lead to the same subset."""
    start_set = nfa.closure(frozenset({nfa.start}))
    index: dict[frozenset[int], int] = {start_set: 0}
    transitions: list[dict[int, int]] = [{}]
    accepting: set[int] = set()
    queue = [start_set]

    while queue:
        current = queue.pop()
        state_id = index[current]
        if nfa.accept in current:
            accepting.add(state_id)

        # Collect every byte edge out of the subset in one pass, so we touch
        # each NFA state once instead of once per candidate byte.
        by_byte: dict[int, set[int]] = defaultdict(set)
        for nfa_state in current:
            for byte, targets in nfa.moves[nfa_state].items():
                by_byte[byte] |= targets

        for byte, targets in by_byte.items():
            destination = nfa.closure(frozenset(targets))
            existing = index.get(destination)
            if existing is None:
                if len(index) >= MAX_DFA_STATES:
                    raise CompileError(
                        f"pattern needs more than {MAX_DFA_STATES} DFA states; "
                        "it is almost certainly not what you meant"
                    )
                existing = len(index)
                index[destination] = existing
                transitions.append({})
                queue.append(destination)
            transitions[state_id][byte] = existing

    return DFA(tuple(transitions), 0, frozenset(accepting), pattern)


def _minimise(dfa: DFA) -> DFA:
    """Hopcroft partition refinement, plus removal of states that can never accept.

    Dropping the dead states is not cosmetic. The token index in index.py does
    work proportional to the number of states, and an unminimised JSON automaton
    carries a long tail of states that differ only in how they got there.
    """
    live = _live_states(dfa)
    if not live:
        # Nothing accepts: a single dead start state, and every byte illegal.
        return DFA(({},), 0, frozenset(), dfa.pattern)

    partitions: list[set[int]] = []
    accepting = {s for s in live if s in dfa.accepting}
    rejecting = live - accepting
    if accepting:
        partitions.append(accepting)
    if rejecting:
        partitions.append(rejecting)

    # Refine until no block splits. Bytes are the alphabet; only bytes that
    # actually appear are worth splitting on.
    alphabet = {b for state in live for b in dfa.transitions[state]}
    changed = True
    while changed:
        changed = False
        for byte in alphabet:
            block_of = {s: i for i, block in enumerate(partitions) for s in block}
            new_partitions: list[set[int]] = []
            for block in partitions:
                split: dict[int | None, set[int]] = defaultdict(set)
                for state in block:
                    target = dfa.transitions[state].get(byte)
                    split[block_of.get(target) if target is not None else None].add(state)
                if len(split) > 1:
                    changed = True
                new_partitions.extend(split.values())
            partitions = new_partitions

    # Renumber so the start state is 0, which keeps serialised DFAs stable.
    block_of = {s: i for i, block in enumerate(partitions) for s in block}
    start_block = block_of.get(dfa.start, 0)
    order = [start_block] + [i for i in range(len(partitions)) if i != start_block]
    renumber = {old: new for new, old in enumerate(order)}

    transitions: list[dict[int, int]] = [{} for _ in partitions]
    new_accepting: set[int] = set()
    for old_block, block in enumerate(partitions):
        representative = next(iter(block))
        new_id = renumber[old_block]
        for byte, target in dfa.transitions[representative].items():
            if target in block_of:
                transitions[new_id][byte] = renumber[block_of[target]]
        if representative in dfa.accepting:
            new_accepting.add(new_id)

    return DFA(tuple(transitions), 0, frozenset(new_accepting), dfa.pattern)


def _live_states(dfa: DFA) -> set[int]:
    """States from which an accepting state is still reachable.

    Computed by walking the reversed graph out of the accepting set, then
    intersected with what is reachable from the start.
    """
    backwards: dict[int, set[int]] = defaultdict(set)
    for state, edges in enumerate(dfa.transitions):
        for target in edges.values():
            backwards[target].add(state)

    can_accept = set(dfa.accepting)
    stack = list(dfa.accepting)
    while stack:
        for previous in backwards[stack.pop()]:
            if previous not in can_accept:
                can_accept.add(previous)
                stack.append(previous)

    reachable = {dfa.start}
    stack = [dfa.start]
    while stack:
        for target in dfa.transitions[stack.pop()].values():
            if target not in reachable:
                reachable.add(target)
                stack.append(target)

    return can_accept & reachable


__all__ = ["DFA", "CompileError", "RegexError", "compile_ast", "compile_pattern"]
