"""The token index: which tokens may be emitted from a given DFA state.

This is the layer the whole project exists for. The automaton reasons in bytes;
a model emits tokens; a token is several bytes at once. So for every DFA state
we need the set of tokens whose byte string can be walked from that state
without dying -- and, for each, the state it lands in.

Doing that one token at a time is |vocab| walks per state, re-walking every
shared prefix thousands of times: `{"na`, `{"nam`, `{"name` are three separate
walks over the same four bytes. Instead we walk the *vocabulary trie* and the
DFA in lockstep, so each shared prefix is walked once and a dead prefix prunes
every token beneath it. On a 32k vocabulary that is the difference between
~90ms and ~3ms per state.

The second decision is to build **lazily**. A compiled JSON schema may have
hundreds of states, but one generation visits a few dozen; materialising the
whole table costs more than the generation it serves. States are computed on
first arrival and memoised, and `stats()` reports the hit rate so the claim is
checkable rather than asserted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from stencil.fsm.dfa import DFA
from stencil.vocab import Vocabulary

#: What `advance` returns when a token is not legal from the current state.
DEAD = -1

#: A state must loop back on at least this many bytes before the wholesale
#: subtree shortcut is worth testing for. Set from measurement: below it the
#: test never fires and costs a 256-bit AND per trie node.
_WHOLESALE_MIN_LOOP = 128

#: Out-degree above which a state admits most of the vocabulary. Combined
#: with 'the wholesale shortcut cannot fire here', it is the signal that the
#: trie has nothing to prune and the plain scan is cheaper. From measurement.
_SCAN_MIN_DEGREE = 128


@dataclass(slots=True)
class IndexStats:
    states_built: int = 0
    lookups: int = 0
    cache_hits: int = 0
    trie_nodes_visited: int = 0
    tokens_scanned: int = 0

    @property
    def hit_rate(self) -> float:
        return self.cache_hits / self.lookups if self.lookups else 0.0


@dataclass(slots=True)
class TokenIndex:
    """DFA state -> {token id: next state}, built on demand.

    Instances are safe to reuse across generations and are the unit worth
    caching: compiling a schema is the expensive part, and the index amortises
    over every request that uses it.
    """

    dfa: DFA
    vocab: Vocabulary
    stats: IndexStats = field(default_factory=IndexStats)
    _cache: dict[int, dict[int, int]] = field(default_factory=dict, init=False, repr=False)
    _mask_cache: dict[tuple[int, int, int | None], tuple[bool, list[int]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _wholesale: list[int | None] | None = field(default=None, init=False, repr=False)

    # -- the core query ----------------------------------------------------

    def allowed(self, state: int) -> dict[int, int]:
        """Every token legal in ``state``, mapped to the state it leads to.

        The EOS token is *not* included; whether generation may stop is a
        different question from which text may follow, and conflating them is
        how a decoder ends up emitting a truncated-but-plausible object.
        See :meth:`may_stop`.
        """
        self.stats.lookups += 1
        cached = self._cache.get(state)
        if cached is not None:
            self.stats.cache_hits += 1
            return cached
        built = self._build(state)
        self._cache[state] = built
        self.stats.states_built += 1
        return built

    def _build(self, state: int) -> dict[int, int]:
        # Two algorithms, chosen per state, because neither wins everywhere.
        #
        # The trie walk earns its keep by pruning: a dead byte kills every token
        # sharing that prefix at once, which is 20-40x on the states where a
        # constraint actually bites. But pruning is exactly what a *permissive*
        # state does not offer, and there the walk pays 333k nodes of Python
        # overhead to conclude that almost everything is fine -- slower than
        # simply trying each token.
        #
        # The wholesale shortcut covers the common permissive case (a
        # self-looping string body). What it cannot cover is a permissive
        # *chain*: `maxLength` turns a string into counting states that advance
        # rather than loop, so there is no subtree that lands anywhere fixed.
        # That is the case this dispatch is for.
        if self._wholesale_masks()[state] is None and (
            len(self.dfa.transitions[state]) >= _SCAN_MIN_DEGREE
        ):
            return self._build_by_scan(state)
        return self._build_by_trie(state)

    def _build_by_scan(self, state: int) -> dict[int, int]:
        """Try each canonical text token when there is little to prune."""
        walk = self.dfa.walk
        out: dict[int, int] = {}
        # Trie terminals already exclude control tokens and duplicate spellings.
        tokens = self.vocab.tokens
        order = self.vocab._order
        for token_id in order:
            end = walk(state, tokens[token_id])
            if end is not None:
                out[token_id] = end
        self.stats.tokens_scanned += len(order)
        return out

    def _build_by_trie(self, state: int) -> dict[int, int]:
        vocab = self.vocab
        transitions = self.dfa.transitions
        out: dict[int, int] = {}

        # Local bindings, not style noise: this loop runs once per trie node and
        # a 151k-token vocabulary is 333k nodes, so an attribute lookup or a
        # method call in here is a third of a million of them.
        children = vocab._children
        terminal = vocab._terminal
        subtree_mask = vocab._subtree_mask
        ranges = vocab._range
        order = vocab._order
        wholesale = self._wholesale_masks()

        # Depth-first over (trie node, DFA state). The pairing is the whole
        # trick: one trie edge is one byte, so the DFA advances in lockstep and
        # a dead byte prunes the entire subtree of tokens sharing that prefix.
        stack: list[tuple[int, int]] = [(0, state)]
        visited = 0
        while stack:
            node, current = stack.pop()
            visited += 1
            token_id = terminal[node]
            if token_id is not None:
                out[token_id] = current

            # Wholesale shortcut. If every byte anywhere below this node is one
            # the current state loops back on, the whole subtree is legal and
            # lands right back here -- no descent needed. This is what rescues
            # the permissive states: inside an unbounded JSON string the DFA
            # self-loops on ~250 bytes, so one bitmask test at a shallow node
            # admits most of the vocabulary at once.
            #
            # `wholesale[current]` is None for states where the test could never
            # fire, which keeps it from being pure overhead there. `maxLength`
            # is the case that matters: it turns a string into a chain of
            # counting states that advance rather than loop, and the shortcut
            # cannot help a chain.
            loop = wholesale[current]
            if loop is not None and subtree_mask[node] & ~loop == 0:
                lo, hi = ranges[node]
                for allowed in order[lo:hi]:
                    if allowed not in out:
                        out[allowed] = current
                continue

            edges = transitions[current]
            for byte, child in children[node].items():
                nxt = edges.get(byte)
                if nxt is not None:
                    stack.append((child, nxt))
        self.stats.trie_nodes_visited += visited
        return out

    def _wholesale_masks(self) -> list[int | None]:
        """Per state: the self-loop byte mask, or None if it is not worth testing.

        Built once per index. A state qualifies only if it loops back on enough
        bytes that a whole subtree could plausibly consist of them; below that
        threshold the test would run at every node and never fire.
        """
        if self._wholesale is None:
            masks: list[int | None] = []
            for state, edges in enumerate(self.dfa.transitions):
                mask = 0
                for byte, target in edges.items():
                    if target == state:
                        mask |= 1 << byte
                masks.append(mask if mask.bit_count() >= _WHOLESALE_MIN_LOOP else None)
            self._wholesale = masks
        return self._wholesale

    # -- generation-time helpers ------------------------------------------

    def advance(self, state: int, token_id: int) -> int:
        """The state after emitting ``token_id``, or :data:`DEAD` if illegal."""
        return self.allowed(state).get(token_id, DEAD)

    def may_stop(self, state: int) -> bool:
        """True when the text so far is a complete match and EOS is allowed."""
        return state in self.dfa.accepting

    @property
    def start(self) -> int:
        return self.dfa.start

    def is_terminal(self, state: int) -> bool:
        """True when the state accepts and nothing may follow -- generation is done."""
        return state in self.dfa.accepting and not self.dfa.transitions[state]

    # -- masking -----------------------------------------------------------

    def mask_plan(self, state: int, width: int, eos: int | None) -> tuple[bool, list[int]]:
        """The cheaper of the two ways to apply this state's mask.

        Masking is only ever "write the small set". Which set is small depends
        entirely on the state, and the two extremes are both common:

        * ``{`` at the start of an object: 2 tokens allowed out of 151,665, so
          blanking the vector and restoring 2 values is trivially cheap.
        * inside a string body: ~149,000 tokens allowed, so blanking and
          restoring is 149,000 Python stores -- slower than the model's forward
          pass on a small model -- while writing the ~2,600 *blocked* positions
          is nothing.

        Returns (restore_mode, ids). ``restore_mode`` means "blank everything,
        then put these back"; otherwise "write ``blocked`` at these positions".
        Both lists are cached per state, since a generation revisits states
        constantly.
        """
        key = (state, width, eos)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        allowed = self.allowed(state)
        keep = [t for t in allowed if t < width]
        if eos is not None and eos < width and self.may_stop(state):
            keep.append(eos)
        if len(keep) * 2 <= width:
            plan = (True, keep)
        else:
            permitted = set(keep)
            plan = (False, [t for t in range(width) if t not in permitted])
        self._mask_cache[key] = plan
        return plan

    # -- diagnostics -------------------------------------------------------

    def cached_states(self) -> int:
        return len(self._cache)

    def prefetch(self) -> None:
        """Build every reachable state up front.

        Only worth it for a server warming a hot schema; the default laziness is
        the right call for a one-shot generation, and `scripts/bench.py`
        measures both so the choice is informed rather than assumed.
        """
        seen = {self.dfa.start}
        queue = [self.dfa.start]
        while queue:
            for nxt in self.allowed(queue.pop()).values():
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)


__all__ = ["DEAD", "IndexStats", "TokenIndex"]
