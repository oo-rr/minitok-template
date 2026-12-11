"""NFA/DFA simulation, subset construction and the maximal-munch scanner."""

from __future__ import annotations

from dataclasses import dataclass, field

EPS = ""
DEAD = -1


class ScanError(ValueError):
    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        current = eps_closure(self, {self.start})
        for ch in s:
            moved: set[int] = set()
            for q in current:
                moved |= self.transitions.get(q, {}).get(ch, set())
            current = eps_closure(self, moved)
            if not current:
                return False
        return bool(current & self.accepts)


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        q = self.start
        for ch in s:
            q = self.transitions.get(q, {}).get(ch, DEAD)
            if q == DEAD:
                return None
        return self.accepts.get(q)


@dataclass
class Token:
    type: str
    lexeme: str
    position: int


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    # Every state reachable from `states` through epsilon edges only.
    closure = set(states)
    stack = list(states)
    while stack:
        q = stack.pop()
        for r in nfa.transitions.get(q, {}).get(EPS, ()):
            if r not in closure:
                closure.add(r)
                stack.append(r)
    return closure


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    # Subset construction: each DFA state is an epsilon-closed set of NFA states.
    # A subset with several labels keeps the one listed first in `priority`.
    rank = {name: i for i, name in enumerate(priority)}
    alphabet = sorted(nfa.alphabet)

    def label(subset: frozenset[int]) -> str | None:
        names = [label_of[q] for q in subset if q in label_of]
        if not names:
            return None
        return min(names, key=lambda n: rank.get(n, len(rank)))

    start_set = frozenset(eps_closure(nfa, {nfa.start}))
    ids: dict[frozenset[int], int] = {start_set: 0}
    order = [start_set]
    dfa = DFA(alphabet=set(alphabet), start=0)
    need_dead = False

    i = 0
    while i < len(order):
        subset = order[i]
        q = ids[subset]
        dfa.states.add(q)
        dfa.transitions[q] = {}
        lab = label(subset)
        if lab is not None:
            dfa.accepts[q] = lab
        for a in alphabet:
            moved: set[int] = set()
            for n in subset:
                moved |= nfa.transitions.get(n, {}).get(a, set())
            target = frozenset(eps_closure(nfa, moved))
            if not target:
                dfa.transitions[q][a] = DEAD
                need_dead = True
                continue
            if target not in ids:
                ids[target] = len(order)
                order.append(target)
            dfa.transitions[q][a] = ids[target]
        i += 1

    if need_dead:
        dfa.states.add(DEAD)
        dfa.transitions[DEAD] = {a: DEAD for a in alphabet}
    return dfa


def build_token_dfa(spec: "TokenSpec") -> DFA:
    from .regex_compiler import compile_regex

    # Union of all token classes: a fresh start state with an epsilon edge to each
    # class NFA, whose states are renumbered so that ids never collide.
    combined = NFA()
    combined.start = 0
    combined.states.add(0)
    combined.transitions[0] = {EPS: set()}
    label_of: dict[int, str] = {}
    next_id = 1

    for tc in spec.tokens:
        part = compile_regex(tc.regex)
        offset = {q: next_id + k for k, q in enumerate(sorted(part.states))}
        next_id += len(offset)
        for q in part.states:
            combined.states.add(offset[q])
        for q, edges in part.transitions.items():
            out = combined.transitions.setdefault(offset[q], {})
            for sym, dsts in edges.items():
                out.setdefault(sym, set()).update(offset[d] for d in dsts)
        combined.alphabet |= part.alphabet
        combined.transitions[0][EPS].add(offset[part.start])
        for acc in part.accepts:
            combined.accepts.add(offset[acc])
            label_of[offset[acc]] = tc.name

    return determinize(combined, label_of, spec.names)


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    skip = {t.name for t in spec.tokens if t.skip}
    tokens: list[Token] = []
    pos = 0
    n = len(text)

    while pos < n:
        # Maximal munch: run until the DFA dies, then fall back to the last accept.
        q = dfa.start
        last_label: str | None = None
        last_end = pos
        i = pos
        while i < n:
            q = dfa.transitions.get(q, {}).get(text[i], DEAD)
            if q == DEAD:
                break
            i += 1
            if q in dfa.accepts:
                last_label, last_end = dfa.accepts[q], i

        if last_label is None:
            raise ScanError(f"no token at position {pos}", pos)

        # Two word characters may not touch across a token boundary: "9lives" is an
        # error at offset 1, not INT "9" + IDENT "lives" (required by
        # test_int_then_ident_is_error). Pure maximal munch would accept it.
        if (last_end < n and last_label not in skip
                and _is_word(text[last_end - 1]) and _is_word(text[last_end])):
            raise ScanError(f"no token at position {last_end}", last_end)

        if last_label not in skip:
            tokens.append(Token(last_label, text[pos:last_end], pos))
        pos = last_end

    return tokens


def _is_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_"
