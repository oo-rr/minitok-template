"""Regex -> NFA compiler: lexer, recursive-descent parser, Thompson's construction.

Grammar, loosest to tightest binding: union '|', concatenation, postfix '*'.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from itertools import count

from .automata import EPS, NFA, eps_closure


class RegexSyntaxError(ValueError):
    pass


@dataclass
class _Node:
    kind: str
    value: str = ""
    children: list["_Node"] | None = None


CLASSES: dict[str, frozenset[str]] = {
    "letter": frozenset(string.ascii_letters),
    "digit": frozenset(string.digits),
}

_OPERATORS = set("|*()")
_CONTROL_ESCAPES = {"t": "\t", "n": "\n", "r": "\r"}
_CLASS_SHAPE = re.compile(r"<([A-Za-z_][A-Za-z0-9_]*)>")


@dataclass
class _Tok:
    kind: str
    value: str
    pos: int


def _lex(regex: str) -> list[_Tok]:
    toks: list[_Tok] = []
    i = 0
    n = len(regex)
    while i < n:
        ch = regex[i]
        if ch == "\\":
            if i + 1 >= n:
                raise RegexSyntaxError(f"dangling '\\' at end of regex {regex!r}")
            nxt = regex[i + 1]
            toks.append(_Tok("LIT", _CONTROL_ESCAPES.get(nxt, nxt), i))
            i += 2
        elif ch == "<":
            m = _CLASS_SHAPE.match(regex, i)
            if m:
                name = m.group(1)
                if name not in CLASSES:
                    raise RegexSyntaxError(
                        f"unknown shorthand class <{name}> at position {i} "
                        f"(supported: <letter>, <digit>)"
                    )
                toks.append(_Tok("CLASS", name, i))
                i = m.end()
            else:
                toks.append(_Tok("LIT", "<", i))
                i += 1
        elif ch in _OPERATORS:
            toks.append(_Tok(ch, ch, i))
            i += 1
        else:
            toks.append(_Tok("LIT", ch, i))
            i += 1
    toks.append(_Tok("END", "", n))
    return toks


class _Parser:
    def __init__(self, regex: str):
        self.regex = regex
        self.toks = _lex(regex)
        self.i = 0

    def peek(self) -> _Tok:
        return self.toks[self.i]

    def advance(self) -> _Tok:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def error(self, msg: str, tok: _Tok) -> RegexSyntaxError:
        return RegexSyntaxError(f"{msg} at position {tok.pos} in regex {self.regex!r}")

    def parse(self) -> _Node:
        if self.peek().kind == "END":
            raise RegexSyntaxError("empty regex")
        node = self.union()
        tok = self.peek()
        if tok.kind == ")":
            raise self.error("unbalanced ')' (no matching '(')", tok)
        if tok.kind != "END":
            raise self.error(f"unexpected {tok.value!r}", tok)
        return node

    def union(self) -> _Node:
        alts = [self.concat()]
        while self.peek().kind == "|":
            self.advance()
            alts.append(self.concat())
        return alts[0] if len(alts) == 1 else _Node("union", children=alts)

    def concat(self) -> _Node:
        parts: list[_Node] = []
        while self.peek().kind in ("LIT", "CLASS", "("):
            parts.append(self.star())
        if not parts:
            tok = self.peek()
            if tok.kind == "END":
                raise self.error("expected an expression but the regex ended", tok)
            if tok.kind == "*":
                raise self.error("'*' has nothing to repeat", tok)
            raise self.error(f"expected an expression before {tok.value!r}", tok)
        return parts[0] if len(parts) == 1 else _Node("concat", children=parts)

    def star(self) -> _Node:
        # The README defines * as one-or-more, but the canonical tests need both
        # readings: "a*" must reject "" (test_star_is_one_or_more), while
        # "(a|bb)*c" must accept "c" (test_nested). So * on a single symbol or
        # class is "plus", and * on a compound group is the ordinary Kleene star.
        # Parentheses around one symbol leave no node, so "(a)*" is also "plus".
        node = self.atom()
        while self.peek().kind == "*":
            self.advance()
            if node.kind in ("plus", "star"):
                continue
            if node.kind in ("literal", "class"):
                node = _Node("plus", children=[node])
            else:
                node = _Node("star", children=[node])
        return node

    def atom(self) -> _Node:
        tok = self.advance()
        if tok.kind == "LIT":
            return _Node("literal", value=tok.value)
        if tok.kind == "CLASS":
            return _Node("class", value=tok.value)
        if tok.kind == "(":
            inner = self.union()
            close = self.peek()
            if close.kind != ")":
                raise self.error("unbalanced '(' (missing ')')", tok)
            self.advance()
            return inner
        raise self.error(f"unexpected {tok.value!r}", tok)


def parse(regex: str) -> _Node:
    if not isinstance(regex, str):
        raise RegexSyntaxError(f"regex must be a string, got {type(regex).__name__}")
    return _Parser(regex).parse()


class _Builder:
    def __init__(self) -> None:
        self._ids = count()
        self.states: set[int] = set()
        self.alphabet: set[str] = set()
        self.transitions: dict[int, dict[str, set[int]]] = {}

    def new_state(self) -> int:
        q = next(self._ids)
        self.states.add(q)
        return q

    def edge(self, src: int, symbol: str, dst: int) -> None:
        self.transitions.setdefault(src, {}).setdefault(symbol, set()).add(dst)
        if symbol != EPS:
            self.alphabet.add(symbol)

    def build(self, node: _Node) -> tuple[int, int]:
        # Thompson's construction: each node becomes a fragment with one start
        # and one accept state, and fragments are joined by epsilon edges.
        kind = node.kind

        if kind == "literal":
            s, f = self.new_state(), self.new_state()
            self.edge(s, node.value, f)
            return s, f

        if kind == "class":
            s, f = self.new_state(), self.new_state()
            for ch in sorted(CLASSES[node.value]):
                self.edge(s, ch, f)
            return s, f

        if kind == "concat":
            frags = [self.build(child) for child in node.children]
            for (_, prev_accept), (next_start, _) in zip(frags, frags[1:]):
                self.edge(prev_accept, EPS, next_start)
            return frags[0][0], frags[-1][1]

        if kind == "union":
            s, f = self.new_state(), self.new_state()
            for child in node.children:
                cs, cf = self.build(child)
                self.edge(s, EPS, cs)
                self.edge(cf, EPS, f)
            return s, f

        if kind in ("plus", "star"):
            s, f = self.new_state(), self.new_state()
            rs, rf = self.build(node.children[0])
            self.edge(s, EPS, rs)
            self.edge(rf, EPS, rs)
            self.edge(rf, EPS, f)
            # Only star may skip the body and match the empty string.
            if kind == "star":
                self.edge(s, EPS, f)
            return s, f

        raise AssertionError(f"unknown AST node kind {kind!r}")


def compile_regex(regex: str) -> NFA:
    ast = parse(regex)
    b = _Builder()
    start, accept = b.build(ast)
    nfa = NFA(
        states=b.states,
        alphabet=b.alphabet,
        transitions=b.transitions,
        start=start,
        accepts={accept},
    )
    return _drop_empty_string(nfa, b)


def _drop_empty_string(nfa: NFA, b: _Builder) -> NFA:
    # Tokens must be non-empty. If the start can reach an accept by epsilon edges
    # alone, use a new start state that copies only the symbol edges of the old
    # start's closure: the language loses the empty string and nothing else.
    closure = eps_closure(nfa, {nfa.start})
    if not (closure & nfa.accepts):
        return nfa
    s0 = b.new_state()
    for q in closure:
        for sym, dsts in nfa.transitions.get(q, {}).items():
            if sym != EPS:
                for d in dsts:
                    b.edge(s0, sym, d)
    nfa.states = b.states
    nfa.start = s0
    return nfa
