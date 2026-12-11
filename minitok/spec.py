"""Token-spec loader: reads the JSON spec, validates it and raises SpecError.

The order of the "tokens" list is the priority order used by the DFA.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


class SpecError(ValueError):
    pass


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


def load_spec(source: str | Path) -> TokenSpec:
    from .regex_compiler import RegexSyntaxError, compile_regex

    data = _read_json(source)

    if not isinstance(data, dict):
        raise SpecError("spec must be a JSON object with a \"tokens\" list")
    if "tokens" not in data:
        raise SpecError("spec is missing the \"tokens\" list")
    raw_tokens = data["tokens"]
    if not isinstance(raw_tokens, list):
        raise SpecError("\"tokens\" must be a list")
    if not raw_tokens:
        raise SpecError("\"tokens\" list is empty: define at least one token class")

    tokens: list[TokenClass] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw_tokens):
        where = f"tokens[{i}]"
        if not isinstance(entry, dict):
            raise SpecError(f"{where} must be an object with name/regex/skip")

        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise SpecError(f"{where}: \"name\" must be a non-empty string")
        where = f"token {name!r} ({where})"
        if name in seen:
            raise SpecError(f"{where}: duplicate token name {name!r}")
        seen.add(name)

        regex = entry.get("regex")
        if not isinstance(regex, str):
            raise SpecError(f"{where}: \"regex\" must be a string")
        if regex == "":
            raise SpecError(f"{where}: regex is empty (tokens must be non-empty)")

        skip = entry.get("skip", False)
        if not isinstance(skip, bool):
            raise SpecError(f"{where}: \"skip\" must be true or false")

        try:
            nfa = compile_regex(regex)
        except RegexSyntaxError as exc:
            raise SpecError(f"{where}: invalid regex {regex!r}: {exc}") from exc
        if not _has_nonempty_word(nfa):
            raise SpecError(f"{where}: regex {regex!r} matches no non-empty string")

        tokens.append(TokenClass(name=name, regex=regex, skip=skip))

    return TokenSpec(tokens=tokens)


def _read_json(source: str | Path):
    if isinstance(source, Path):
        text = _read_file(source)
    elif isinstance(source, str):
        text = source if source.lstrip()[:1] in ("{", "[") else _read_file(Path(source))
    else:
        raise SpecError(f"spec source must be a path or JSON string, got {type(source).__name__}")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        # Specs may contain regex escapes such as "\+", which strict JSON forbids.
        # Retry with those backslashes doubled so they reach the regex literally.
        if "escape" in exc.msg:
            try:
                return json.loads(_INVALID_JSON_ESCAPE.sub(_keep_backslash, text))
            except json.JSONDecodeError:
                pass
        raise SpecError(f"malformed JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})") from exc


_INVALID_JSON_ESCAPE = re.compile(r"\\(.)", re.DOTALL)


def _keep_backslash(m: "re.Match[str]") -> str:
    return m.group(0) if m.group(1) in '"\\/bfnrtu' else "\\\\" + m.group(1)


def _read_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SpecError(f"cannot read spec file {str(path)!r}: {exc.strerror or exc}") from exc


def _has_nonempty_word(nfa) -> bool:
    # compile_regex already removed the empty string, so any reachable accept state
    # means that some non-empty string matches.
    seen = {nfa.start}
    stack = [nfa.start]
    while stack:
        q = stack.pop()
        if q in nfa.accepts:
            return True
        for dsts in nfa.transitions.get(q, {}).values():
            for r in dsts:
                if r not in seen:
                    seen.add(r)
                    stack.append(r)
    return False
