"""CLI: python -m minitok tokenize SPEC INPUT

Exit codes: 0 success, 1 scan error, 2 usage, spec or file error.
"""

from __future__ import annotations

import sys

from .automata import ScanError, build_token_dfa, scan
from .spec import SpecError, load_spec


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3 or argv[0] != "tokenize":
        print("usage: python -m minitok tokenize SPEC INPUT", file=sys.stderr)
        return 2

    spec_path, input_path = argv[1], argv[2]
    try:
        spec = load_spec(spec_path)
        dfa = build_token_dfa(spec)
        with open(input_path, encoding="utf-8") as fh:
            text = fh.read()
        tokens = scan(dfa, spec, text)
    except (SpecError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ScanError as exc:
        print(f"error: no token at position {exc.position}", file=sys.stderr)
        return 1

    for tok in tokens:
        print(f"{tok.type}\t{tok.lexeme}\t{tok.position}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
