from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from minitok.automata import ScanError, build_token_dfa, scan
from minitok.bpe_from_scratch import decode, encode, train_bpe
from minitok.spec import load_spec

CORPUS = HERE / "corpus.txt"
SPEC = HERE / "tokens.json"
RESULTS = HERE / "results.json"
BPE_MERGES = 200

PROBES = {
    "rare words": ["antidisestablishmentarianism", "Sipser", "Janahi"],
    "long identifiers": ["compute_maximal_munch_longest_match",
                         "determinize_subset_construction_result"],
    "numbers": ["42", "9876543210", "3.14159", "1,000,000"],
    "emoji / non-ASCII": ["🤖", "مرحبا", "café"],
    "whitespace": ["the", " the", "    total"],
}


def minitok_tokens(dfa, spec, text: str) -> list[str] | str:
    try:
        return [t.lexeme for t in scan(dfa, spec, text)]
    except ScanError as exc:
        return f"ScanError at position {exc.position} ({text[exc.position]!r})"


def minitok_stats(dfa, spec, text: str) -> dict:
    toks = scan(dfa, spec, text)
    lexemes = [t.lexeme for t in toks]
    return {
        "tokens": len(toks),
        "token_classes": len(spec.tokens),
        "distinct_lexemes": len(set(lexemes)),
        "per_class": dict(Counter(t.type for t in toks).most_common()),
        "chars_per_token": round(len(text) / len(toks), 2),
    }


def load_tiktoken():
    try:
        import tiktoken
    except ImportError:
        sys.exit("tiktoken is not installed: run  pip install tiktoken")
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        sys.exit(f"could not load cl100k_base (needs internet on first run): {exc}")


def tik_pieces(enc, text: str) -> list[str]:
    out = []
    for tid in enc.encode(text):
        b = enc.decode_single_token_bytes(tid)
        try:
            out.append(b.decode("utf-8"))
        except UnicodeDecodeError:
            out.append("<" + " ".join(f"{x:02x}" for x in b) + ">")
    return out


def tik_stats(enc, text: str) -> dict:
    ids = enc.encode(text)
    return {
        "tokens": len(ids),
        "vocab_size": enc.n_vocab,
        "distinct_ids": len(set(ids)),
        "chars_per_token": round(len(text) / len(ids), 2),
    }


def collect() -> dict:
    text = CORPUS.read_text(encoding="utf-8")
    code, _, prose = text.partition("\n\n")
    spec = load_spec(SPEC)
    dfa = build_token_dfa(spec)
    enc = load_tiktoken()

    results = {
        "corpus": {"bytes": len(text.encode("utf-8")), "chars": len(text),
                   "code_chars": len(code), "prose_chars": len(prose)},
        "minitok": {"dfa_states": len(dfa.states), **minitok_stats(dfa, spec, text)},
        "tiktoken": tik_stats(enc, text),
        "split": {
            "code": {"minitok": len(scan(dfa, spec, code)), "tiktoken": len(enc.encode(code))},
            "prose": {"minitok": len(scan(dfa, spec, prose)), "tiktoken": len(enc.encode(prose))},
        },
        "probes": {},
    }

    merges = train_bpe(text, BPE_MERGES)
    bpe_tokens = encode(text, merges)
    assert decode(bpe_tokens) == text
    used = sorted(set(bpe_tokens))
    in_tik = [tok for tok in used if len(enc.encode(tok)) == 1]
    results["scratch_bpe"] = {
        "merges": len(merges),
        "base_symbols": len(set(text)),
        "vocab_size": len(set(text)) + len(merges),
        "tokens": len(bpe_tokens),
        "code": len(encode(code, merges)),
        "prose": len(encode(prose, merges)),
        "first_merges": ["".join(m) for m in merges[:10]],
        "longest_tokens": sorted(used, key=lambda x: (-len(x), x))[:6],
        "distinct_used": len(used),
        "also_single_tiktoken_token": len(in_tik),
    }

    for group, words in PROBES.items():
        results["probes"][group] = [
            {"text": w,
             "minitok": minitok_tokens(dfa, spec, w),
             "tiktoken": tik_pieces(enc, w),
             "bpe": encode(w, merges)}
            for w in words
        ]
    RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> int:
    results = collect()

    c, m, t = results["corpus"], results["minitok"], results["tiktoken"]
    print(f"Corpus: {c['bytes']} bytes ({c['code_chars']} chars code, {c['prose_chars']} chars prose)\n")
    print(f"{'':28}{'minitok':>12}{'tiktoken':>12}")
    print(f"{'vocabulary size':28}{m['token_classes']:>12}{t['vocab_size']:>12}")
    print(f"{'tokens (whole corpus)':28}{m['tokens']:>12}{t['tokens']:>12}")
    print(f"{'  code part':28}{results['split']['code']['minitok']:>12}{results['split']['code']['tiktoken']:>12}")
    print(f"{'  prose part':28}{results['split']['prose']['minitok']:>12}{results['split']['prose']['tiktoken']:>12}")
    print(f"{'distinct lexemes / ids':28}{m['distinct_lexemes']:>12}{t['distinct_ids']:>12}")
    print(f"{'chars per token':28}{m['chars_per_token']:>12}{t['chars_per_token']:>12}")
    b = results["scratch_bpe"]
    print(f"\nscratch BPE ({b['merges']} merges, vocab {b['vocab_size']}): {b['tokens']} tokens "
          f"(code {b['code']}, prose {b['prose']}); first merges {b['first_merges']}")
    print(f"  {b['also_single_tiktoken_token']} of its {b['distinct_used']} used tokens are single cl100k tokens too")
    print(f"\nminitok DFA states: {m['dfa_states']}   tokens per class: {m['per_class']}")
    print("(minitok drops whitespace as a skip class; tiktoken keeps it inside tokens.)")
    for group, rows in results["probes"].items():
        print(f"\n== {group}")
        for r in rows:
            mt = r["minitok"] if isinstance(r["minitok"], str) else " | ".join(r["minitok"])
            print(f"  {r['text']!r}")
            print(f"     minitok : {mt}")
            print(f"     tiktoken: {' | '.join(r['tiktoken'])}  ({len(r['tiktoken'])} tokens)")
            print(f"     our BPE : {' | '.join(r['bpe'])}  ({len(r['bpe'])} tokens)")
    print(f"\nFull results written to {RESULTS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
