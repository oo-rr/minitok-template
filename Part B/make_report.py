from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

AUTHORS = [
    "Omar Ali (202303807)",
    "Abdulaziz Janahi (202300157)",
]
OUTPUT = ROOT / "report.pdf"

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)
except ImportError:
    sys.exit("reportlab is not installed: run  pip install reportlab")

import compare

DISPLAY = {"🤖": "robot emoji", "🎉👍": "two emoji", "مرحبا": "Arabic word 'marhaba'",
           " the": "·the", "    total": "····total"}


_HEX_PIECE = re.compile(r"<[0-9a-f]{2}(?: [0-9a-f]{2})*>")


def safe(s: str, dot_spaces: bool = True) -> str:
    # "<f0 9f>" is compare.py's notation for raw bytes: its spaces are not text.
    if _HEX_PIECE.fullmatch(s):
        dot_spaces = False
    out = []
    for ch in s:
        if ch == " " and dot_spaces:
            out.append("·")
        elif ord(ch) > 255:
            out.append("<" + " ".join(f"{b:02x}" for b in ch.encode()) + ">")
        else:
            out.append(ch)
    s = "".join(out)
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def show_pieces(pieces: list[str], limit: int = 7) -> str:
    shown = " | ".join(safe(p) for p in pieces[:limit])
    if len(pieces) > limit:
        shown += f" | … (+{len(pieces) - limit})"
    return shown


def show_minitok(v) -> str:
    if isinstance(v, str):
        m = re.search(r"position (\d+)", v)
        return f"ScanError at {m.group(1)}" if m else "ScanError"
    return " | ".join(safe(p) for p in v)


def pct_more(a: int, b: int) -> str:
    if a == b:
        return "the same number of"
    d = round(abs(a - b) / b * 100)
    return f"{d}% {'more' if a > b else 'fewer'}"


def probe(results, group, text):
    return next(r for r in results["probes"][group] if r["text"] == text)


def build_story(R: dict) -> list:
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica",
                          fontSize=10.5, leading=13.6, alignment=TA_JUSTIFY, spaceAfter=5)
    h = ParagraphStyle("h", parent=body, fontName="Helvetica-Bold", fontSize=11.5,
                       leading=14, spaceBefore=7, spaceAfter=3, alignment=0)
    title = ParagraphStyle("t", parent=body, fontName="Helvetica-Bold", fontSize=15,
                           leading=18, alignment=0, spaceAfter=2)
    sub = ParagraphStyle("s", parent=body, fontSize=9.5, leading=12, alignment=0,
                         textColor=colors.HexColor("#444444"), spaceAfter=8)
    cell = ParagraphStyle("c", parent=body, fontSize=8.8, leading=10.8, alignment=0, spaceAfter=0)
    cellb = ParagraphStyle("cb", parent=cell, fontName="Helvetica-Bold")
    cap = ParagraphStyle("cap", parent=body, fontSize=8.8, leading=11, alignment=0,
                         textColor=colors.HexColor("#444444"), spaceBefore=2)

    c, m, t, sp = R["corpus"], R["minitok"], R["tiktoken"], R["split"]
    code_lines = len(compare.CORPUS.read_text(encoding="utf-8").partition("\n\n")[0].splitlines())
    S = []
    S.append(Paragraph("minitok vs. tiktoken: regular-expression tokens and learned subwords", title))
    S.append(Paragraph(f"ITCS317 Formal Languages and Automata — minitok project, Part B<br/>"
                       f"{' · '.join(safe(a, dot_spaces=False) for a in AUTHORS)}<br/>"
                       f"{date.today():%d %B %Y}", sub))

    S.append(Paragraph("1. Setup", h))
    S.append(Paragraph(
        f"The corpus (partb/corpus.txt, {c['bytes']:,} bytes) holds {code_lines} lines of mini-language code "
        f"and two paragraphs of English prose. <b>minitok</b>, our Part A tokenizer, uses "
        f"partb/tokens.json: {m['token_classes']} classes (WS, FLOAT, INT, STRING, IDENT, OP, PUNCT; "
        f"WS is skipped) compiled into one {m['dfa_states']}-state DFA. <b>tiktoken</b> uses the "
        f"cl100k_base encoding. All figures come from partb/compare.py.", body))

    S.append(Paragraph("2. Vocabulary size and tokens per corpus", h))
    rows = [["", "minitok", "tiktoken (cl100k_base)"],
            ["Vocabulary size", f"{m['token_classes']} token classes", f"{t['vocab_size']:,} token ids"],
            ["Tokens, whole corpus", f"{m['tokens']}", f"{t['tokens']}"],
            ["   code part", f"{sp['code']['minitok']}", f"{sp['code']['tiktoken']}"],
            ["   prose part", f"{sp['prose']['minitok']}", f"{sp['prose']['tiktoken']}"],
            ["Distinct lexemes / token ids", f"{m['distinct_lexemes']}", f"{t['distinct_ids']}"],
            ["Characters per token", f"{m['chars_per_token']}", f"{t['chars_per_token']}"]]
    tbl = Table([[Paragraph(x, cellb if i == 0 or j == 0 else cell) for j, x in enumerate(r)]
                 for i, r in enumerate(rows)], colWidths=[5.6 * cm, 4.6 * cm, 5.4 * cm])
    tbl.setStyle(_table_style())
    S.append(KeepTogether([tbl, Paragraph("Table 1. Corpus-level comparison.", cap)]))

    the, sthe, ind = (probe(R, "whitespace", x) for x in ("the", " the", "    total"))
    S.append(Paragraph(
        f"The two vocabularies are different objects. minitok has {m['token_classes']} classes, but "
        f"a class such as IDENT is a regular language with infinitely many members, so its lexicon "
        f"is open ({m['distinct_lexemes']} distinct lexemes in this corpus alone). cl100k_base is a "
        f"closed table of {t['vocab_size']:,} ids from which every input is assembled. tiktoken "
        f"produced {pct_more(t['tokens'], m['tokens'])} tokens than minitok overall "
        f"({pct_more(sp['code']['tiktoken'], sp['code']['minitok'])} on code, "
        f"{pct_more(sp['prose']['tiktoken'], sp['prose']['minitok'])} on prose). Whitespace explains "
        f"part of the gap: minitok discards it, while tiktoken keeps it inside tokens. 'the' is "
        f"{_n(the['tiktoken'])} and ' the' is {_n(sthe['tiktoken'])} ({show_pieces(sthe['tiktoken'])}), "
        f"and a four-space indent before 'total' gives {show_pieces(ind['tiktoken'])}.", body))

    S.append(Paragraph("3. Rare words, long identifiers, numbers and emoji", h))
    prow = [["Input", "minitok", "tiktoken pieces (count)"]]
    for group in ("rare words", "long identifiers", "numbers", "emoji / non-ASCII"):
        for r in R["probes"][group]:
            prow.append([safe(DISPLAY.get(r["text"], r["text"]), dot_spaces=False), show_minitok(r["minitok"]),
                         f"{show_pieces(r['tiktoken'])} ({len(r['tiktoken'])})"])
    ptbl = Table([[Paragraph(x, cellb if i == 0 else cell) for x in r] for i, r in enumerate(prow)],
                 colWidths=[4.9 * cm, 5.0 * cm, 6.7 * cm], repeatRows=1)
    ptbl.setStyle(_table_style())
    S.append(ptbl)
    S.append(Paragraph(
        "Table 2. Token splits of probe inputs. '|' separates tokens; '·' marks a space; "
        "&lt;hex&gt; is a token that holds raw UTF-8 bytes.", cap))

    S += [Paragraph(x, body) for x in _probe_paragraphs(R)]

    S.append(Paragraph("4. From theory to practice", h))
    S.append(Paragraph(
        "minitok is the Chapter 1 pipeline. Each token class is a regular expression. Thompson's "
        "construction turns it into an NFA, the subset construction turns the union of all classes "
        "into one DFA, and maximal munch walks that DFA. Its tokens are exactly the strings a finite "
        "automaton accepts, so every decision can be traced to a state and a transition, and nothing "
        "is learned. BPE comes from the "
        "other direction. Its subword units are learned from frequency counts by repeatedly merging "
        "the most frequent adjacent pair until a vocabulary budget is reached, so common words become "
        "single tokens and rare ones fall apart into reusable pieces. Both are finite-state-flavoured: "
        "tiktoken first splits text with a regular expression, and its vocabulary and merge table "
        "are finite. Only minitok is a finite automaton, though. BPE encoding is defined as a rewriting "
        "algorithm that, inside each chunk, keeps applying the highest-ranked merge anywhere in the "
        "sequence; tiktoken builds no states or transitions. Regular expressions buy transparency "
        "and guarantees; learned subwords buy coverage of any byte string at the cost of "
        "explainability.", body))

    S.append(Paragraph("5. Bonus: BPE from scratch", h))
    b = R["scratch_bpe"]
    picks = [("rare words", "antidisestablishmentarianism"),
             ("long identifiers", "compute_maximal_munch_longest_match"),
             ("numbers", "9876543210"), ("emoji / non-ASCII", "🤖")]
    brows = [["", "our BPE", "tiktoken (cl100k_base)"],
             ["Vocabulary size", f"{b['vocab_size']} ({b['base_symbols']} chars + {b['merges']} merges)",
              f"{t['vocab_size']:,}"],
             ["Tokens: corpus / code / prose", f"{b['tokens']} / {b['code']} / {b['prose']}",
              f"{t['tokens']} / {sp['code']['tiktoken']} / {sp['prose']['tiktoken']}"]]
    for g, w in picks:
        r = probe(R, g, w)
        brows.append([safe(DISPLAY.get(w, w), dot_spaces=False),
                      f"{show_pieces(r['bpe'], 5)} ({len(r['bpe'])})",
                      f"{show_pieces(r['tiktoken'], 5)} ({len(r['tiktoken'])})"])
    btbl = Table([[Paragraph(x, cellb if i == 0 or j == 0 else cell) for j, x in enumerate(r)]
                  for i, r in enumerate(brows)], colWidths=[4.9 * cm, 5.6 * cm, 6.1 * cm])
    btbl.setStyle(_table_style())
    S.append(KeepTogether([btbl, Paragraph("Table 3. Our BPE (trained on the corpus) vs. tiktoken.", cap)]))
    S.append(Paragraph(_bpe_paragraph(R), body))
    return S


def _bpe_paragraph(R) -> str:
    b, t = R["scratch_bpe"], R["tiktoken"]
    first = ", ".join(f"'{safe(x)}'" for x in b["first_merges"][:5])
    rare = probe(R, "rare words", "antidisestablishmentarianism")
    robot = probe(R, "emoji / non-ASCII", "🤖")
    if b["tokens"] < t["tokens"]:
        size = (f"It encodes the corpus in {b['tokens']} tokens ({pct_more(b['tokens'], t['tokens'])} "
                f"than tiktoken) only because it was trained on that same text.")
    else:
        size = (f"It encodes the corpus in {b['tokens']} tokens ({pct_more(b['tokens'], t['tokens'])} "
                f"than tiktoken): {b['merges']} merges learned from 2 KB cannot match a vocabulary "
                f"learned from far more text.")
    return (
        f"Our standard-library BPE cuts text into space-prefixed chunks like tiktoken, starts from "
        f"characters and repeatedly merges the most frequent adjacent pair (ties: smallest pair). "
        f"Trained with {b['merges']} merges on our corpus, its first merges were {first} "
        f"('·' is a space), the same kind of fragments that fill cl100k_base, and "
        f"{b['also_single_tiktoken_token']} of the {b['distinct_used']} distinct tokens it used are "
        f"single cl100k_base tokens too. {size} "
        + ("It generalises worse: " if len(rare["bpe"]) > len(rare["tiktoken"]) else "On unseen words it holds up: ")
        + f"antidisestablishmentarianism costs {_n(rare['bpe'])} against {_n(rare['tiktoken'])}. It works on characters rather than "
        f"bytes, so the robot emoji is {_n(robot['bpe'])} for us and {_n(robot['tiktoken'])} for "
        f"tiktoken; like tiktoken and unlike minitok, it never fails on unseen input.")


def _n(pieces) -> str:
    return f"{len(pieces)} token" + ("" if len(pieces) == 1 else "s")


def _probe_paragraphs(R) -> list[str]:
    out = []
    rare = R["probes"]["rare words"]
    lens = [len(r["tiktoken"]) for r in rare]
    worst = max(rare, key=lambda r: len(r["tiktoken"]))
    out.append(
        f"<b>Rare words.</b> minitok returns every rare word as one IDENT. tiktoken needs "
        f"{min(lens)} to {max(lens)} tokens ('{safe(worst['text'])}' is the most fragmented): BPE "
        f"stores frequent fragments, not rare whole words.")

    ids = R["probes"]["long identifiers"]
    out.append(
        "<b>Long identifiers.</b> One IDENT each for minitok; tiktoken needs "
        + " and ".join(f"{len(r['tiktoken'])} pieces for the {len(r['text'])}-character name" for r in ids)
        + ". The cost depends on which fragments are in the vocabulary, not on length alone.")

    nums = R["probes"]["numbers"]
    digit_runs = [len(p) for r in nums for p in r["tiktoken"] if p.isdigit()]
    longest = max(digit_runs) if digit_runs else 0
    big = next(r for r in nums if r["text"] == "9876543210")
    pi = next(r for r in nums if r["text"] == "3.14159")
    mil = next(r for r in nums if r["text"] == "1,000,000")
    mil_mt = len(mil["minitok"]) if isinstance(mil["minitok"], list) else 0
    out.append(
        f"<b>Numbers.</b> minitok reads 9876543210 as one INT and 3.14159 as one FLOAT. It splits "
        f"1,000,000 into {mil_mt} tokens because our spec treats the comma as PUNCT. "
        f"tiktoken never kept more than {longest} digits together in our probes, so 9876543210 "
        f"costs {_n(big['tiktoken'])} and 3.14159 costs {_n(pi['tiktoken'])}: to BPE, a number "
        f"is a string of digit chunks, not a value.")

    emo = R["probes"]["emoji / non-ASCII"]
    failed = [DISPLAY.get(r["text"], r["text"]) for r in emo if isinstance(r["minitok"], str)]
    robot = next(r for r in emo if r["text"] == "🤖")
    partial = any(p.startswith("<") and p.endswith(">") for r in emo for p in r["tiktoken"])
    out.append(
        f"<b>Emoji and non-ASCII.</b> minitok raised ScanError on {len(failed)} of {len(emo)} "
        f"inputs ({', '.join(safe(f, dot_spaces=False) for f in failed)}). A regular-expression spec knows only the "
        f"symbols written in it, and ours lists none of these. tiktoken never fails because it "
        f"works on bytes: the robot emoji becomes {_n(robot['tiktoken'])}"
        + (", and some tokens hold incomplete UTF-8 byte sequences that are only meaningful together."
           if partial else "."))
    return out


def _table_style() -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8ECF2")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#8A94A6")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#8A94A6")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F8FA")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ])


def main() -> int:
    R = compare.collect()
    if any("PARTNER" in a for a in AUTHORS):
        print("warning: AUTHORS still contains the partner placeholder (edit make_report.py)")
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=1.9 * cm, bottomMargin=1.9 * cm,
                            title="minitok vs. tiktoken — ITCS317 Part B", author=", ".join(AUTHORS))
    doc.build(build_story(R))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
