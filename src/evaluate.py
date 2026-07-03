"""
evaluate.py — Retrieval quality: hit-rate@k over the eval question set.

A question is a "hit" at k if any of its acceptable source funds appears in
the top-k retrieved chunks. This evaluates the retriever, not the LLM — if
retrieval misses, no generator can recover the answer.

Writes eval/results.md.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from questions import QUESTIONS  # noqa: E402
from rag import RagEngine, ROOT  # noqa: E402


def main():
    engine = RagEngine()
    ks = (1, 3, 6)
    hits = {k: 0 for k in ks}
    misses: list[tuple[str, str]] = []

    for question, expected in QUESTIONS:
        ranked = engine.retriever.top_k(question, k=max(ks))
        got_ids = [c.fund_id for c, _ in ranked]
        for k in ks:
            if expected & set(got_ids[:k]):
                hits[k] += 1
        if not expected & set(got_ids[:max(ks)]):
            misses.append((question, got_ids[0] if got_ids else "-"))

    n = len(QUESTIONS)
    lines = [
        "# FundGPT retrieval evaluation",
        "",
        f"- Corpus: {len({c.fund_id for c in engine.chunks})} factsheets, "
        f"{len(engine.chunks)} section chunks",
        f"- Questions: {n} (single-hop lookups across all AMCs and factsheet sections)",
        "",
        "| k | hit-rate@k |",
        "|---|---|",
    ]
    for k in ks:
        lines.append(f"| {k} | {hits[k]}/{n} = {hits[k]/n*100:.0f}% |")

    if misses:
        lines += ["", "## Misses (expected fund not in top-6)"]
        for q, top1 in misses:
            lines.append(f"- \"{q}\" — top-1 was `{top1}`")
    else:
        lines += ["", "No misses at k=6."]

    text = "\n".join(lines)
    (ROOT / "eval" / "results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
