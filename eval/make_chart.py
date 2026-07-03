"""
make_chart.py — Render the hit-rate@k results (from evaluate.py's own
computation) as a bar chart for the README. Writes eval/hit_rate_chart.png.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from questions import QUESTIONS  # noqa: E402
from rag import RagEngine  # noqa: E402

OUT = Path(__file__).parent / "hit_rate_chart.png"


def main():
    engine = RagEngine()
    ks = (1, 3, 6)
    hits = {k: 0 for k in ks}
    n = len(QUESTIONS)

    for question, expected in QUESTIONS:
        ranked = engine.retriever.top_k(question, k=max(ks))
        got_ids = [c.fund_id for c, _ in ranked]
        for k in ks:
            if expected & set(got_ids[:k]):
                hits[k] += 1

    rates = [hits[k] / n * 100 for k in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([f"k={k}" for k in ks], rates, color="#2a9d8f", width=0.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Hit-rate@k (%)")
    ax.set_title(f"Retrieval hit-rate on {n}-question eval set")
    for bar, rate, k in zip(bars, rates, ks):
        ax.annotate(f"{rate:.0f}%  ({hits[k]}/{n})", (bar.get_x() + bar.get_width() / 2, rate),
                    ha="center", va="bottom", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT} | hits={hits}")


if __name__ == "__main__":
    main()
