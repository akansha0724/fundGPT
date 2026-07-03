"""
rag.py — Retrieval-augmented Q&A over mutual fund factsheets.

Architecture
────────────
1. Ingest: each factsheet is split into sections (## headings); each section
   is a retrieval chunk carrying its fund name + section title as context.
2. Retrieve: TF-IDF cosine similarity (scikit-learn). For a 40-document
   corpus, lexical retrieval is accurate, dependency-free, and auditable;
   the Retriever interface isolates it so an embedding backend can be
   swapped in without touching the rest of the app.
3. Answer: Claude (claude-opus-4-8) answers from the retrieved chunks only,
   citing sources as [fund_id]. Without an ANTHROPIC_API_KEY the engine falls
   back to a structured, LLM-free answerer: it parses factsheet fields via
   regex and directly computes single-fund facts, fund-vs-fund comparison
   tables, and corpus-wide superlative rankings (lowest TER, highest AUM,
   etc.) — never a raw passage dump.

CLI:
    python src/rag.py "Which fund has the lowest expense ratio?"
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).parent.parent
FACTSHEETS = ROOT / "data" / "factsheets"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ══════════════════════════════════════════════════════════════════════════════
# Chunking
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Chunk:
    fund_id: str
    fund_name: str
    section: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.fund_name} [{self.fund_id}] — {self.section}"


def load_chunks(directory: Path = FACTSHEETS) -> list[Chunk]:
    """One chunk per markdown section, prefixed with fund context so
    section-level chunks stay self-describing after retrieval."""
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        fund_name = raw.splitlines()[0].lstrip("# ").strip()
        # split on ## headings, keep the header line with its body
        parts = re.split(r"\n(?=## )", raw)
        for part in parts:
            m = re.match(r"## (.+)", part)
            section = m.group(1).strip() if m else "Overview"
            # the first chunk carries the raw "# Fund Name" H1 line — strip it
            # so it doesn't render as an oversized heading wherever chunk.text
            # is displayed verbatim (extractive mode, source previews)
            body = re.sub(r"^# .+\n+", "", part.strip())
            chunks.append(Chunk(
                fund_id=path.stem,
                fund_name=fund_name,
                section=section,
                text=f"{fund_name}\n{body}",
            ))
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# Retrieval
# ══════════════════════════════════════════════════════════════════════════════

class TfidfRetriever:
    """Lexical retriever. fit() once over the corpus, then top_k() per query."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english",
            ngram_range=(1, 2), sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(c.text for c in chunks)

    def top_k(self, query: str, k: int = 6) -> list[tuple[Chunk, float]]:
        qv = self.vectorizer.transform([query])
        scores = cosine_similarity(qv, self.matrix)[0]
        order = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


# ══════════════════════════════════════════════════════════════════════════════
# Answering
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are FundGPT, an analyst assistant answering questions about \
Indian mutual funds using ONLY the factsheet excerpts provided in the user message.

Rules:
- Answer from the excerpts alone. If they don't contain the answer, say so \
plainly and suggest what information would be needed.
- Cite every factual claim with the AMFI code in square brackets, e.g. [119551].
- When comparing funds, present a compact markdown table.
- Numbers must be quoted exactly as they appear in the excerpts.
- This is factual lookup, not investment advice; do not recommend buying or selling."""


# ══════════════════════════════════════════════════════════════════════════════
# Structured facts (LLM-free answer path)
# ══════════════════════════════════════════════════════════════════════════════
# generate_factsheets.py writes each numeric field in a fixed textual shape
# ("- Expense ratio (TER): 1.54%"). Parsing that once per fund lets the no-API
# -key path answer with an actual computed fact/comparison/ranking instead of
# dumping raw retrieved passages.

METRICS = {
    "expense_ratio": {"keys": ("expense ratio", "ter", "expense", "cost", "cheap"),
                       "label": "expense ratio", "fmt": lambda v: f"{v:.2f}%", "better": "low"},
    "exit_load": {"keys": ("exit load",), "label": "exit load",
                  "fmt": lambda v: f"{v:.2f}%", "better": "low"},
    "min_sip": {"keys": ("minimum sip", "min sip", "sip amount"), "label": "minimum SIP",
                "fmt": lambda v: f"Rs. {v:,.0f}", "better": "low"},
    "min_lumpsum": {"keys": ("minimum lumpsum", "min lumpsum", "lumpsum"), "label": "minimum lumpsum",
                    "fmt": lambda v: f"Rs. {v:,.0f}", "better": "low"},
    "latest_nav": {"keys": ("nav",), "label": "latest NAV",
                   "fmt": lambda v: f"Rs. {v:.2f}", "better": None},
    "return_1y": {"keys": ("1 year", "1-year", "one year", "1yr", "1y "), "label": "1-year return",
                  "fmt": lambda v: f"{v:.2f}%", "better": "high"},
    "return_3y": {"keys": ("3 year", "3-year", "three year", "3yr", "3y "), "label": "3-year return",
                  "fmt": lambda v: f"{v:.2f}%", "better": "high"},
    "return_5y": {"keys": ("5 year", "5-year", "five year", "5yr", "5y "), "label": "5-year return",
                  "fmt": lambda v: f"{v:.2f}%", "better": "high"},
    "sharpe": {"keys": ("sharpe",), "label": "Sharpe ratio",
               "fmt": lambda v: f"{v:.2f}", "better": "high"},
    "aum": {"keys": ("aum", "assets under management", "fund size"), "label": "AUM",
            "fmt": lambda v: f"Rs. {v:,.0f} crore", "better": None},
    "volatility": {"keys": ("volatility", "std dev", "standard deviation"),
                   "label": "annualised volatility", "fmt": lambda v: f"{v:.2f}%", "better": "low"},
    "morningstar": {"keys": ("morningstar", "star rating"), "label": "Morningstar rating",
                    "fmt": lambda v: f"{v:.0f}/5", "better": "high"},
}
DIRECTION_LOW = ("lowest", "cheapest", "least", "smallest", "minimum")
DIRECTION_HIGH = ("highest", "largest", "biggest", "most expensive", "maximum", "top", "best")

# Section keyword hints for questions that don't map to a tracked METRICS
# field (holdings, benchmark, manager name...). A fund-scoped TF-IDF re-rank
# alone favours short, keyword-dense sections like "Overview" over longer
# content sections even when the question names that content directly (e.g.
# "top holdings" loses to "Overview" because a 10-line stock list dilutes the
# match) — so route on an explicit keyword first, TF-IDF only as fallback.
SECTION_HINTS = {
    "Top holdings": ("holding", "portfolio", "stocks", "securities", "invested in"),
    "Key facts": ("benchmark", "fund manager", "who manages", "riskometer",
                  "risk grade", "inception", "launch"),
}


def detect_metric(ql: str) -> str | None:
    return next((key for key, meta in METRICS.items() if any(kw in ql for kw in meta["keys"])), None)


def detect_direction(ql: str) -> str | None:
    if any(w in ql for w in DIRECTION_LOW):
        return "low"
    if any(w in ql for w in DIRECTION_HIGH):
        return "high"
    return None


def _scheme_root(fund_name: str) -> str:
    """Fund name minus the plan/option suffix, e.g. 'HDFC Top 100 Fund - Direct
    Plan - Growth' -> 'HDFC Top 100 Fund'. Splits only on ' - ' (spaced hyphen,
    the segment separator used throughout) so internal hyphens like 'Mid-Cap'
    survive intact."""
    return re.split(r"\s+-\s+", fund_name)[0].strip()


def _grab_num(raw: str, pattern: str) -> float | None:
    m = re.search(pattern, raw)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def load_fund_facts(directory: Path = FACTSHEETS) -> dict:
    """One flat dict of parsed numeric fields per fund_id."""
    facts = {}
    for path in sorted(directory.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        facts[path.stem] = {
            "fund_name": raw.splitlines()[0].lstrip("# ").strip(),
            "expense_ratio": _grab_num(raw, r"Expense ratio \(TER\): ([\d.]+)%"),
            "exit_load": _grab_num(raw, r"Exit load: ([\d.]+)%"),
            "min_sip": _grab_num(raw, r"Minimum SIP: Rs\. ([\d,]+)"),
            "min_lumpsum": _grab_num(raw, r"Minimum lumpsum: Rs\. ([\d,]+)"),
            "latest_nav": _grab_num(raw, r"Latest NAV: Rs\. ([\d.]+)"),
            "return_1y": _grab_num(raw, r"1Y (-?[\d.]+)%"),
            "return_3y": _grab_num(raw, r"3Y (-?[\d.]+)%"),
            "return_5y": _grab_num(raw, r"5Y (-?[\d.]+)%"),
            "sharpe": _grab_num(raw, r"Sharpe: (-?[\d.]+)"),
            "aum": _grab_num(raw, r"AUM: Rs\. ([\d,]+) crore"),
            "volatility": _grab_num(raw, r"Annualised volatility: ([\d.]+)%"),
            "morningstar": _grab_num(raw, r"Morningstar rating: (\d+)/5"),
        }
    return facts


class RagEngine:
    def __init__(self, chunks: list[Chunk] | None = None, facts: dict | None = None):
        self.chunks = chunks or load_chunks()
        if not self.chunks:
            raise RuntimeError(
                f"No factsheets found in {FACTSHEETS} — run src/generate_factsheets.py first")
        self.retriever = TfidfRetriever(self.chunks)
        self.facts = facts if facts is not None else load_fund_facts()
        self.root_to_ids: dict[str, list[str]] = {}
        self.chunk_indices_by_fund: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            self.chunk_indices_by_fund.setdefault(c.fund_id, []).append(i)
        for fid, f in self.facts.items():
            self.root_to_ids.setdefault(_scheme_root(f["fund_name"]), []).append(fid)
        self._client = None
        if os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            self._client = anthropic.Anthropic()

    @property
    def generative(self) -> bool:
        return self._client is not None

    def _named_fund_ids(self, ql: str) -> list[str]:
        """Which funds (if any) does the question explicitly name — matched by
        requiring every significant word of the fund's scheme name to appear
        in the question, not by retrieval score (TF-IDF alone conflates
        'SBI Bluechip' with 'SBI Small Cap' at comparable relevance)."""
        matched = []
        for root, ids in self.root_to_ids.items():
            tokens = [t for t in re.findall(r"[a-z0-9]+", root.lower()) if t != "fund"]
            if tokens and all(t in ql for t in tokens):
                matched.extend(ids)
        return matched

    def _best_section_for_fund(self, question: str, fund_id: str) -> Chunk:
        """Re-rank only this fund's own section chunks against the question.
        A global top-k over the whole corpus tends to surface the 'Overview'
        section for whichever fund's name matches best lexically — not
        necessarily the section (Top holdings, NAV, ...) this specific
        question is actually about."""
        idxs = self.chunk_indices_by_fund[fund_id]
        qv = self.retriever.vectorizer.transform([question])
        scores = cosine_similarity(qv, self.retriever.matrix[idxs])[0]
        return self.chunks[idxs[int(scores.argmax())]]

    def answer(self, question: str, k: int = 6) -> dict:
        """Returns {answer, sources, mode}."""
        hits = self.retriever.top_k(question, k=k)
        if not hits:
            return {"answer": "No relevant factsheet content found for that question.",
                    "sources": [], "mode": "none"}

        sources = [{"label": c.label, "score": round(s, 3)} for c, s in hits]

        if not self.generative:
            return self._extractive_answer(question, hits, sources)

        context = "\n\n---\n\n".join(
            f"[Factsheet {c.fund_id} — {c.section}]\n{c.text}" for c, s in hits)
        response = self._client.messages.create(
            model="claude-opus-4-8",
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"Factsheet excerpts:\n\n{context}\n\nQuestion: {question}",
            }],
        )
        text = next((b.text for b in response.content if b.type == "text"), "")
        return {"answer": text, "sources": sources, "mode": "generative"}

    # ── LLM-free structured answers ──────────────────────────────────────────

    def _extractive_answer(self, question: str, hits, sources: list[dict]) -> dict:
        ql = question.lower()
        named = self._named_fund_ids(ql)
        metric_key = detect_metric(ql)
        direction = detect_direction(ql)

        # superlative over the whole corpus ("lowest TER") only when no
        # specific fund is named — otherwise it's a lookup/comparison instead
        if metric_key and direction and not named:
            return self._aggregate_answer(metric_key, direction, sources)
        if len(named) >= 2:
            return self._comparison_answer(named[:3], metric_key, sources)

        fund_id = named[0] if named else hits[0][0].fund_id
        if metric_key:
            return self._single_metric_answer(fund_id, metric_key, sources)
        return self._single_section_answer(question, fund_id, sources)

    def _aggregate_answer(self, metric_key: str, direction: str, sources: list[dict]) -> dict:
        meta = METRICS[metric_key]
        rows = sorted(
            ((fid, f["fund_name"], f[metric_key]) for fid, f in self.facts.items()
             if f.get(metric_key) is not None),
            key=lambda r: r[2], reverse=(direction == "high"),
        )
        if not rows:
            return {"answer": f"No fund in the corpus has a recorded {meta['label']}.",
                    "sources": sources, "mode": "extractive"}
        word = "lowest" if direction == "low" else "highest"
        best_fid, best_name, best_val = rows[0]
        lines = [
            f"**{best_name} [{best_fid}]** has the {word} {meta['label']} across all "
            f"{len(rows)} funds with this data: **{meta['fmt'](best_val)}**.",
            "",
            f"Top {min(5, len(rows))} by {meta['label']}:",
            "",
            f"| Fund | AMFI code | {meta['label'].title()} |",
            "|---|---|---|",
        ]
        for fid, name, val in rows[:5]:
            lines.append(f"| {name} | {fid} | {meta['fmt'](val)} |")
        return {"answer": "\n".join(lines), "sources": sources, "mode": "extractive"}

    def _comparison_answer(self, fund_ids: list[str], metric_key: str | None,
                           sources: list[dict]) -> dict:
        default_cols = ["expense_ratio", "exit_load", "latest_nav", "return_1y", "return_3y", "aum"]
        cols = (([metric_key] + [c for c in default_cols if c != metric_key])
                if metric_key else default_cols)[:4]
        header = "| Fund | " + " | ".join(METRICS[c]["label"].title() for c in cols) + " |"
        sep = "|" + "---|" * (len(cols) + 1)
        rows_md = [header, sep]
        for fid in fund_ids:
            f = self.facts.get(fid, {})
            cells = [f"{f.get('fund_name', '?')} [{fid}]"]
            for c in cols:
                v = f.get(c)
                cells.append(METRICS[c]["fmt"](v) if v is not None else "N/A")
            rows_md.append("| " + " | ".join(cells) + " |")

        takeaway = ""
        if metric_key and METRICS[metric_key]["better"] and all(
                self.facts.get(fid, {}).get(metric_key) is not None for fid in fund_ids):
            meta = METRICS[metric_key]
            vals = [(fid, self.facts[fid]["fund_name"], self.facts[fid][metric_key])
                    for fid in fund_ids]
            better = (min if meta["better"] == "low" else max)(vals, key=lambda x: x[2])
            takeaway = (f"\n\n**{better[1]} [{better[0]}]** is better on {meta['label']} "
                       f"({meta['fmt'](better[2])}).")
        return {"answer": "\n".join(rows_md) + takeaway, "sources": sources, "mode": "extractive"}

    def _single_metric_answer(self, fund_id: str, metric_key: str, sources: list[dict]) -> dict:
        f = self.facts.get(fund_id, {})
        meta = METRICS[metric_key]
        name = f.get("fund_name", fund_id)
        v = f.get(metric_key)
        if v is None:
            return {"answer": (f"**{name} [{fund_id}]** does not have a recorded "
                               f"{meta['label']} in this factsheet."),
                    "sources": sources, "mode": "extractive"}
        return {"answer": f"The {meta['label']} of **{name} [{fund_id}]** is **{meta['fmt'](v)}**.",
                "sources": sources, "mode": "extractive"}

    def _single_section_answer(self, question: str, fund_id: str, sources: list[dict]) -> dict:
        ql = question.lower()
        chunk = None
        for section_name, keys in SECTION_HINTS.items():
            if any(k in ql for k in keys):
                chunk = next((self.chunks[i] for i in self.chunk_indices_by_fund[fund_id]
                             if self.chunks[i].section == section_name), None)
                if chunk:
                    break
        if chunk is None:
            chunk = self._best_section_for_fund(question, fund_id)
        # drop the fund-name line (shown in the bold title below) and any
        # "## Section" heading line (also already shown in the title)
        body = chunk.text.split("\n", 1)[1] if "\n" in chunk.text else chunk.text
        body = re.sub(r"^## .+\n+", "", body)
        return {"answer": f"**{chunk.fund_name} [{chunk.fund_id}] — {chunk.section}**\n\n{body}",
                "sources": sources, "mode": "extractive"}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Which fund has the lowest expense ratio?"
    engine = RagEngine()
    result = engine.answer(question)
    print(f"[mode: {result['mode']}]\n")
    print(result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  {s['score']:.3f}  {s['label']}")
