# FundGPT — RAG Q&A over Mutual Fund Factsheets

Ask natural-language questions about 40 Indian mutual funds — *"Compare the expense ratios of Axis Bluechip Regular and Direct"*, *"What are Nippon India Small Cap's top holdings?"* — and get answers **cited to the exact factsheet** they came from.

**Stack:** Python · scikit-learn (TF-IDF retrieval) · Claude API (`claude-opus-4-8`) · Streamlit

The factsheets themselves are **generated from my [mutual fund analytics warehouse](../mutual_fund_analytics)** (MySQL star schema) — fund master, latest NAV and 52-week range, trailing returns and risk stats, top-10 holdings. One data platform, two interfaces: dashboards for analysts, chat for everyone else.

## How it works

```
mf_analytics (MySQL) ──▶ generate_factsheets.py ──▶ 40 markdown factsheets
                                                        │
                              ┌─────────────────────────▼──────────────────┐
User question ──▶ TF-IDF retriever (194 section chunks) ──▶ top-k passages │
                              └─────────────────────────┬──────────────────┘
                                                        ▼
                                    Claude (claude-opus-4-8), answers ONLY from
                                    passages, cites [AMFI code] per claim
```

- **Chunking:** one chunk per factsheet section (`## Key facts`, `## NAV`, `## Performance & risk`, `## Top holdings`), each prefixed with the fund name so chunks stay self-describing after retrieval.
- **Retrieval:** TF-IDF cosine similarity with 1–2-grams. For a 40-document corpus, lexical retrieval is accurate, free, offline, and auditable; the `TfidfRetriever` class isolates it behind a two-method interface so an embedding backend (e.g. Voyage + pgvector) can be swapped in without touching the app.
- **Generation:** Claude answers from the retrieved passages only, with per-claim `[AMFI code]` citations, exact number quoting, and an explicit "not investment advice" boundary.
- **No API key? Still a real answer, not a passage dump.** Every factsheet field (expense ratio, NAV, returns, AUM, Sharpe, ...) is parsed once via regex into a structured per-fund dict. The no-LLM path uses that to compute an actual answer: a single-fund fact ("The expense ratio of X is 0.75%"), a fund-vs-fund comparison table with a computed takeaway, or a corpus-wide ranking ("lowest TER across all 40 funds is..."). Falls back to the best-matching factsheet section only when the question maps to nothing structured (e.g. holdings, benchmark).

## Evaluation (measured, not vibes)

Retrieval quality on a 20-question test set spanning every AMC and every factsheet section ([eval/questions.py](eval/questions.py) → [eval/results.md](eval/results.md)):

![Retrieval hit-rate@k: 100% at k=1, k=3, and k=6 on the 20-question eval set](eval/hit_rate_chart.png)

Hit-rate@k = the factsheet containing the answer appears in the top-k retrieved chunks. This evaluates the retriever in isolation — if retrieval misses, no generator can recover the answer. Caveat honestly stated: these are single-hop lookups; multi-hop questions ("which fund has the lowest TER?") require the generator to compare across retrieved chunks and are exercised in the app, not this metric.

## Sample output

Real CLI output, zero API key/cost, three question types the structured answer engine handles differently:

**Comparison** — `python src/rag.py "Compare the expense ratios of Axis Bluechip Regular and Direct plans"`
```
| Fund | Expense Ratio | Exit Load | Latest Nav | 1-Year Return |
|---|---|---|---|---|
| Axis Bluechip Fund - Regular - Growth [119092] | 1.64% | 1.00% | Rs. 50.84 | 11.82% |
| Axis Bluechip Fund - Direct - Growth [119093] | 0.75% | 1.00% | Rs. 58.42 | 13.95% |

Axis Bluechip Fund - Direct - Growth [119093] is better on expense ratio (0.75%).
```

**Corpus-wide superlative** — `python src/rag.py "Which fund has the lowest expense ratio?"`
```
Nippon India Gilt Securities Fund - Regular - Growth [118636] has the lowest expense
ratio across all 40 funds with this data: 0.55%.

Top 5 by expense ratio:
| Fund | AMFI code | Expense Ratio |
|---|---|---|
| Nippon India Gilt Securities Fund - Regular - Growth | 118636 | 0.55% |
| HDFC Short Term Debt Fund - Regular - Growth | 100025 | 0.56% |
| Kotak Liquid Fund - Regular - Growth | 120844 | 0.60% |
| SBI Bluechip Fund - Direct Plan - Growth | 119552 | 0.66% |
| Nippon India Large Cap Fund - Direct - Growth | 118633 | 0.72% |
```

**Section lookup (not a tracked scalar field)** — `python src/rag.py "What are the top holdings of Nippon India Small Cap Fund?"`
```
Nippon India Small Cap Fund - Regular - Growth [118634] — Top holdings

- Nestle India Ltd (FMCG): 13.59%
- Wipro Ltd (IT): 12.32%
- Titan Company Ltd (Consumer Goods): 12.26%
...
```

With `ANTHROPIC_API_KEY` set, all three instead go through Claude for a natural-language answer over the same retrieved passages, with the same `[AMFI code]` citations.

## Run it

Works out of the box with **no API key and no cost** — the structured answer engine handles lookups, comparisons, and rankings on its own.

```bash
pip install -r requirements.txt

# optional — regenerate factsheets from the warehouse (needs mf_analytics MySQL):
python src/generate_factsheets.py

# CLI:
python src/rag.py "Which fund has the lowest expense ratio?"

# Chat UI:
streamlit run app.py

# Retrieval eval:
python src/evaluate.py
```

## Optional: enable Claude-synthesized answers

The engine auto-detects an `ANTHROPIC_API_KEY` environment variable. When present, answers are written by Claude (`claude-opus-4-8`) in natural language over the same retrieved passages, with the same per-claim `[AMFI code]` citations — useful for open-ended or multi-part questions the structured engine doesn't template. When absent, nothing breaks; the structured engine answers instead.

To enable it:

1. Create an account at [platform.claude.com](https://platform.claude.com), add billing credit, and generate an API key (`sk-ant-...`).
2. Set it as an environment variable — never hardcode it or commit it (this repo's `.gitignore` already excludes `.env`):

```bash
# Windows (persists across sessions)
setx ANTHROPIC_API_KEY "sk-ant-..."

# macOS / Linux
export ANTHROPIC_API_KEY="sk-ant-..."
```

3. Restart the app. The header caption switches to "answers: Claude with citations" so you can confirm which mode is live.

**Cost:** each question sends ~2k input tokens (6 short factsheet chunks) and receives a short answer — roughly $0.01–0.02 per question at Opus pricing, so minimum billing credit covers hundreds of queries. To cut cost ~5x, swap the model string in [src/rag.py](src/rag.py) to `claude-haiku-4-5`.

## Design Q&A (the questions interviewers ask)

- **Why TF-IDF and not embeddings?** At 40 documents / 194 chunks, lexical overlap between fund-name-bearing questions and factsheets is high — measured hit-rate@1 is 100%, so an embedding model adds cost and a dependency for zero measurable gain *at this scale*. The retriever is an interface; at 10,000 documents with paraphrased queries, swap in embeddings and re-run the same eval.
- **Why RAG and not fine-tuning?** The data changes daily (NAVs); RAG re-indexes in milliseconds, fine-tuning would re-train. RAG also gives citations — non-negotiable for financial data.
- **How do you evaluate answer quality?** Retrieval hit-rate first (this repo), because it upper-bounds everything downstream. Generation quality would be next: an LLM-judged faithfulness check that every cited number appears verbatim in a retrieved chunk.
- **Cost/latency:** the retriever is free and sub-millisecond; each answered question is one Claude call over ~6 short chunks (~2k input tokens).
- **Why not just dump the top passages when there's no API key?** A raw passage dump is unreadable and doesn't actually answer comparison ("which is cheaper?") or superlative ("which is cheapest overall?") questions — those need to combine numbers across chunks, which a keyword search can't do. Parsing the deterministic factsheet fields once into a per-fund dict turns the no-LLM path into real computation (sort, min/max, side-by-side table) instead of string search, at zero marginal cost.
