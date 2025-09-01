# Budgeted RAG Pipeline — Step‑by‑Step Explanation

This document explains, step‑by‑step, how we solved your 3‑facet (Essence / Systems / Application) context overload problem and why this approach is the best fit for accuracy, token efficiency, and robustness.

---

## Problem recap

- You generate **three facet queries** from the user query: *Essence*, *Systems*, *Application*.  
- For each facet you retrieve the **top‑5 chunks** from the KB → **15 chunks total** plus the original user query.  
- Feeding all 15 raw chunks to an LLM frequently **exceeds the context window** or wastes token budget by including low‑value text.

**Goal:** Produce the most accurate, evidence‑backed answer while minimizing tokens, latency, and hallucination risk.

---

## Core idea (one sentence)

Maximize **information utility per token** by pooling candidates, reranking globally, selecting a *budgeted, diverse* set of evidence, compressing it (extractive + LLM), and synthesizing using FiD‑style micro‑batches with a one‑hop self‑verification fallback.

---

## High‑level pipeline (overview)

1. **Facet Router (heuristic/learned)** — decide how much token budget each facet should receive (optional, improves efficiency).  
2. **Pooling** — treat all retrieved chunks as a single candidate pool (no rigid 5‑per‑facet rule).  
3. **Multi‑signal scoring** — dense embeddings + BM25 lexical scores → fuse via RRF to keep high recall.  
4. **Cross‑encoder rerank** — high‑precision ordering of the pooled candidates.  
5. **Budgeted selection** — greedy knapsack + MMR diversity to choose the best set under token budget.  
6. **Compression (2‑stage)** — extractive sentence scoring → LLM compression preserving entities/citations.  
7. **Pack & Order** — instructions + user query → evidence digest (bullets with citations) → compressed evidence → bookend snippet.  
8. **FiD micro‑batches** — synthesize per‑batch notes, then fuse notes into final answer.  
9. **Self‑verification** — model lists claims vs citations; if unsupported claims exist, perform one targeted retrieval hop and re‑fuse.  

---

## Step‑by‑step: how we resolved it (mapping to code)

1. **Pool input** → `pool_chunks(essence, systems, app)` : normalize and tag each chunk with `facet` + `id`.

2. **Quick signals** → embedding similarity (SentenceTransformers) + BM25 lexical (rank_bm25) to ensure we don't lose recall when a facet uses exact tokens.

3. **RRF fusion** → combine embedding rank + BM25 rank into a single signal to prevent over‑reliance on one retriever.

4. **Cross‑encoder rerank** → `CrossEncoder` produces final precise scores: `Scorer.score(query, chunks)`.

5. **Budgeted selection** → `greedy_budgeted_selection(scored, token_budget)` computes `value = w1*relevance + w2*novelty + w3*authority` and picks items maximizing `value/cost` while enforcing MMR diversity.

6. **Extractive compression** → `extractive_compress(text, query, num_sentences)` keeps the highest relevance sentences to reduce tokens 3–6×.

7. **LLM compression** → `llm_compress(compressed_text, max_tokens)` produces a short summary preserving citations/entities (final compressed evidence).

8. **FiD micro‑batches** → `batchify(selected, BATCH_SIZE)` then `batch_summarize_evidence(batches, user_query)` to get concise batch notes.

9. **Final synthesis** → `synthesize_final_answer(notes, user_query)` uses the notes (not raw evidence) to create an answer with inline citations.

10. **Self‑verify** → `self_verify_and_maybe_hop(...)` asks the model to list claims and the supporting chunk ids; if unsupported claims are found, run a single targeted retrieval and re‑fuse.

---

## Why this approach is better (short bullets)

- **Avoids facet silos:** global rerank chooses the most useful items regardless of which facet they came from.  
- **Maximizes recall without waste:** RRF (dense + sparse) improves recall; cross‑encoder raises precision.  
- **Information per token:** extractive + LLM compression gives far more signal for the same tokens.  
- **Diversity & coverage:** knapsack + MMR avoids redundant evidence and increases coverage of distinct facts.  
- **Position‑bias mitigation:** digest + bookend ordering leverages beginning/end attention.  
- **Bounded hallucination:** self‑verification + targeted single hop reduces unsupported claims while keeping latency bounded.  
- **Cost predictable:** usually 1 LLM call per query (FiD step); at most 2 if fallback triggers.

---

## Libraries & install

```bash
pip install sentence-transformers scikit-learn numpy openai rank_bm25 tiktoken
```

- `sentence-transformers`: dense embedding + cross‑encoder reranker.  
- `rank_bm25`: lightweight BM25 for lexical matching.  
- `openai` (optional): LLM compression & synthesis.  
- `tiktoken` (optional): accurate token estimation.

---

## Key configuration knobs (recommended defaults)

- `CONTEXT_TOKENS`: your model context (e.g., 8192 or 32768).  
- `EVIDENCE_TARGET_RATIO`: portion reserved for evidence (0.35–0.6). Default: `0.45`.  
- `RERANK_TOPN`: number of candidates to rerank (12–30). Default: `20`.  
- `MAX_COMPRESSED_PER_ITEM`: compressed tokens per item (40–120).  
- `BATCH_SIZE`: FiD micro‑batch size (3–6).  
- `MMR_LAMBDA`: tradeoff novelty vs relevance (0.4–0.8).  

Tune these based on latency and accuracy.

---

## Token & cost estimation (practical example)

1. Let `C = 8192` tokens, `E_ratio = 0.45` → `E_budget = 0.45 * 8192 ≈ 3686 tokens` for evidence.  
2. If `MAX_COMPRESSED_PER_ITEM = 120`, you can pack up to `~30` compressed items (3686/120 ≈ 30) — in practice compression is aggressive, so expect 8–15.  
3. **OpenAI calls**: FiD micro‑batching + synthesis is normally **1 call**. Self‑verify fallback = **+1 call** if triggered.  

---

## Engineering integration notes (practical)

- **Vector DB hookup:** use your existing vector DB for dense retrieval; still run BM25 on the same chunk texts for lexical signals.  
- **Microservices:** run the cross‑encoder reranker and scorer as a small service (GPU optional) for low latency.  
- **FastAPI endpoint:** expose a single `/answer` endpoint that orchestrates pooling → scoring → selection → compression → synthesis. Use a background worker for heavy reranking if you need lower API latency.  
- **Monitoring:** track `retrieval_recall`, `fidelity` (%claims with citations), `tokens_used`, `latency`, `fallback_rate`.  
- **Storage:** keep selected chunk ids and final notes in your logs for traceability and auditing.

---

## Tuning & QA checklist

- ✅ Replace dummy chunk content with real chunk texts.  
- ✅ Verify `scorer.score` returns expected high scores for clearly relevant chunks.  
- ✅ Run unit tests for `extractive_compress` (sanity: retains the main fact).  
- ✅ Run A/B test: full 15 raw chunks vs compressed + knapsack pipeline; measure accuracy and token usage.  
- ✅ Verify `self_verify_and_maybe_hop` triggers when model produces unsupported claims.  

---

## Next steps I can do for you (pick one)

1. Wire this into a FastAPI endpoint + background worker integrated with your vector DB.  
2. Convert the LLM pieces to an on‑prem/local model stack (Ollama/llama.cpp) to remove OpenAI dependency.  
3. Produce a test harness + dataset to measure `recall` / `fidelity` / `tokens_per_answer` and automatically tune `EVIDENCE_TARGET_RATIO` and `RERANK_TOPN`.

---

If you want, I’ve created a single runnable module (`budgeted_rag_pipeline.py`) earlier; use it as the implementation skeleton and replace the dummy chunks with your real data. Pick which next step you want and I’ll implement it end‑to‑end (FastAPI, local LLM swap, or tests & tuning harness).

