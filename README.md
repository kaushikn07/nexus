# Nexus — agentic RAG over financial filings

Upload a 10-K or annual report and ask questions about it. The system parses the filing,
writes it into three stores (Postgres+pgvector, Neo4j, a BM25 index), routes each question to
the retrieval paths that can answer it, and answers with citations you can check.

Live demo: <!-- filled at deploy time -->
Docs: [`docs/TECH_CHOICES.md`](docs/TECH_CHOICES.md) — why each piece is here, the strongest
argument against it, and how to defend it.

## What happens on ingest

```
PDF ──► parser.py      pymupdf4llm (structure) + pdfplumber (tables), two passes
    ──► chunker.py     level 1 section chunks, level 2 paragraph chunks, parent-child linked
    ──► embedder.py    all-MiniLM-L6-v2 ONNX, 384-dim, local, no API cost
    ──► hyde.py        3-5 hypothetical questions per chunk, embedded alongside it
    ──► metrics.py     financial_metrics rows: revenue, net income, EPS, assets ...
    ──► graph.py       Neo4j: Company/Filing/Section/Entity/Metric + relationships
    ──► pipeline.py    idempotent orchestrator keyed on the file hash
```

Re-running an ingest on the same file resumes from the last completed stage instead of
duplicating rows.

## What happens on a question

```
guard input ──► L1 exact cache ──► classifier (L3 plan cache) ──► paths in parallel
      ──► RRF fusion ──► ReAct loop (multi-hop only) ──► synthesis with [n] citations
      ──► citation check + faithfulness score + confidence band ──► L2 semantic cache
```

| Path | Store | Answers |
|---|---|---|
| dense | pgvector | definitions, narrative, "what does it say about X" |
| HyDE | pgvector | questions phrased like a user, not like a filing |
| keyword | BM25 over Postgres chunks | exact terms, tickers, codes, quoted strings |
| graph | Neo4j | who competes with whom, what was acquired, entity co-mention |
| sql | Postgres `financial_metrics` | revenue, net income, EPS, comparisons by year |

Fusion is Reciprocal Rank Fusion (k=60) with per-path weights, so a chunk found by both the
vector and keyword paths outranks one found by either alone.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness plus which stores are connected |
| `GET /metrics` | Prometheus counters/histograms (queries, latency, faithfulness) |
| `GET /api/system` | store counts, model backends, p50/p95 latency, document list |
| `POST /api/ingest` | multipart PDF upload, returns stage-by-stage progress |
| `POST /api/query` | `{question, doc_ids?, use_agent?, no_cache?}` |
| `GET /api/mcp/tools` | MCP-format tool manifest (same five tools the agent calls) |
| `DELETE /api/documents/{id}` | remove a filing from all stores |

## Run locally

```bash
docker compose up -d                 # Postgres+pgvector, Neo4j, Redis
cp .env.example .env                 # fill GEMINI_API_KEY
pip install -r requirements.txt
uvicorn app.api.main:app --reload
```

First run needs the embedding model:

```bash
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('sentence-transformers/all-MiniLM-L6-v2','onnx/model.onnx'))"
mkdir -p /models/minilm && cp <that file> /models/minilm/model.onnx
```

## Tests and evaluation

```bash
pytest -q tests                      # 12 unit tests, no services needed
python -m app.eval.run_eval --label local   # RAGAS-style metrics + MLflow + gate
```

The eval run exits non-zero when mean faithfulness is below `FAITHFULNESS_GATE` (0.75), which
is what the CI job enforces against a throwaway Neon branch.

## Honest limits

- The graph is built from regex entity extraction plus co-mention counts; it is not a trained
  relation extractor, so `COMPETES_WITH` style edges are inferred from co-mention and section
  context rather than asserted.
- Faithfulness uses a DeBERTa NLI cross-encoder through the Hugging Face Inference API when
  `HF_TOKEN` is set, and a Gemini judge otherwise. With neither, answers are labelled
  "unverified" rather than passing silently.
- Presidio runs its pattern recognizers in-process; the spaCy NER engine is optional and off on
  a 512MB instance.
