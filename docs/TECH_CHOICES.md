# Nexus — why each piece is here, and how to defend it

This is written to be read before an interview. For every choice: the reason, the strongest
argument against it, and the answer that holds up when someone pushes. Where the honest answer
is "this is a limitation", it says so.

---

## The shape of the system in one paragraph

A PDF goes in. It is parsed twice (structure, then tables), split into parent and child chunks,
embedded locally, and its numbers are extracted into a table. The same document is written into
a Neo4j graph and a BM25 index. When a question arrives, a classifier decides which retrieval
paths can answer it, those paths run in parallel, and their results are fused. A small ReAct
loop handles the questions that need more than one hop. The answer is generated with inline
citations, then checked: do the citations resolve, do the numbers appear in the cited text, and
does the cited text actually entail the sentences. Three Redis cache levels sit in front of the
whole thing, and an evaluation harness with a faithfulness gate runs in CI.

---

## 1. Postgres + pgvector for the vector store

**Why.** One database holds documents, sections, chunks, embeddings, extracted metrics and
query logs. That means one connection pool, one backup, one transaction boundary: a chunk and
its embedding cannot drift apart, and "delete this filing" is a single cascade instead of two
systems that can disagree. pgvector with an HNSW index is fast enough at the scale this corpus
will ever reach (thousands to low millions of chunks), and it supports filtered search, which
matters more than raw QPS: almost every query here is "within these filings".

**The strongest counter-argument.** A dedicated vector store (Pinecone, Weaviate, Qdrant) has
better recall/latency at scale, supports richer metadata filtering, and lets you scale the
index independently of the transactional database. Postgres couples your vector workload to
your OLTP database: a big ANN query can steal CPU from the app's writes, and index rebuilds are
an operational event.

**How to defend it.** At this scale the coupling costs nothing and the separation costs a lot:
a second datastore means dual writes, a reconciliation job, and a class of bug where a deleted
document still answers questions. pgvector's HNSW gives recall in the high 90s with the same
tuning knobs (m, ef_construction) as the dedicated stores. And the moment you need to move, the
migration is mechanical: embeddings are just a column. I would reach for a dedicated store when
the index no longer fits comfortably beside the OLTP data, or when filtered ANN latency becomes
the bottleneck, not before.

---

## 2. Neo4j for the graph

**Why.** Some questions are not similarity questions: "who competes with JPMorgan", "what did
this company acquire", "which sections mention both X and Y". Vector search answers those badly
because the answer lives in the relationship, not in a passage that resembles the question.
Neo4j gives Cypher, which expresses a 1- to 3-hop traversal in a few lines, and it is the
industry-standard graph store, which matters when the point is to be legible to a hiring panel.

**The strongest counter-argument.** You do not need a graph database for this. The same
relations fit in Postgres as an edge table with two indexes, and you already have Postgres
running. Adding Neo4j adds a second consistency problem, a second backup story, and a JVM-sized
memory footprint on a host that has 512MB.

**How to defend it.** For two-hop queries, recursive CTEs in Postgres are genuinely competitive
and I would not argue the performance case. The case for Neo4j here is expressiveness and
correctness of the model: entity resolution, typed edges, and variable-length paths are first
class rather than string-assembled SQL, and the query is readable by someone who has never seen
the schema. On memory: the graph store is managed (Aura free tier), not in the app process, so
the 512MB constraint does not apply to it. If the deployment had to be a single Postgres, I would
move the graph into an edge table and lose nothing but readability.

**The honest limitation.** The graph here is built by regex entity extraction plus co-mention
counts, not a trained relation extractor. So "competes with" is inferred from co-occurrence and
section context, not asserted by the text. Say that plainly rather than implying a trained
extractor; then say what you would do next (an LLM relation-extraction pass over the risk and
MD&A sections, with a confidence score per edge).

---

## 3. BM25 as a separate path

**Why.** Dense retrieval is bad at exact tokens: tickers, product codes, "Item 1A", quoted
phrases, numbers. BM25 is bad at paraphrase. Keeping both and fusing them is the cheapest
quality win in the whole system, and BM25 over the same Postgres chunks means no extra store.

**The strongest counter-argument.** Postgres full-text search is not really BM25: `ts_rank`
uses a different term-weighting scheme, and the tsvector pipeline throws away term frequency
detail you would want. If you want real BM25, use Elasticsearch or OpenSearch.

**How to defend it.** I compute actual BM25 (k1=1.5, b=0.75) with document frequencies from the
corpus and per-document lengths, and I cache the idf table in Redis keyed on the corpus version
so it is not recomputed per query. Postgres is the store, not the scorer. The tsvector index
narrows the candidate set; the scoring is mine. If the corpus outgrew memory for the idf table,
the same code moves behind Elasticsearch without changing the fusion logic.

---

## 4. A metrics table instead of letting the model read numbers

**Why.** "What was revenue in 2023" is a lookup, not a retrieval problem. Extracting revenue,
net income, EPS, assets and their page references into a table makes the answer exact,
comparable across years, and cheap: no tokens spent, no hallucinated digits. It also makes the
citation check meaningful, because the number and the page come from the same row.

**The strongest counter-argument.** Extraction is lossy and the hard part is exactly what you
skipped: table layouts vary, units change between sections ("in millions" vs "in thousands"),
and a wrong row is worse than a retrieval miss because it looks authoritative.

**How to defend it.** The extractor is deliberately conservative and layered: markdown table
rows first (the parser has already reconstructed cell boundaries), then a prose regex for
"revenue of $1.2 billion", and only then an LLM pass over the most numeric sections, with rules
winning every conflict. Every row keeps the label as printed, the scale multiplier, the page and
a snippet, so a wrong number is traceable to a page rather than invisible. And the SQL path is
templated: the model chooses metric/company/year, never the SQL string, so it cannot invent a
join or a column.

---

## 5. A classifier instead of always running everything

**Why.** Running all four paths on every question costs latency and pollutes the context with
irrelevant evidence. A cheap classification step ("metric question", "relational question",
"narrative question") lets the system spend its budget where the answer lives, and it makes the
routing visible, which is the difference between a demo and a system you can debug.

**The strongest counter-argument.** Classifiers are a failure mode: misroute once and the right
evidence is never fetched. A hybrid retriever that always runs everything is more robust and
simpler to reason about.

**How to defend it.** Three things make it safe. The classifier may return multiple paths, and
the default for anything ambiguous is dense+keyword. A deterministic rule set answers the same
question when the model is unavailable, so routing never fails closed. And the routing decision
is cached (level 3) and shown in the response, so a misroute is visible in one glance rather
than a mystery. The cost of being wrong is bounded: for multi-hop and comparative questions the
ReAct loop can pull additional paths mid-flight.

---

## 6. Reciprocal Rank Fusion instead of learned fusion

**Why.** RRF needs no training data, no labelled relevance set, and no per-corpus tuning: rank
positions are comparable across retrievers even when their score distributions are not. With
weights per path it is enough to say "trust the graph slightly more for relational questions".

**The strongest counter-argument.** RRF throws away score magnitude. A chunk that is a near
exact match in dense search can be outranked by a mediocre keyword hit, and with no labelled
data you cannot prove the weights are right.

**How to defend it.** The alternative (a learned re-ranker) needs relevance labels this project
does not have; inventing them would be the dishonest version. RRF is the standard baseline in
hybrid search for exactly this reason, and the weights are a documented, inspectable knob rather
than a black box. The upgrade path is concrete: log which cited chunks the answers actually use,
treat those as weak labels, and train a cross-encoder re-ranker on the top 20 fused candidates.
That is the next quality step, and it is measurable with the eval harness that already exists.

---

## 7. A hand-written ReAct loop instead of LangGraph

**Why.** The loop is about 150 lines: Thought, Action, Observation, with a tool registry, a
repeated-action guard, a step cap, and a graph-to-vector fallback. Writing it explicitly means
every step is inspectable in the response, which is what you need when someone asks "why did it
answer that".

**The strongest counter-argument.** LangGraph gives you checkpointing, durable state, retries,
human-in-the-loop and a graph you can visualise, for free, and it is what the job description
names. Hand-rolling an agent framework is a classic case of building what you should have
imported.

**How to defend it.** For a single-process, single-turn loop with five tools, LangGraph's state
machine is overhead, and its abstractions hide exactly the trace I want to show. The loop here
is deliberately the minimum that is honest: no hidden retries, no silent tool selection. And the
interface is MCP-shaped, so the tools are portable to any framework, including LangGraph, when
the requirements grow to multi-turn sessions with checkpointing. If the question is "why not
LangGraph", the answer is "because this round needed a trace, not a state machine, and the tools
are already framework-neutral".

---

## 8. all-MiniLM-L6-v2, running locally

**Why.** 384 dimensions, ~90MB of weights, a few milliseconds per chunk on CPU, zero marginal
cost. Embedding every chunk of every filing at ingest is free, and re-embedding a query is free,
which is what makes the semantic cache and HyDE affordable.

**The strongest counter-argument.** MiniLM is a 2021 model. Modern embedding models
(text-embedding-3, Gemini embeddings, E5-large, BGE) are meaningfully better on retrieval
benchmarks, especially for domain text like filings, and 384 dimensions is a real capacity
limit.

**How to defend it.** The dimension and the model are configuration, not architecture: the
column is `vector(384)`, the embedder is behind one interface, and swapping to a 1024-dim API
model is an env change plus a re-index. The reason to start local is that retrieval quality is
not the bottleneck yet: the eval harness shows where the losses are, and if they are in recall,
the next move is a better embedder, not a different pipeline. Also worth saying: a paid embedding
API would put a per-document cost on ingest, and this demo has to run at zero.

---

## 9. HyDE, pre-generated at ingest

**Why.** A user asks "how is the bank positioned for a rate cut"; the filing says "net interest
income sensitivity to a 100 basis point decline". Storing questions the chunk would answer, and
embedding those alongside the chunk, closes that vocabulary gap without an LLM call at query
time.

**The strongest counter-argument.** HyDE adds noise: generated questions can be generic or wrong,
and they double the index size. Doing it at ingest with a small model means you cannot adapt the
hypotheses to the actual query.

**How to defend it.** It is one path among five and it is weighted below dense in fusion, so it
can only help a chunk that dense or keyword already liked. Generating at ingest rather than
query time is the whole point: it costs nothing at query latency. And the honest framing: it
helps on phrasing mismatch, it does not fix a chunk that simply does not contain the answer.

---

## 10. Three levels of Redis caching

**Why.** Three different things are being cached, with different lifetimes and different keys.
Exact match (SHA-256 of the normalised question plus document scope, 1 hour) removes repeated
questions. Semantic match (cosine ≥ 0.92 against recent question embeddings, 6 hours) catches
rephrasings. QueryPlan (30 minutes) removes the classification call, which is the one LLM call
you pay before any retrieval happens. On top of that, embeddings are cached, which is what
actually removes most repeat model work during ingest and retrieval.

**The strongest counter-argument.** Semantic caching is the dangerous one: two questions can be
0.93 similar and need different answers ("revenue in 2022" vs "revenue in 2023"), and a stale
answer served confidently is worse than a slow one. Cache invalidation across documents is also
easy to get wrong: a new filing must not be invisible because a similar question was cached.

**How to defend it.** The semantic cache key includes the document scope, and the threshold is
deliberately high (0.92) rather than permissive. Ingest does not invalidate cached answers
blindly; scope changes produce different keys. Every response reports which cache level served
it, and there is a bypass flag, so a suspicious answer can be re-run cold in one click. The
number to quote: exact and plan caches are free wins, semantic caching is a deliberate trade
whose risk is bounded by scope-keying and visibility.

---

## 11. Presidio for PII, with the spaCy engine optional

**Why.** Presidio is the standard open-source PII toolkit and it comes with well-tested
recognizers for email, phone, card, SSN, IBAN and IP. PII should never reach a query log.

**The strongest counter-argument.** Presidio's real value is its NER engine (people, locations);
running only its pattern recognizers is a regex library with extra dependencies. And regexes
miss things.

**How to defend it.** Be precise about what is running: pattern recognizers in-process, no spaCy
NER on the 512MB host, and the app says so in `/health` rather than implying full NER. The
patterns cover the identifiers that actually matter for a financial Q&A log. If the deployment
grew, enabling the spaCy engine is a config flag and a model download, not a rewrite.

---

## 12. DeBERTa NLI for faithfulness

**Why.** The question "is this answer supported by the retrieved text" is an entailment
question, and a cross-encoder NLI model answers it more consistently than asking a generative
model to grade itself. The score is a number, it is comparable across runs, and it can gate a
deployment.

**The strongest counter-argument.** An NLI model judges sentence-level entailment against a
concatenated context, which is not the same as "the answer is correct". It is easy to score well
by writing vague sentences, and hard to score well when the answer legitimately combines three
excerpts. A threshold like 0.75 is a heuristic, not a guarantee.

**How to defend it.** It is one of three checks, not the only one: citations must resolve, and
every number in the answer must appear in the cited text. That numeric check catches the failure
mode NLI is worst at (a plausible sentence with a wrong figure). The gate is a regression
detector, not a correctness proof, and the eval harness reports the score per case so you can
see what it is doing. When neither NLI nor the judge is reachable, the answer is labelled
"unverified" rather than passing silently.

**What actually runs in the deployed demo.** The DeBERTa cross-encoder is called through the
Hugging Face Inference API, which needs a token and a warm model; on the free Render instance
there is no HF token, so the engine reports `unavailable` and the fallback judge does the work.
The deployed scorer is therefore Gemini grading one verdict per sentence: the answer is split
into sentences (bullets and their short label prefixes are split off, abbreviations like "U.S."
stay inside their sentence, truncated tails are dropped), the judge returns a verdict keyed by
sentence number, and the score is the supported fraction. If the verdict count does not match
the sentence count it retries once, and if it still cannot be trusted the answer is marked
"unverified" instead of being given a number. The response carries the unsupported sentences, so
a low score is inspectable rather than mysterious.

Two consequences worth knowing. A single factual answer scores cleanly (a net-income question
returns 1.0), while a long list of bare names scores low because a list of names is hard to
entail from six excerpts even when every name appears in the filing. That is a property of
sentence-level judging, not a bug, and it is why the gate is a regression signal rather than a
correctness proof. Swapping in the NLI engine is one environment variable (an HF token) and no
code change, which is the point of keeping the scorer behind one interface.

---

## 13. RAGAS metrics, MLflow and Neon branching in CI

**Why.** An eval set that runs on every push turns "it feels better" into a number, and a gate
means a prompt change that hurts faithfulness cannot ship. Neon branching gives the CI job a
throwaway database with the real schema, so evaluation never touches production data.

**The strongest counter-argument.** Twelve cases is not an evaluation set, and LLM-as-judge
metrics have their own biases. A gate on a small set mostly measures noise.

**How to defend it.** Say the number: twelve cases, chosen to cover each route plus two
adversarial ones (prompt injection, out of scope). It is a smoke test for regressions, not a
benchmark, and the honest next step is 50–100 labelled cases with a held-out split. The
machinery is the point: once the harness exists, growing the set is cheap. Also worth saying
that the gate runs on the aggregate, and the per-case rows are uploaded as an artifact so a
failure is diagnosable rather than mysterious.

---

## 14. FastAPI and a no-build frontend

**Why.** FastAPI gives async, typed request models and an OpenAPI schema for free, and it serves
the static frontend from the same process, so there is no CORS puzzle and no second deployment.
The frontend is plain HTML/CSS/JS: no bundler, no build step, nothing to break at 2am.

**The strongest counter-argument.** A real product would use React/Next with a component library;
vanilla JS does not scale past a demo, and hand-rolled DOM updates get ugly fast.

**How to defend it.** The frontend's job here is to make the retrieval visible: route chips,
cache level, latency, faithfulness, sources with page numbers. That is a few hundred lines and
it loads instantly with no toolchain. If this became a product, the API is already the contract
and a React app would sit on the same endpoints.

---

## 15. Free-tier hosting, and what it costs

**Why.** The whole thing runs at zero: Render free web service for the app, Neon free for
Postgres+pgvector, Neo4j Aura free for the graph, Render Key Value free for Redis, Gemini free
tier for generation, local ONNX for embeddings.

**The strongest counter-argument.** Free tiers are not production: the web service sleeps and
cold-starts in about a minute, memory is 512MB, and any of these providers can change terms.

**How to defend it.** It is a demo, and the constraint is stated rather than hidden: open the
URL before showing it, and the first request warms it. The architecture is what transfers: every
store is a URL in an env var, so moving to paid instances is a config change. The 512MB ceiling
is the reason several things are lazy-loaded and why Presidio runs without spaCy, and saying
that out loud is more convincing than pretending the demo is production.

---

## Numbers to have ready

| Claim | What is actually true |
|---|---|
| 4 retrieval paths | dense (pgvector), HyDE (pgvector), keyword (BM25), graph (Neo4j), plus SQL over the metrics table |
| latency | measured per request and exposed as p50/p95 in `/api/system`; cached answers are tens of ms, cold answers are dominated by the LLM call |
| cache | exact (1h), semantic (0.92, 6h), QueryPlan (30m), plus embedding cache; every response reports which level served it |
| guardrails | PII patterns, injection patterns, citation resolution, number-in-source check, NLI faithfulness, confidence band |
| eval | 12 cases, RAGAS-style metrics, MLflow logging, gate at 0.75 faithfulness, Neon branch per CI run |
| graph | Company/Filing/Section/Entity/Metric, 1- and 3-hop reads; edges are co-mention derived, not trained |

## What I would do next, in order

1. Grow the eval set to 50–100 labelled cases with a held-out split, and report per-route scores.
2. Train a cross-encoder re-ranker on the fused top-20 using cited-chunk feedback as weak labels.
3. Replace regex entity extraction with an LLM relation-extraction pass that emits typed edges
   with confidence, so the graph can answer "who supplies whom" rather than "who is mentioned
   together".
4. Add a second, larger embedding model behind the same interface and measure recall@10 on the
   eval set before switching.
