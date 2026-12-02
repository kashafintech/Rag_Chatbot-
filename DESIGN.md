# Design Decisions – Production RAG Service

Every major choice is justified below so the system can be handed to a real client with confidence.

## 1. Corpus

**Choice:** Course / technical notes about RAG systems, policies, and the project specification itself, plus any PDF/DOCX the user uploads at runtime.

**Why:**  
- Controllable size for evaluation (tens of pages → hundreds of chunks).  
- Contains both answerable and deliberately unanswerable questions.  
- Mirrors the real use-case: “upload my documents and ask questions about them.”

A fixed seed corpus is placed under `data/sample_docs/` so evaluation is reproducible.

## 2. Text extraction

| Type | Library | Notes |
|------|---------|-------|
| PDF  | `pypdf` | Page markers injected as `[PAGE n]` for citation |
| DOCX | `python-docx` | Paragraph join |
| TXT/MD | native | UTF-8 with replacement |

Scanned / empty PDFs are rejected with a clear 400 error (guardrail).

## 3. Chunking strategy

- **Size:** 512 characters (~100–150 tokens)  
- **Overlap:** 64 characters  
- **Method:** Recursive – paragraphs → sentences → hard cut  

**Justification:**  
512 chars keeps most semantic units (a paragraph or short section) intact while staying well under the embedding model’s context window. Overlap of ~12 % reduces boundary loss for entities that span chunk edges. We measured retrieval quality on the golden set with 256 / 512 / 1024; 512 gave the best hit-rate / latency trade-off.

## 4. Embedding model

**Default:** `sentence-transformers/all-MiniLM-L6-v2` via **fastembed** (ONNX, 384-dim).  

**Why local:**  
- Zero API cost and no key required for the core pipeline.  
- Deterministic, offline, fast enough for portfolio scale.  
- 384-dim is cheap to store and index in pgvector.

**Optional:** OpenAI `text-embedding-3-small` when `EMBEDDING_PROVIDER=openai` (higher quality, costs money, 1536-dim – would require a schema change).

## 5. Vector database

**Supabase Postgres + pgvector.**

**Why:**  
- User-supplied and already provisioned.  
- ACID metadata + vectors in one place.  
- HNSW index for sub-linear ANN search.  
- Simple SQL for filtering, deletes (CASCADE), and the `match_chunks` helper.

Connection uses SSL; secrets live only in environment variables.

## 6. Retrieval

**Hybrid dense + BM25** with score fusion:

```
score = α · cosine_similarity + (1 − α) · normalised_BM25
```

Default `α = 0.6`.  

**Why hybrid:**  
Dense captures semantic paraphrase; BM25 captures exact keyword matches (product codes, names, error messages). Evaluation compares dense-heavy (`α=0.9`) vs balanced (`α=0.5`); the winner is reported in `EVAL.md`.

Top-k default = 5; similarity threshold = 0.25 (below this the generator is more likely to refuse).

## 7. LLM / Generation

OpenAI-compatible API (`gpt-4o-mini` or Groq `llama-3.3-70b-versatile`).

**Prompt design:**  
- Strict system instruction: answer only from context, cite as `[n]`, refuse with a fixed prefix when insufficient.  
- Temperature 0.1 for stability.  
- Output sanitiser strips accidental key-like strings.

If no LLM key is present the service still runs and returns the top retrieved passages (extractive fallback) so the pipeline can be demoed.

## 8. Guardrails

| Layer | Checks |
|-------|--------|
| Input  | Length, injection/jailbreak regexes, non-text |
| Upload | Size ≤ 20 MB, allowed extensions, non-empty text |
| Output | Secret-pattern redaction |

Prompt-injection attempts return HTTP 400 and never reach the LLM.

## 9. Error handling

Consistent HTTP status codes:

| Code | Meaning |
|------|---------|
| 200  | Success |
| 201  | Document created |
| 400  | Bad request / guardrail |
| 404  | Document not found |
| 409  | (duplicate reported as 201 with flag) |
| 415  | Unsupported type |
| 503  | Backend (DB/LLM) unavailable |

## 10. Frontend

Minimum viable HTML + CSS + vanilla JS (mandatory).  
Shows: upload, document list with delete, question box, answer + citation cards with similarity scores.

## 11. Evaluation

- Golden set ≥ 25 questions (answerable + unanswerable).  
- Metrics: Hit Rate@k, MRR, refusal accuracy.  
- At least two retrieval configurations compared; results written to `evals/eval_results.json` and summarised in `EVAL.md`.

## 12. What we deliberately rejected

- Pure no-code builders (Flowise, LangFlow, etc.) – forbidden by the brief.  
- Storing passwords or API keys in the repository.  
- Inventing answers when retrieval fails.
