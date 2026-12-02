# Production RAG Service

Portfolio Project 01 – a production-style Retrieval-Augmented Generation API over your own documents.

**Stack:** FastAPI · Postgres + pgvector (Supabase) · fastembed (all-MiniLM-L6-v2) · hybrid BM25 + dense · HTML frontend

---

## Features

- Upload **PDF / DOCX / TXT / MD**
- Content-hash **duplicate detection**
- Chunk → embed → store in **pgvector**
- **Hybrid retrieval** (dense + BM25)
- **Grounded answers** with citations and similarity scores
- **Guardrails** (injection, size, type, secret redaction)
- Proper **HTTP status codes** and OpenAPI docs
- Minimal **HTML/CSS/JS frontend**
- **Evaluation** script + golden set (≥25 questions)
- Clean layered code, type hints, no hardcoded secrets

---

## Quick start

### 1. Clone & install

```bash
git clone <your-repo-url>
cd production-rag
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env:
#   DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@db.aqceoiltpgthefngqhvc.supabase.co:5432/postgres
#   OPENAI_API_KEY=sk-...          # optional but recommended for generation
#   # or GROQ_API_KEY=gsk-... and LLM_PROVIDER=groq
```

### 3. Create database schema

In the **Supabase SQL Editor** paste and run the contents of:

```
scripts/schema.sql
```

(This enables `vector`, creates `documents`, `chunks`, HNSW index, and `match_chunks`.)

### 4. Run the API

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

- API docs: http://127.0.0.1:8000/docs  
- Frontend:  http://127.0.0.1:8000/  
- Health:    http://127.0.0.1:8000/health  

### 5. (Optional) Run tests & evaluation

```bash
pytest tests/ -v
python -m evals.evaluate
```

---

## Project layout

```
production-rag/
├── config.py              # Settings from env
├── schemas.py             # Pydantic models
├── main.py                # FastAPI app
├── ingestion/             # load → chunk → embed
├── retrieval/             # pgvector + hybrid BM25
├── generation/            # grounded LLM answers
├── guardrails/            # input/output checks
├── evals/                 # golden set + evaluate.py
├── tests/
├── frontend/              # HTML/CSS/JS UI
├── scripts/schema.sql
├── DESIGN.md              # Full design justification
├── EVAL.md                # Evaluation report
├── requirements.txt
└── .env.example
```

---

## API summary

| Method | Path | Description |
|--------|------|-------------|
| POST | `/documents/upload` | Upload & ingest file |
| GET | `/documents` | List documents |
| GET | `/documents/{id}` | Get one document |
| DELETE | `/documents/{id}` | Delete document + chunks |
| POST | `/query` | Ask a question |
| GET | `/health` | Health check |
| GET | `/docs` | OpenAPI UI |

---

## Design decisions

See **[DESIGN.md](DESIGN.md)** for justification of:

- Corpus choice  
- Chunking (512 / 64)  
- Embedding model  
- Vector DB  
- Hybrid retrieval  
- Prompt & refusal behaviour  
- Guardrails  

## Evaluation

See **[EVAL.md](EVAL.md)** for metrics, configurations compared, and how to reproduce numbers.

---

## Deployment notes

1. Set all secrets as environment variables (never commit `.env`).
2. Run `scripts/schema.sql` once on the target database.
3. Deploy the FastAPI process (Railway, Render, Fly.io, Cloud Run, etc.).
4. Point the frontend origin or serve it from the same host.
5. Add the public URL to this README.

---

## AI usage transparency

If AI assistants were used during development, list prompts and tools in a separate `AI_USAGE.md` (or section below) as required by the course policy.

---

## License

MIT (or as required by the course).
