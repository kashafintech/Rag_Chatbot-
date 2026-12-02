# Deploying on Vercel (corrected)

## Honest recommendation

This RAG app is **heavier than ideal** for Vercel serverless (cold starts, 60s max, ~4.5 MB body limit).  
**Railway / Render / Fly.io** are better for production. Use Vercel only for a light public demo.

## Fixes applied in this package

1. **Entrypoint** — `api/index.py` exports FastAPI `app` (ASGI). Mangum removed.
2. **Smaller bundle** — `requirements.txt` has no `fastembed`, `scikit-learn`, or `pytest`.
3. **Embeddings** — default to `EMBEDDING_PROVIDER=openai` with `dimensions=384` (matches `schema.sql`).
4. **Pooler** — document Supabase **pooler** URL (Vercel often cannot reach IPv6-only `db.*.supabase.co`).
5. **Optional `API_KEY`** — protects upload/delete via `X-API-Key` header.
6. **CORS** — credentials disabled when origins is `*`.

## Before first deploy

1. Run `scripts/schema.sql` once in the Supabase SQL Editor (project `lzfuryrhdoxtizqvbyks`).
2. In Supabase → **Settings → Database → Connection string**, copy the **Pooler** URI (port **6543** transaction mode is typical for serverless).
3. URL-encode special characters in the password (`#` → `%23`, etc.).

## Vercel environment variables

| Name | Value |
|------|--------|
| `DATABASE_URL` | Pooler connection string from Supabase dashboard |
| `SUPABASE_URL` | `https://lzfuryrhdoxtizqvbyks.supabase.co` |
| `SUPABASE_KEY` | your publishable key |
| `EMBEDDING_PROVIDER` | `openai` |
| `OPENAI_API_KEY` | `sk-...` (used for embeddings + optional chat) |
| `LLM_PROVIDER` | `openai` or `groq` |
| `GROQ_API_KEY` | if using Groq for generation |
| `API_KEY` | optional shared secret for upload/delete |

## Deploy steps

1. Push this folder to GitHub.
2. Vercel → New Project → import repo → Framework **Other**.
3. Set the env vars above.
4. Deploy.
5. First request may be slow (cold start). Large PDFs may fail the ~4.5 MB body limit — use smaller files on Vercel.

## Local development (full stack)

```bash
pip install -r requirements-local.txt   # includes fastembed
# EMBEDDING_PROVIDER=local in .env is fine locally
uvicorn main:app --reload
```

## Known Vercel limits

- Request body ~4.5 MB → large uploads fail
- Function timeout (Hobby 10s / Pro 60s)
- Cold starts
- No persistent disk (BM25 rebuilt in memory per cold start — OK for small corpora)
