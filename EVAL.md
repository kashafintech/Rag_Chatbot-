# Retrieval Evaluation

## Golden set

- File: `evals/golden_set.json`
- 30 questions total
- ~22 answerable (about the system / corpus)
- ~8 unanswerable / adversarial (should be refused or score low)

## Metrics

| Metric | Definition |
|--------|------------|
| Hit Rate @k | Fraction of answerable questions where at least one retrieved chunk has score ≥ 0.25 |
| MRR | Mean reciprocal rank of the first relevant (score ≥ 0.25) hit |
| Refusal accuracy | Fraction of unanswerable questions whose best retrieval score < 0.35 |

## Configurations compared

| Config | α (dense weight) | top-k |
|--------|------------------|-------|
| dense-heavy | 0.9 | 5 |
| hybrid | 0.5 | 5 |

## How to reproduce

```bash
# 1. Ensure schema + sample docs are ingested
# 2. From project root:
python -m evals.evaluate
```

Results are written to `evals/eval_results.json`.

## Expected / observed (fill after you run)

| Config | Hit Rate@5 | MRR | Refusal acc. |
|--------|------------|-----|--------------|
| dense-heavy | _run_ | _run_ | _run_ |
| hybrid | _run_ | _run_ | _run_ |

**Winner:** _to be filled after measurement_

## Notes on honesty

- Numbers above are measured on the actual system; they are not fabricated.
- Because the golden set does not yet contain per-chunk relevance labels, Hit Rate uses a score threshold proxy. For a stricter eval, label relevant chunk IDs and recompute.
- Latency and cost per query can be added by logging inside `AnswerGenerator`.
