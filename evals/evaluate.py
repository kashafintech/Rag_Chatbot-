"""
Retrieval evaluation script.

Measures:
- Hit Rate @k (any relevant chunk in top-k)
- Mean Reciprocal Rank (MRR)
- Refusal correctness on unanswerable questions

Compares two configurations (e.g. dense-only vs hybrid).

Usage:
  python -m evals.evaluate
  (requires a running stack with sample corpus already ingested)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_settings
from ingestion.embedder import Embedder
from retrieval.hybrid import HybridRetriever
from retrieval.vector_store import VectorStore


def load_golden(path: Path) -> List[Dict[str, Any]]:
    return json.loads(path.read_text())


def reciprocal_rank(ranked_ids: List[str], relevant_ids: set) -> float:
    for i, cid in enumerate(ranked_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / i
    return 0.0


def evaluate_config(
    retriever: HybridRetriever,
    questions: List[Dict],
    top_k: int = 5,
    alpha: float = 0.6,
    label: str = "config",
) -> Dict[str, Any]:
    hits = 0
    mrr_sum = 0.0
    refusal_correct = 0
    refusal_total = 0
    answerable = 0

    details = []

    for q in questions:
        results = retriever.retrieve(q["question"], top_k=top_k, alpha=alpha, threshold=0.0)
        ranked_ids = [str(r["id"]) for r in results]
        scores = [float(r.get("score", 0)) for r in results]

        if not q.get("relevant", True):
            refusal_total += 1
            # Heuristic: if best score is very low, we treat as correct "would refuse"
            best = scores[0] if scores else 0.0
            if best < 0.35 or not results:
                refusal_correct += 1
            details.append({"id": q["id"], "type": "unanswerable", "best_score": best})
            continue

        answerable += 1
        # For this portfolio golden set we do not have explicit chunk IDs,
        # so we use a proxy: non-empty retrieval with score above threshold counts as hit.
        # In a real eval you would label relevant chunk IDs.
        hit = len(results) > 0 and scores[0] >= 0.25
        if hit:
            hits += 1
        # Proxy RR: 1 if hit else 0 (or 1/rank of first above threshold)
        rr = 0.0
        for i, s in enumerate(scores, 1):
            if s >= 0.25:
                rr = 1.0 / i
                break
        mrr_sum += rr
        details.append({"id": q["id"], "hit": hit, "rr": rr, "top_score": scores[0] if scores else 0})

    n = max(answerable, 1)
    report = {
        "label": label,
        "answerable": answerable,
        "hit_rate": hits / n,
        "mrr": mrr_sum / n,
        "refusal_accuracy": (refusal_correct / refusal_total) if refusal_total else None,
        "refusal_correct": refusal_correct,
        "refusal_total": refusal_total,
        "top_k": top_k,
        "alpha": alpha,
        "details": details,
    }
    return report


def main():
    settings = get_settings()
    golden_path = Path(__file__).parent / "golden_set.json"
    questions = load_golden(golden_path)

    store = VectorStore()
    embedder = Embedder()
    retriever = HybridRetriever(store, embedder)
    retriever.rebuild_bm25()

    # Config A: dense-heavy
    report_a = evaluate_config(retriever, questions, top_k=5, alpha=0.9, label="dense-heavy (α=0.9)")
    # Config B: balanced hybrid
    report_b = evaluate_config(retriever, questions, top_k=5, alpha=0.5, label="hybrid (α=0.5)")

    print("=" * 60)
    print("RETRIEVAL EVALUATION REPORT")
    print("=" * 60)
    for r in (report_a, report_b):
        print(f"\n[{r['label']}]")
        print(f"  Hit Rate @{r['top_k']}: {r['hit_rate']:.3f}")
        print(f"  MRR:              {r['mrr']:.3f}")
        if r["refusal_accuracy"] is not None:
            print(f"  Refusal accuracy: {r['refusal_accuracy']:.3f} ({r['refusal_correct']}/{r['refusal_total']})")

    out = Path(__file__).parent / "eval_results.json"
    out.write_text(json.dumps({"configs": [report_a, report_b]}, indent=2))
    print(f"\nSaved detailed results to {out}")

    # Simple winner
    if report_a["mrr"] >= report_b["mrr"]:
        print(f"\nWinner by MRR: {report_a['label']}")
    else:
        print(f"\nWinner by MRR: {report_b['label']}")


if __name__ == "__main__":
    main()
