"""Ranking metrics over a fixed eligible catalog."""
import math
from collections.abc import Callable

from .popularity import rank_popularity


def ranking_metrics(ranking: list[str], relevant: set[str], k: int = 10) -> dict | None:
    if k < 1:
        raise ValueError("k must be positive")
    if not relevant:
        return None
    top = list(dict.fromkeys(ranking))[:k]
    hits = [int(item in relevant) for item in top]
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {"recall": sum(hits) / len(relevant), "ndcg": dcg / ideal}


def evaluate(recommend: Callable, targets: dict[str, set[str]], seen: dict[str, set[str]],
             catalog: set[str], k: int = 10) -> dict:
    """Evaluate a user-to-ranking callable against eligible held-out positives."""
    scores = []
    covered = set()
    excluded = 0
    for user, positives in sorted(targets.items()):
        prior = seen.get(user, set())
        relevant = (positives & catalog) - prior
        if not relevant:
            excluded += 1
            continue
        ranking = [p for p in recommend(user) if p in catalog and p not in prior]
        ranking = list(dict.fromkeys(ranking))[:k]
        scores.append(ranking_metrics(ranking, relevant, k))
        covered.update(ranking)
    n = len(scores)
    return {
        "recall_at_k": sum(s["recall"] for s in scores) / n if n else None,
        "ndcg_at_k": sum(s["ndcg"] for s in scores) / n if n else None,
        "coverage": len(covered) / len(catalog) if catalog else 0.0,
        "eligible_users": n,
        "excluded_users": excluded,
        "k": k,
    }
