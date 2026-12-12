"""Smoothed popularity baseline."""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def fit_popularity(train: pd.DataFrame, min_count: int = 2, smoothing: float = 10.0) -> list[str]:
    if min_count < 1 or smoothing <= 0:
        raise ValueError("Invalid popularity parameters")
    if train.empty:
        return []
    mean = float(train.rating.mean())
    stats = train.groupby("parent_asin").rating.agg(["count", "sum"])
    stats = stats[stats["count"] >= min_count].copy()
    stats["score"] = (stats["sum"] + smoothing * mean) / (stats["count"] + smoothing)
    return list(stats.reset_index().sort_values(["score", "parent_asin"], ascending=[False, True]).parent_asin)


def rank_popularity(ranking: list[str], seen: set[str], k: int = 10) -> list[str]:
    if k < 1:
        raise ValueError("k must be positive")
    return [item for item in dict.fromkeys(ranking) if item not in seen][:k]
