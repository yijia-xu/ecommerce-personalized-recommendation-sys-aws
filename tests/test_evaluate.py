import pandas as pd
import pytest

from recsys.popularity import fit_popularity, rank_popularity
from recsys.evaluate import ranking_metrics


def test_popularity_filters_seen_and_breaks_ties():
    train = pd.DataFrame({"parent_asin": ["B", "A", "C"], "rating": [5., 5., 1.]})
    ranking = fit_popularity(train, min_count=1, smoothing=2)
    assert ranking == ["A", "B", "C"]
    assert rank_popularity(ranking, {"A"}, 2) == ["B", "C"]


def test_metrics_match_hand_calculation():
    result = ranking_metrics(["A", "B", "C"], {"A", "C"}, 2)
    assert result["recall"] == pytest.approx(0.5)
    assert result["ndcg"] == pytest.approx(1 / (1 + 1 / __import__("math").log2(3)))
    assert ranking_metrics(["A"], set(), 2) is None
