import json

from recsys import sample as sampling


def test_sample_is_reproducible_and_records_selection(tmp_path, monkeypatch):
    reviews = [
        {"user_id": f"U{u}", "parent_asin": f"P{i}", "rating": 5,
         "timestamp": 1600000000000 + (u * 10 + i) * 1000}
        for u in range(5) for i in range(4)
    ]
    products = [{"parent_asin": f"P{i}", "categories": ["Audio"]} for i in range(4)]
    monkeypatch.setattr(sampling, "read_prefix",
                        lambda url, limit: iter(reviews[:limit] if url == sampling.REVIEWS else products[:limit]))
    first = sampling.sample(tmp_path / "a", 100, 100, 3, 42, top_items=4)
    second = sampling.sample(tmp_path / "b", 100, 100, 3, 42, top_items=4)
    assert first == second
    assert first["users"] == 3
    assert first["review_rows"] == 12
    assert first["matched_metadata"] == 4
    assert json.loads((tmp_path / "a" / "sample.json").read_text()) == first
