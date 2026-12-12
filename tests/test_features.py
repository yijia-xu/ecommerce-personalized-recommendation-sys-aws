import pandas as pd

from recsys.encoder import FeatureEncoder
from recsys.features import split_by_time, build_examples
from recsys.metadata import load_products


def reviews():
    return pd.DataFrame({
        "user_id": ["U1", "U1", "U1", "U2"],
        "parent_asin": ["P1", "P2", "P3", "P1"],
        "rating": [5., 5., 4., 2.],
        "timestamp": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"], utc=True),
    })


def test_split_boundaries():
    train, val, test = split_by_time(reviews(), "2020-01-02", "2020-01-03")
    assert list(train.parent_asin) == ["P1"]
    assert list(val.parent_asin) == ["P2"]
    assert list(test.parent_asin) == ["P3", "P1"]


def test_history_only_contains_past_positives():
    examples = build_examples(reviews(), max_history=2)
    assert examples.iloc[0].history == []
    assert examples.iloc[1].history == ["P1"]
    assert examples.iloc[2].history == ["P1", "P2"]
    assert len(examples) == 3


def test_encoder_unknown_and_padding():
    products = load_products("tests/fixtures/products.jsonl")
    encoder = FeatureEncoder.fit(reviews(), products, max_history=3)
    uid, ids, categories, mask = encoder.encode_user("NEW", ["P1", "UNKNOWN"])
    assert uid == 1
    assert ids[0] == 0 and ids[-1] == 1
    assert mask == [False, True, True]
    assert categories[0] == 0
