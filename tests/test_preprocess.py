import pandas as pd
import pytest

from recsys.preprocess import clean_reviews, write_clean_data


def test_clean_reviews_fixture():
    rows, report = clean_reviews("tests/fixtures/reviews.jsonl", "ms")
    assert list(rows.columns) == ["user_id", "parent_asin", "rating", "timestamp"]
    assert len(rows) == 3
    assert str(rows.timestamp.dtype) == "datetime64[ns, UTC]"
    assert report == {"input_lines": 3, "rejected": 0, "duplicates": 0, "output_rows": 3}


def test_rejects_invalid_and_deduplicates(tmp_path):
    path = tmp_path / "reviews.jsonl"
    path.write_text(
        '{"user_id":"U","parent_asin":"P","rating":5,"timestamp":1690000000000}\n'
        '{"user_id":"U","parent_asin":"P","rating":5,"timestamp":1690000000000}\n'
        '{"user_id":"","parent_asin":"P","rating":5,"timestamp":1690000000000}\n'
        '{"user_id":"U","parent_asin":"P","rating":9,"timestamp":1690000000000}\n'
        '{"user_id":"U","parent_asin":"P","rating":5,"timestamp":"bad"}\n'
        'invalid json\n'
    )
    rows, report = clean_reviews(path, "ms")
    assert len(rows) == 1
    assert report == {"input_lines": 6, "rejected": 4, "duplicates": 1, "output_rows": 1}


def test_parquet_round_trip(tmp_path):
    rows, _ = clean_reviews("tests/fixtures/reviews.jsonl", "ms")
    path = tmp_path / "clean.parquet"
    write_clean_data(rows, path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), rows)


def test_invalid_unit_and_missing_file(tmp_path):
    with pytest.raises(ValueError):
        clean_reviews("tests/fixtures/reviews.jsonl", "guess")
    with pytest.raises(FileNotFoundError):
        clean_reviews(tmp_path / "missing.jsonl", "ms")
