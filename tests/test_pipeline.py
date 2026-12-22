import json

from recsys.demo import make_demo
from recsys.pipeline import positive_targets, run_pipeline
from recsys.train import TrainConfig


def test_local_pipeline(tmp_path):
    source = tmp_path / "source"
    make_demo(source)
    output = tmp_path / "output"
    report = run_pipeline(source / "reviews.jsonl", source / "products.jsonl", "ms",
                          "2020-02-01", "2020-03-01", output,
                          TrainConfig(dimension=8, epochs=1, batch_size=8, max_history=4))
    assert (output / "clean.parquet").exists()
    assert (output / "bundle.pt").exists()
    assert report["test"]["two_tower"]["eligible_users"] > 0
    assert json.loads((output / "evaluation.json").read_text())["model_version"] == "local-v1"


def test_positive_targets_are_sets():
    import pandas as pd

    frame = pd.DataFrame({"user_id": ["U", "U", "U", "V"],
                          "parent_asin": ["P", "P", "Q", "R"],
                          "rating": [5, 4, 5, 2]}).astype(
                              {"user_id": "string", "parent_asin": "string"})
    assert positive_targets(frame) == {"U": {"P", "Q"}}
