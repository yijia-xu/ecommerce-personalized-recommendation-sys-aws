import pandas as pd
import torch

from recsys.artifacts import save_bundle, load_bundle
from recsys.retrieval import retrieve
from recsys.train import train_model, TrainConfig


def training_data():
    return pd.DataFrame({
        "user_id": ["U1", "U1", "U1", "U2", "U2", "U2", "U3", "U3"],
        "parent_asin": ["P1", "P2", "P3", "P2", "P3", "P4", "P1", "P4"],
        "rating": [5., 5., 2., 5., 4., 5., 4., 5.],
        "timestamp": pd.to_datetime(list(range(8)), unit="s", utc=True),
    })


def test_training_and_bundle_round_trip(tmp_path):
    config = TrainConfig(dimension=8, epochs=2, batch_size=4, max_history=3, seed=7)
    bundle = train_model(training_data(), {"P1": "audio", "P2": "input"}, config, "v1", "2021-01-01")
    assert bundle.item_vectors.shape == (4, 8)
    assert torch.isfinite(bundle.item_vectors).all()
    before = retrieve(bundle, "U1", ["P1", "P2"], {"P1", "P2", "P3"}, 2)
    assert before == ["P4"]
    path = tmp_path / "bundle.pt"
    save_bundle(bundle, path)
    loaded = load_bundle(path)
    assert loaded.version == "v1"
    assert retrieve(loaded, "U1", ["P1", "P2"], {"P1", "P2", "P3"}, 2) == before


def test_unknown_user_fallback_and_history():
    bundle = train_model(training_data(), {}, TrainConfig(dimension=8, epochs=1, batch_size=4), "v1", "cutoff")
    assert retrieve(bundle, "NEW", [], set(), 2) == bundle.popularity[:2]
    result = retrieve(bundle, "NEW", ["P1"], {"P1"}, 10)
    assert "P1" not in result
    assert len(result) == 3
