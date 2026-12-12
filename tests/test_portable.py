import subprocess
import sys
import zipfile

import pandas as pd
import pytest
import torch

from recsys.retrieval import retrieve
from recsys.train import TrainConfig, train_model


@pytest.fixture
def trained():
    reviews = pd.DataFrame({
        "user_id": ["U1", "U1", "U1", "U2", "U2", "U2", "U3", "U3"],
        "parent_asin": ["P1", "P2", "P3", "P2", "P3", "P4", "P1", "P4"],
        "rating": [5., 5., 2., 5., 4., 5., 4., 5.],
        "timestamp": pd.to_datetime(range(8), unit="s", utc=True),
    })
    return train_model(reviews, {"P1": "audio", "P2": "input"},
                       TrainConfig(dimension=8, epochs=2, batch_size=4, max_history=3),
                       "test-v1", "2021-01-01T00:00:00+00:00")


def test_portable_scores_and_recommendations_match_torch(trained, tmp_path):
    from recsys.portable_export import export_portable
    from recsys.portable import load_portable

    path = tmp_path / "bundle.json"
    export_portable(trained, path)
    portable = load_portable(path)
    for user, history in [("U1", []), ("U2", ["P2", "P4"]),
                          ("NEW", ["P1", "missing"]), ("U3", ["P1"] * 5)]:
        uid, ids, cats, mask = trained.encoder.encode_user(user, history)
        with torch.no_grad():
            vector = trained.user_tower(torch.tensor([uid]), torch.tensor([ids]),
                                        torch.tensor([cats]), torch.tensor([mask], dtype=torch.bool))
            expected = (vector @ trained.item_vectors.T).squeeze(0).tolist()
        assert portable.scores(user, history) == pytest.approx(expected, abs=2e-6)
        assert retrieve(portable, user, history, set(history), 3) == retrieve(
            trained, user, history, set(history), 3)
    assert retrieve(portable, "NEW", [], set(), 3) == retrieve(trained, "NEW", [], set(), 3)


def test_portable_stream_updates_state(trained, tmp_path):
    from recsys.portable_export import export_portable
    from recsys.portable import load_portable
    from recsys.consumer import process_event
    from recsys.state_store import LocalStateStore

    path = tmp_path / "bundle.json"
    export_portable(trained, path)
    portable = load_portable(path)
    event = {"event_id": "e1", "user_id": "U1", "item_id": "P4",
             "event_type": "view", "event_time": "2022-01-01T00:00:00Z"}
    a, b = LocalStateStore(), LocalStateStore()
    assert process_event(event, a, portable) == process_event(event, b, trained) == "updated"
    assert a.get("U1").recommendations == b.get("U1").recommendations
    assert process_event(event, a, portable) == "duplicate"


def test_lambda_zip_imports_without_training_dependencies(tmp_path):
    from recsys.package_lambda import package_lambda
    archive = tmp_path / "lambda.zip"
    package_lambda(archive)
    with zipfile.ZipFile(archive) as z:
        assert "recsys/aws_stream.py" in z.namelist()
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import recsys.aws_stream; "
            "assert not any(x in sys.modules for x in ('torch', 'pandas', 'numpy'))")
    subprocess.run([sys.executable, "-I", "-S", "-c", code, str(archive)], check=True)


def test_runtime_loads_portable_bundle_from_local_file(trained, tmp_path, monkeypatch):
    from recsys.portable_export import export_portable
    from recsys.runtime import load_runtime_bundle

    path = tmp_path / "bundle.json"
    export_portable(trained, path)
    monkeypatch.delenv("RECSYS_BUNDLE_S3_URI", raising=False)
    monkeypatch.setenv("RECSYS_BUNDLE", str(path))
    loaded = load_runtime_bundle()
    assert loaded.version == trained.version
    assert retrieve(loaded, "U1", ["P1"], {"P1"}, 3) == retrieve(
        trained, "U1", ["P1"], {"P1"}, 3)


def test_parity_report_counts_users_and_matches(trained, tmp_path):
    from recsys.portable_export import export_portable
    from recsys.portable import load_portable
    from recsys.portable_verify import compare_portable

    path = tmp_path / "bundle.json"
    export_portable(trained, path)
    report = compare_portable(trained, load_portable(path))
    assert report["users_checked"] == 3
    assert report["top10_ordered_matches"] == 3
    assert report["max_absolute_score_error"] < 2e-6
