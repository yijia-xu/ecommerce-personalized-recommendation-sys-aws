import pytest

from recsys.demo import make_demo
from recsys.pipeline import run_pipeline
from recsys.artifacts import load_bundle
from recsys.consumer import process_event
from recsys.events import generate_events
from recsys.state_store import LocalStateStore
from recsys.train import TrainConfig


@pytest.fixture
def bundle(tmp_path):
    source = tmp_path / "source"
    make_demo(source)
    output = tmp_path / "out"
    run_pipeline(source / "reviews.jsonl", source / "products.jsonl", "ms",
                 "2020-02-01", "2020-03-01", output,
                 TrainConfig(dimension=8, epochs=1, batch_size=8, max_history=4))
    return load_bundle(output / "bundle.pt")


def test_replay_is_idempotent(bundle):
    store = LocalStateStore()
    event = {"event_id": "e1", "user_id": "NEW", "item_id": bundle.catalog[0],
             "event_type": "view", "event_time": "2020-04-01T00:00:00Z"}
    assert process_event(event, store, bundle) == "updated"
    first = store.get("NEW")
    assert process_event(event, store, bundle) == "duplicate"
    assert store.get("NEW") == first
    assert bundle.catalog[0] not in first.recommendations
    assert first.model_version == bundle.version


def test_invalid_unknown_and_late_events(bundle):
    store = LocalStateStore()
    event = {"event_id": "e1", "user_id": "NEW", "item_id": bundle.catalog[0],
             "event_type": "view", "event_time": "2020-04-01T00:00:00Z"}
    assert process_event({**event, "event_time": "bad"}, store, bundle) == "invalid"
    assert process_event({**event, "item_id": "missing"}, store, bundle) == "unknown_item"
    assert process_event({**event, "event_time": "2019-01-01T00:00:00Z"}, store, bundle) == "before_cutoff"
    assert store.get("NEW") is None


def test_producer_is_reproducible(bundle):
    a = list(generate_events(bundle, seed=7, count=5))
    assert a == list(generate_events(bundle, seed=7, count=5))
    assert len({e["event_id"] for e in a}) == 5
