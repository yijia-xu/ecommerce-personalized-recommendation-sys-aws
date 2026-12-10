from fastapi.testclient import TestClient

from recsys.api import create_app
from recsys.consumer import process_event
from recsys.sqlite_store import SQLiteStateStore
from test_consumer import bundle


def test_api_reflects_persisted_events(bundle, tmp_path):
    path = tmp_path / "state.db"
    writer = SQLiteStateStore(path)
    event = {"event_id": "e1", "user_id": "NEW", "item_id": bundle.catalog[0],
             "event_type": "view", "event_time": "2020-04-01T00:00:00Z"}
    assert process_event(event, writer, bundle) == "updated"
    client = TestClient(create_app(bundle, SQLiteStateStore(path)))
    response = client.get("/recommendations/NEW")
    assert response.status_code == 200
    result = response.json()
    assert result["model_version"] == bundle.version
    assert bundle.catalog[0] not in result["recommendations"]
    assert client.get("/recommendations/UNKNOWN").json()["recommendations"] == bundle.popularity[:10]


def test_sqlite_deduplicates_across_instances(bundle, tmp_path):
    path = tmp_path / "state.db"
    event = {"event_id": "e1", "user_id": "NEW", "item_id": bundle.catalog[0],
             "event_type": "view", "event_time": "2020-04-01T00:00:00Z"}
    assert process_event(event, SQLiteStateStore(path), bundle) == "updated"
    assert process_event(event, SQLiteStateStore(path), bundle) == "duplicate"
