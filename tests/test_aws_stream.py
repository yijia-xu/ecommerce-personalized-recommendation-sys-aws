import base64
import json

from recsys import aws_stream
from recsys.state_store import LocalStateStore
from test_consumer import bundle


def test_kinesis_handler_processes_record(bundle, monkeypatch):
    store = LocalStateStore()
    monkeypatch.setattr(aws_stream, "runtime", lambda: (bundle, store))
    event = {"event_id": "e1", "user_id": "NEW", "item_id": bundle.catalog[0],
             "event_type": "view", "event_time": "2020-04-01T00:00:00Z"}
    data = base64.b64encode(json.dumps(event).encode()).decode()
    result = aws_stream.handler({"Records": [{"kinesis": {"sequenceNumber": "1", "data": data}}]}, None)
    assert result == {"batchItemFailures": []}
    assert store.get("NEW").model_version == bundle.version


def test_handler_reports_processing_failure(monkeypatch):
    monkeypatch.setattr(aws_stream, "runtime", lambda: (None, None))
    def fail(*args):
        raise RuntimeError("temporary failure")
    monkeypatch.setattr(aws_stream, "process_event", fail)
    data = base64.b64encode(b"{}").decode()
    assert aws_stream.handler({"Records": [{"kinesis": {"sequenceNumber": "12", "data": data}}]}, None) == {
        "batchItemFailures": [{"itemIdentifier": "12"}]
    }
