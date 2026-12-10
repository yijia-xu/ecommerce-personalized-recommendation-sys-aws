import json
from dataclasses import asdict

from recsys.dynamodb_store import DynamoStateStore
from recsys.state_store import UserState


class FakeDynamo:
    def __init__(self):
        self.items = {}

    def get_item(self, TableName, Key, ConsistentRead):
        assert ConsistentRead
        return {"Item": self.items.get(Key["pk"]["S"])}

    def transact_write_items(self, TransactItems):
        for entry in TransactItems:
            put = entry["Put"]
            self.items[put["Item"]["pk"]["S"]] = put["Item"]


def test_store_encodes_state_and_markers():
    client = FakeDynamo()
    store = DynamoStateStore(client, "demo")
    state = UserState(1, [{"item_id": "P1"}], ["P2"], "v1", "now")
    assert store.get("U") is None
    assert store.commit("U", "e1", 0, state)
    assert store.get("U") == state
    assert store.processed("U", "e1")
    assert not store.processed("U", "e2")
    assert json.loads(client.items["USER#U"]["data"]["S"]) == asdict(state)
