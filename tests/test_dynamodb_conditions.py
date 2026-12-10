import json

from recsys.dynamodb_store import DynamoStateStore
from recsys.state_store import UserState


class ConditionalFailure(Exception):
    response = {"Error": {"Code": "TransactionCanceledException"},
                "CancellationReasons": [{"Code": "ConditionalCheckFailed"}]}


class ConditionalDynamo:
    def __init__(self):
        self.items = {}

    def get_item(self, TableName, Key, ConsistentRead):
        return {"Item": self.items.get(Key["pk"]["S"])}

    def transact_write_items(self, TransactItems):
        state, marker = [entry["Put"] for entry in TransactItems]
        key = state["Item"]["pk"]["S"]
        event_key = marker["Item"]["pk"]["S"]
        existing = self.items.get(key)
        expected = state.get("ExpressionAttributeValues", {}).get(":revision", {}).get("N")
        if (existing and (expected is None or existing["revision"]["N"] != expected)) or event_key in self.items:
            raise ConditionalFailure()
        self.items[key] = state["Item"]
        self.items[event_key] = marker["Item"]


def test_transaction_rejects_duplicate_and_stale_revision():
    store = DynamoStateStore(ConditionalDynamo(), "demo")
    first = UserState(1, [{"item_id": "P1"}], ["P2"], "v1", "now")
    second = UserState(2, [{"item_id": "P2"}], ["P3"], "v1", "later")
    assert store.commit("U", "e1", 0, first)
    assert not store.commit("U", "e1", 1, second)
    assert not store.commit("U", "e2", 0, second)
    assert store.get("U") == first
    assert store.commit("U", "e2", 1, second)
    assert store.get("U") == second
