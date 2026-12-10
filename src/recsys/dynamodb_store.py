"""DynamoDB implementation of the streaming state store."""
import json
import time
from dataclasses import asdict

from .state_store import UserState


class DynamoStateStore:
    def __init__(self, client, table: str, retention_seconds: int = 86400):
        self.client = client
        self.table = table
        self.retention = retention_seconds

    @staticmethod
    def user_key(user_id):
        return "USER#" + user_id

    @staticmethod
    def event_key(user_id, event_id):
        return "EVENT#" + json.dumps([user_id, event_id], separators=(",", ":"))

    def _get(self, key):
        return self.client.get_item(TableName=self.table, Key={"pk": {"S": key}},
                                    ConsistentRead=True).get("Item")

    def get(self, user_id):
        item = self._get(self.user_key(user_id))
        return UserState(**json.loads(item["data"]["S"])) if item else None

    def processed(self, user_id, event_id):
        item = self._get(self.event_key(user_id, event_id))
        return bool(item and int(item["expires"]["N"]) > time.time())

    def commit(self, user_id, event_id, expected_revision, state):
        now = int(time.time())
        state_item = {"pk": {"S": self.user_key(user_id)}, "revision": {"N": str(state.revision)},
                      "data": {"S": json.dumps(asdict(state))}}
        marker = {"pk": {"S": self.event_key(user_id, event_id)},
                  "expires": {"N": str(now + self.retention)}}
        state_put = {"TableName": self.table, "Item": state_item}
        if expected_revision:
            state_put.update(ConditionExpression="revision = :revision",
                             ExpressionAttributeValues={":revision": {"N": str(expected_revision)}})
        else:
            state_put.update(ConditionExpression="attribute_not_exists(pk)")
        marker_put = {"TableName": self.table, "Item": marker,
                      "ConditionExpression": "attribute_not_exists(pk) OR expires <= :now",
                      "ExpressionAttributeValues": {":now": {"N": str(now)}}}
        try:
            self.client.transact_write_items(TransactItems=[{"Put": state_put}, {"Put": marker_put}])
        except Exception as exc:
            response = getattr(exc, "response", {})
            reasons = response.get("CancellationReasons", [])
            if response.get("Error", {}).get("Code") == "TransactionCanceledException" and any(
                r.get("Code") == "ConditionalCheckFailed" for r in reasons
            ):
                return False
            raise
        return True
