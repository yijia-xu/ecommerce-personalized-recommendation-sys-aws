"""Handle Kinesis batches in Lambda."""
import base64
import json
import logging
import os

from .consumer import process_event
from .dynamodb_store import DynamoStateStore
from .runtime import load_runtime_bundle

logger = logging.getLogger(__name__)
_runtime = None


def runtime():
    global _runtime
    if _runtime is None:
        import boto3
        _runtime = (load_runtime_bundle(),
                    DynamoStateStore(boto3.client("dynamodb"), os.environ["RECSYS_DYNAMODB_TABLE"]))
    return _runtime


def handler(event, context):
    bundle, store = runtime()
    failures = []
    for record in event.get("Records", []):
        sequence = record["kinesis"]["sequenceNumber"]
        try:
            payload = json.loads(base64.b64decode(record["kinesis"]["data"]))
        except (ValueError, TypeError):
            logger.warning("Skipping malformed event at sequence %s", sequence)
            continue
        try:
            outcome = process_event(payload, store, bundle)
            logger.info("Event outcome: %s", outcome)
        except Exception:
            logger.exception("Event processing failed at sequence %s", sequence)
            failures.append({"itemIdentifier": sequence})
            break
    return {"batchItemFailures": failures}
