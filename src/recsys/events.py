"""Simulate and validate shopping events."""
from __future__ import annotations
import random
from datetime import datetime, timedelta, timezone
from typing import Iterator

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .artifacts import ModelBundle


def validate_event(event: dict) -> dict:
    if not isinstance(event, dict):
        raise ValueError("Event must be an object")
    for field in ("event_id", "user_id", "item_id", "event_type", "event_time"):
        if not isinstance(event.get(field), str) or not event[field].strip():
            raise ValueError(f"Missing or invalid {field}")
    if event["event_type"] not in {"view", "add_to_cart"}:
        raise ValueError("Unsupported event type")
    time = datetime.fromisoformat(event["event_time"].replace("Z", "+00:00"))
    if time.tzinfo is None:
        raise ValueError("Event time must include a timezone")
    return {**event, "event_time": time.astimezone(timezone.utc).isoformat()}


def generate_events(bundle: ModelBundle, seed: int, count: int) -> Iterator[dict]:
    if count < 0 or not bundle.catalog or not bundle.encoder.users:
        raise ValueError("Events require a nonempty catalog and users")
    rng = random.Random(seed)
    start = datetime.fromisoformat(bundle.cutoff.replace("Z", "+00:00"))
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    users = sorted(bundle.encoder.users)
    for i in range(count):
        yield {"event_id": f"demo-{seed}-{i}", "user_id": rng.choice(users),
               "item_id": rng.choice(bundle.catalog),
               "event_type": rng.choice(["view", "add_to_cart"]),
               "event_time": (start + timedelta(seconds=i + 1)).isoformat()}
