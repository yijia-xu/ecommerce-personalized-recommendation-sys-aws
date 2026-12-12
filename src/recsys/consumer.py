"""Update user history and recommendations from a shopping event."""
from __future__ import annotations
from datetime import datetime, timezone

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .artifacts import ModelBundle
from .events import validate_event
from .retrieval import retrieve
from .state_store import UserState


def process_event(event: dict, store, bundle: ModelBundle) -> str:
    try:
        event = validate_event(event)
    except (ValueError, TypeError):
        return "invalid"
    user, item, event_id = event["user_id"], event["item_id"], event["event_id"]
    if item not in bundle.encoder.items:
        return "unknown_item"
    cutoff = datetime.fromisoformat(bundle.cutoff.replace("Z", "+00:00"))
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    if datetime.fromisoformat(event["event_time"]) <= cutoff:
        return "before_cutoff"
    for _ in range(5):
        if store.processed(user, event_id):
            return "duplicate"
        current = store.get(user)
        revision = current.revision if current else 0
        events = list(current.events if current else [])
        events.append(event)
        events.sort(key=lambda e: (e["event_time"], e["event_id"]))
        events = events[-bundle.encoder.max_history:]
        history = bundle.histories.get(user, []) + [e["item_id"] for e in events]
        seen = set(bundle.seen.get(user, []))
        # Exclude all retained events, even when the encoder truncates its history.
        recommendations = retrieve(bundle, user, history, seen)
        state = UserState(revision + 1, events, recommendations, bundle.version,
                          datetime.now(timezone.utc).isoformat())
        if store.commit(user, event_id, revision, state):
            return "updated"
    raise RuntimeError("Concurrent updates exceeded retry limit")
