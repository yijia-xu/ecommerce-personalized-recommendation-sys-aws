"""State store contract for event processing."""
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class UserState:
    revision: int = 0
    events: list[dict] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    model_version: str = ""
    updated_at: str = ""


class LocalStateStore:
    """In-process state and deduplication for local replay."""
    def __init__(self):
        self.states = {}
        self.markers = set()
        self.lock = Lock()

    def get(self, user_id: str) -> UserState | None:
        with self.lock:
            return self.states.get(user_id)

    def processed(self, user_id: str, event_id: str) -> bool:
        with self.lock:
            return (user_id, event_id) in self.markers

    def commit(self, user_id: str, event_id: str, expected_revision: int, state: UserState) -> bool:
        with self.lock:
            current = self.states.get(user_id)
            revision = current.revision if current else 0
            if revision != expected_revision or (user_id, event_id) in self.markers:
                return False
            self.states[user_id] = state
            self.markers.add((user_id, event_id))
            return True
