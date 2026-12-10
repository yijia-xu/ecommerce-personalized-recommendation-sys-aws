"""Persistent local state and event markers for replay."""
import json
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path

from .state_store import UserState


class SQLiteStateStore:
    def __init__(self, path: str | Path, retention_seconds: int = 86400):
        self.path = str(path)
        self.retention = retention_seconds
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS states (user_id TEXT PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS markers (user_id TEXT, event_id TEXT, expires INTEGER, PRIMARY KEY(user_id,event_id))")

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def get(self, user_id: str) -> UserState | None:
        with self.connect() as db:
            row = db.execute("SELECT data FROM states WHERE user_id=?", (user_id,)).fetchone()
        return UserState(**json.loads(row[0])) if row else None

    def processed(self, user_id: str, event_id: str) -> bool:
        with self.connect() as db:
            row = db.execute("SELECT expires FROM markers WHERE user_id=? AND event_id=?",
                             (user_id, event_id)).fetchone()
        return bool(row and row[0] > time.time())

    def commit(self, user_id: str, event_id: str, expected_revision: int, state: UserState) -> bool:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            marker = db.execute("SELECT expires FROM markers WHERE user_id=? AND event_id=?",
                                (user_id, event_id)).fetchone()
            row = db.execute("SELECT data FROM states WHERE user_id=?", (user_id,)).fetchone()
            revision = json.loads(row[0])["revision"] if row else 0
            if revision != expected_revision or (marker and marker[0] > time.time()):
                return False
            db.execute("INSERT OR REPLACE INTO states VALUES (?, ?)", (user_id, json.dumps(asdict(state))))
            db.execute("INSERT OR REPLACE INTO markers VALUES (?, ?, ?)",
                       (user_id, event_id, int(time.time()) + self.retention))
        return True
