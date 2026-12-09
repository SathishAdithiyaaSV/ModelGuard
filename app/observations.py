"""Bounded local request sample store for the single-node demonstration cluster."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


def connect(path: str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=3)
    db.execute("PRAGMA busy_timeout = 3000")
    db.execute("CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, timestamp REAL NOT NULL, payload TEXT NOT NULL)")
    return db


def record(path: str, payload: dict, limit: int = 5000) -> None:
    with connect(path) as db:
        db.execute("INSERT INTO requests (timestamp, payload) VALUES (?, ?)", (time.time(), json.dumps(payload, allow_nan=False)))
        db.execute("DELETE FROM requests WHERE id <= (SELECT COALESCE(MAX(id), 0) - ? FROM requests)", (limit,))


def recent(path: str, since: float, limit: int = 200) -> list[dict]:
    with connect(path) as db:
        rows = db.execute("SELECT payload FROM requests WHERE timestamp >= ? ORDER BY id DESC LIMIT ?", (since, limit)).fetchall()
    return [json.loads(row[0]) for row in reversed(rows)]
