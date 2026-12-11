"""Bounded local request sample store for the single-node demonstration cluster."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

DEFAULT_LIMIT = 20000


def connect(path: str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=3)
    db.execute("PRAGMA busy_timeout = 3000")
    db.execute("CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, timestamp REAL NOT NULL, payload TEXT NOT NULL)")
    columns = {row[1] for row in db.execute("PRAGMA table_info(requests)")}
    if "model_version" not in columns:
        try:
            db.execute("ALTER TABLE requests ADD COLUMN model_version TEXT")
        except sqlite3.OperationalError as error:
            # Another pod may have migrated the shared database concurrently.
            if "duplicate column" not in str(error):
                raise
    db.execute("CREATE TABLE IF NOT EXISTS drift_checks (timestamp REAL NOT NULL, result TEXT NOT NULL, "
               "drifted INTEGER NOT NULL, max_statistic REAL)")
    return db


def record(path: str, payload: dict, limit: int = DEFAULT_LIMIT, model_version: str | None = None) -> None:
    with connect(path) as db:
        db.execute("INSERT INTO requests (timestamp, payload, model_version) VALUES (?, ?, ?)",
                   (time.time(), json.dumps(payload, allow_nan=False), model_version))
        db.execute("DELETE FROM requests WHERE id <= (SELECT COALESCE(MAX(id), 0) - ? FROM requests)", (limit,))


def recent(path: str, since: float, limit: int = 200) -> list[dict]:
    with connect(path) as db:
        rows = db.execute("SELECT payload FROM requests WHERE timestamp >= ? ORDER BY id DESC LIMIT ?", (since, limit)).fetchall()
    return [json.loads(row[0]) for row in reversed(rows)]


def release_stats(path: str, version: str, since: float, until: float | None = None) -> dict:
    """Count live predictions served by one revision versus all revisions in a window."""
    until = time.time() if until is None else until
    with connect(path) as db:
        served = db.execute("SELECT COUNT(*) FROM requests WHERE model_version = ? AND timestamp BETWEEN ? AND ?",
                            (version, since, until)).fetchone()[0]
        total = db.execute("SELECT COUNT(*) FROM requests WHERE timestamp BETWEEN ? AND ?", (since, until)).fetchone()[0]
        oldest, first_id = db.execute("SELECT MIN(timestamp), MIN(id) FROM requests").fetchone()
    return {"version": version, "since": since, "until": until, "canary_served": served, "total_served": total,
            "blast_radius_ratio": served / total if total else None,
            # Rows are evicted oldest first; if any row inside the window may
            # have been evicted, the counts are only a lower bound.
            "complete": first_id in (None, 1) or (oldest is not None and oldest <= since)}


def record_drift_check(path: str, result: dict) -> None:
    statistics = [feature["statistic"] for feature in result.get("features", {}).values()]
    drifted = int(result.get("result") in {"drift", "triggered", "cooldown"})
    with connect(path) as db:
        db.execute("INSERT INTO drift_checks (timestamp, result, drifted, max_statistic) VALUES (?, ?, ?, ?)",
                   (time.time(), result.get("result", "unknown"), drifted, max(statistics) if statistics else None))
        db.execute("DELETE FROM drift_checks WHERE timestamp < ?", (time.time() - 7 * 86400,))


def latest_drift_check(path: str) -> dict | None:
    if not Path(path).exists():
        return None
    with connect(path) as db:
        row = db.execute("SELECT timestamp, drifted, max_statistic FROM drift_checks ORDER BY timestamp DESC LIMIT 1").fetchone()
    if row is None:
        return None
    return {"timestamp": row[0], "drifted": row[1], "max_statistic": row[2] if row[2] is not None else float("nan")}


def main():
    parser = argparse.ArgumentParser(description="Inspect the shared live request store")
    sub = parser.add_subparsers(dest="action", required=True)
    stats = sub.add_parser("stats", help="Blast radius of one revision")
    stats.add_argument("--database", default="/var/modelguard/traffic.sqlite")
    stats.add_argument("--version", required=True)
    stats.add_argument("--since", type=float, required=True)
    stats.add_argument("--until", type=float)
    args = parser.parse_args()
    print(json.dumps(release_stats(args.database, args.version, args.since, args.until)))


if __name__ == "__main__":
    main()
