import sqlite3

from app.observations import latest_drift_check, record, record_drift_check, recent, release_stats


def test_release_stats_count_canary_share(tmp_path):
    store = str(tmp_path / "traffic.sqlite")
    for version in ["stable"] * 9 + ["canary"]:
        record(store, {"x": 1}, model_version=version)
    stats = release_stats(store, "canary", since=0)
    assert stats["canary_served"] == 1 and stats["total_served"] == 10
    assert stats["blast_radius_ratio"] == 0.1 and stats["complete"] is True


def test_old_request_table_is_migrated(tmp_path):
    store = str(tmp_path / "traffic.sqlite")
    with sqlite3.connect(store) as db:
        db.execute("CREATE TABLE requests (id INTEGER PRIMARY KEY, timestamp REAL NOT NULL, payload TEXT NOT NULL)")
        db.execute("INSERT INTO requests (timestamp, payload) VALUES (1, '{}')")
    record(store, {"x": 1}, model_version="v2")
    assert len(recent(store, since=0)) == 2


def test_latest_drift_check_feeds_the_alert(tmp_path):
    store = str(tmp_path / "traffic.sqlite")
    assert latest_drift_check(store) is None
    record_drift_check(store, {"result": "stable", "features": {"TX_AMOUNT": {"statistic": 0.05}}})
    record_drift_check(store, {"result": "triggered", "features": {"TX_AMOUNT": {"statistic": 0.6}}})
    latest = latest_drift_check(store)
    assert latest["drifted"] == 1 and latest["max_statistic"] == 0.6
