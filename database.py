"""
database.py - SQLite logging for occupancy analytics (occupancy.db).

Tables
    events     every table state change (VACANT <-> OCCUPIED)
    snapshots  overall occupancy % sampled every few seconds (for the time chart)

A new connection is opened per call, so the worker thread and Flask
request threads can both use these functions safely.
"""
import sqlite3
from datetime import datetime

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    table_id    TEXT NOT NULL,
    video       TEXT NOT NULL,
    old_state   TEXT NOT NULL,
    new_state   TEXT NOT NULL,
    timestamp   TEXT NOT NULL,      -- wall-clock time the change was detected (ISO)
    video_time  REAL NOT NULL,      -- position in the video (s) where the change happened
    duration    REAL NOT NULL       -- seconds spent in old_state
);
CREATE TABLE IF NOT EXISTS snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    video       TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    occupied    INTEGER NOT NULL,
    total       INTEGER NOT NULL,
    pct         REAL NOT NULL
);
"""


def connect():
    conn = sqlite3.connect(config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with connect() as conn:
        conn.executescript(SCHEMA)


def now():
    return datetime.now().isoformat(timespec="seconds")


def log_event(video, event):
    """event comes from occupancy.Table._change()."""
    with connect() as conn:
        conn.execute(
            "INSERT INTO events (table_id, video, old_state, new_state, timestamp, video_time, duration) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (event["table_id"], video, event["old_state"], event["new_state"], now(),
             round(event["video_time"], 2), round(event["duration"], 2)),
        )


def log_snapshot(video, occupied, total, pct):
    with connect() as conn:
        conn.execute(
            "INSERT INTO snapshots (video, timestamp, occupied, total, pct) VALUES (?, ?, ?, ?, ?)",
            (video, now(), occupied, total, pct),
        )


# ---------------------------------------------------------------- analytics queries
def logged_videos():
    with connect() as conn:
        rows = conn.execute("SELECT DISTINCT video FROM events UNION SELECT DISTINCT video FROM snapshots")
        return sorted(r[0] for r in rows)


def occupancy_over_time(video, limit=500):
    """Most recent snapshots, oldest first."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT timestamp, pct FROM (SELECT * FROM snapshots WHERE video = ? ORDER BY id DESC LIMIT ?) "
            "ORDER BY id", (video, limit)).fetchall()
    return [dict(r) for r in rows]


def table_stats(video):
    """Per table: average dwell time (s) of finished visits and turnover (number of seatings)."""
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT table_id,
                   AVG(CASE WHEN old_state = 'OCCUPIED' THEN duration END) AS avg_dwell,
                   SUM(CASE WHEN new_state = 'OCCUPIED' THEN 1 ELSE 0 END) AS turnover
            FROM events WHERE video = ?
            GROUP BY table_id ORDER BY table_id
            """, (video,)).fetchall()
    return [{"table_id": r["table_id"], "avg_dwell": round(r["avg_dwell"] or 0, 1),
             "turnover": r["turnover"]} for r in rows]


def recent_events(video, limit=20):
    with connect() as conn:
        rows = conn.execute("SELECT * FROM events WHERE video = ? ORDER BY id DESC LIMIT ?",
                            (video, limit)).fetchall()
    return [dict(r) for r in rows]


# Self-test against a temporary database: python database.py
if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    config.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"
    init_db()
    log_event("demo cafe.mp4", {"table_id": "T1", "old_state": "VACANT", "new_state": "OCCUPIED",
                                "video_time": 2.0, "duration": 2.0})
    log_event("demo cafe.mp4", {"table_id": "T1", "old_state": "OCCUPIED", "new_state": "VACANT",
                                "video_time": 62.0, "duration": 60.0})
    log_snapshot("demo cafe.mp4", 1, 2, 50.0)
    print(logged_videos())
    print(table_stats("demo cafe.mp4"))
    print(occupancy_over_time("demo cafe.mp4"))
    print(recent_events("demo cafe.mp4")[0])
