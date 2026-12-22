"""SQLite event log (media/events.db).

Table events: id, ts (ISO local time), confidence, snapshot, thumbnail, clip.
Paths are relative to media/. clip stays NULL until the clip has been saved.

Each call opens its own short-lived connection, so any thread can use these
functions safely. We only write on events, never per frame.
"""
import sqlite3
from contextlib import closing

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    confidence REAL NOT NULL,
    snapshot   TEXT,
    thumbnail  TEXT,
    clip       TEXT
)
"""


def _connect():
    conn = sqlite3.connect(config.DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    config.MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    with closing(_connect()) as conn, conn:
        conn.execute(SCHEMA)


def insert_event(ts, confidence, snapshot, thumbnail):
    """Add an event and return its id."""
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO events (ts, confidence, snapshot, thumbnail) VALUES (?, ?, ?, ?)",
            (ts, confidence, snapshot, thumbnail))
        return cur.lastrowid


def set_clip(event_id, clip):
    """Returns False if the event no longer exists (the log was cleared meanwhile)."""
    with closing(_connect()) as conn, conn:
        cur = conn.execute("UPDATE events SET clip = ? WHERE id = ?", (clip, event_id))
        return cur.rowcount > 0


def recent_events(limit=10):
    """Newest events first, as a list of dicts."""
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]


def oldest_events(limit=20):
    """Oldest events first (used by the media cleanup)."""
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT * FROM events ORDER BY id ASC LIMIT ?", (limit,))
        return [dict(r) for r in rows]


def delete_event(event_id):
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM events WHERE id = ?", (event_id,))


def delete_all_events():
    """Delete every event and restart the ids at 1. Returns how many were deleted."""
    with closing(_connect()) as conn, conn:
        count = conn.execute("DELETE FROM events").rowcount
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
        return count


def count_events_since(ts):
    """Number of events at or after an ISO time, e.g. '2026-11-24' for today."""
    with closing(_connect()) as conn:
        return conn.execute("SELECT COUNT(*) FROM events WHERE ts >= ?", (ts,)).fetchone()[0]
