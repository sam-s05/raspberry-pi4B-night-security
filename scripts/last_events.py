"""Print the last N events from media/events.db (default 10).

Usage (on the Pi, in ~/night_security):
    .venv/bin/python scripts/last_events.py
    .venv/bin/python scripts/last_events.py 25
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # import project modules

import config  # noqa: E402
import db      # noqa: E402

limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10

if not config.DB_FILE.exists():
    raise SystemExit(f"no database yet at {config.DB_FILE}")

events = db.recent_events(limit)
if not events:
    print("no events yet")
for ev in events:
    print(f"#{ev['id']:<4} {ev['ts']}  conf={ev['confidence']:.2f}  "
          f"snapshot={ev['snapshot'] or '-'}  thumb={ev['thumbnail'] or '-'}  "
          f"clip={ev['clip'] or '-'}")
