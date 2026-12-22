"""Offline test for events.py: saving, disk thresholds and the 5 GB cleanup.

Uses a temporary media folder and tiny fake limits, so it never touches the
real media/ and does not need the camera (safe to run while the app runs).

Usage (on the Pi, in ~/night_security):
    .venv/bin/python scripts/test_events.py
"""
import logging
import sys
import tempfile
import threading
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # import project modules

import config  # noqa: E402
import db      # noqa: E402
import events  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

tmp = Path(tempfile.mkdtemp(prefix="ns_test_"))
config.MEDIA_DIR = tmp
config.DB_FILE = tmp / "events.db"
config.SNAPSHOT_DIR = tmp / "snapshots"
config.THUMB_DIR = tmp / "thumbs"
config.CLIP_DIR = tmp / "clips"

frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)   # noisy = big JPEG
boxes = [(100, 80, 300, 420, 0.87), (400, 100, 520, 400, 0.61)]
mgr = events.EventManager(threading.Event())
GB = 1024**3


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        sys.exit(1)


# 1. Normal event: snapshot + 320 px thumbnail + DB row
ev_id = mgr._save_event(events.datetime.now(), frame, boxes)[0]   # (id, conf, snapshot)
ev = db.recent_events(1)[0]
check("row inserted", ev["id"] == ev_id and abs(ev["confidence"] - 0.87) < 1e-6)
check("snapshot saved", (tmp / ev["snapshot"]).is_file())
import cv2  # noqa: E402
thumb = cv2.imread(str(tmp / ev["thumbnail"]))
check("thumbnail is 320x240", thumb.shape[:2] == (240, 320))
check("clip is NULL", ev["clip"] is None)

# 2. Low disk (< 2 GB): snapshots still saved, clips not allowed
with mock.patch("events.free_bytes", return_value=int(1.5 * GB)):
    check("clips disabled below 2 GB", not events.clips_allowed())
    mgr._save_event(events.datetime.now(), frame, boxes)
    check("snapshot still saved below 2 GB", db.recent_events(1)[0]["snapshot"] is not None)

# 3. Very low disk (< 500 MB): no media, but the event is still logged
with mock.patch("events.free_bytes", return_value=300 * 1024**2):
    mgr._save_event(events.datetime.now(), frame, boxes)
    ev = db.recent_events(1)[0]
    check("no media below 500 MB", ev["snapshot"] is None and ev["thumbnail"] is None)

# 4. Cleanup: lower the limit so only ~2 events fit, then check the oldest go first
for _ in range(4):
    mgr._save_event(events.datetime.now(), frame, boxes)
ids_before = [e["id"] for e in db.oldest_events(100)]
one_event = sum(p.stat().st_size for p in tmp.rglob("*.jpg")) / 6   # 6 events have media
config.MEDIA_MAX_BYTES = int(events.media_bytes() - 3 * one_event)
mgr.cleanup()
ids_after = [e["id"] for e in db.oldest_events(100)]
check(f"cleanup deleted the oldest events ({len(ids_before)} -> {len(ids_after)})",
      ids_after == ids_before[-len(ids_after):] and len(ids_after) < len(ids_before))
check("media now under the limit", events.media_bytes() <= config.MEDIA_MAX_BYTES)
print("disk status:", {k: round(v, 2) for k, v in events.disk_status().items()})

import shutil  # noqa: E402
shutil.rmtree(tmp)
print("all tests passed")
