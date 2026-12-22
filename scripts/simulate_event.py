"""Fire one fake event through the real pipeline, without YOLO or a person.

Uses the real camera, events worker, clip recorder, media/events.db and Telegram,
so it checks everything after the detector: snapshot, DB row, photo alert, the
5 s + 5 s clip and sendVideo. The event shows up on the dashboard like a real one.

Stop the app first (it needs the camera):
    tmux kill-session -t app
    .venv/bin/python scripts/simulate_event.py
"""
import logging
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # import project modules

import config                       # noqa: E402
import db                           # noqa: E402
from camera import Camera           # noqa: E402
from events import EventManager     # noqa: E402
from telegram_bot import TelegramBot  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)-8s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("simulate")

stop = threading.Event()
camera = Camera(stop)
events = EventManager(stop, camera)
if config.TELEGRAM_TOKEN and config.TELEGRAM_CHAT_ID:
    # Only used to send; its polling loop is not started
    events.telegram = TelegramBot(None, camera, None, stop, time.time())
camera.start()
events.start()

log.info("filling the ring buffer for %d s...", config.BUFFER_SECONDS + 1)
time.sleep(config.BUFFER_SECONDS + 1)
frame, _, _ = camera.latest()
if frame is None:
    sys.exit("no camera frame")
h, w = frame.shape[:2]
log.info("EVENT (simulated)")
events.on_event(frame, [(w // 4, h // 6, 3 * w // 4, h - 10, 0.99)])

# Wait for the clip column to be filled in (5 s post + encoding + upload)
deadline = time.time() + 90
while time.time() < deadline:
    time.sleep(1)
    ev = db.recent_events(1)[0]
    if ev["clip"] and not any(t.name == "clip" for t in threading.enumerate()):
        break
log.info("latest event: %s", ev)
stop.set()
time.sleep(1)
sys.exit(0 if ev["clip"] else 1)
