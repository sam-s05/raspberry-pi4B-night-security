"""Night Security entry point: starts the threads and logs health stats.

Usage:
    .venv/bin/python main.py

The armed state comes only from state.json (state.py). Arm and disarm with
Telegram (/arm, /disarm) or the dashboard.
"""
import logging
import signal
import sys
import threading
import time
from logging.handlers import RotatingFileHandler

import config
import health
from camera import Camera
from detector import Detector
from events import EventManager, disk_status
from state import ArmedState
from telegram_bot import TelegramBot
from web import WebServer

log = logging.getLogger("main")


def setup_logging():
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)-8s %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    file_handler = RotatingFileHandler(config.LOG_FILE, maxBytes=5 * 1024 * 1024,
                                       backupCount=3)
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[file_handler, console])


def log_stats(camera, detector, state, elapsed, prev_counts):
    """Log FPS, RAM, temperature and throttling; warn if anything looks bad."""
    frames, inferences = camera.frames_read, detector.inferences
    cam_fps = (frames - prev_counts[0]) / elapsed
    det_fps = (inferences - prev_counts[1]) / elapsed
    rss = health.rss_mb()
    temp = health.cpu_temp_c()
    throttled = health.throttled()

    disk = disk_status()

    temp_str = f"{temp:.1f}C" if temp is not None else "n/a"
    log.info("stats: detection %.1f fps, camera %.1f fps, RAM %.0f MB, temp %s, "
             "throttled=%s, disk free %.1f GB, media %.2f GB, armed=%s%s",
             det_fps, cam_fps, rss, temp_str, throttled, disk["free_gb"],
             disk["media_gb"], state.armed, " (HOT, slowed)" if detector.hot else "")

    if rss > config.RAM_WARN_MB:
        log.warning("RAM %.0f MB is above %d MB", rss, config.RAM_WARN_MB)
    if disk["free_gb"] * 1024**3 < config.MIN_FREE_FOR_CLIPS:
        log.warning("disk free %.1f GB is low", disk["free_gb"])
    if throttled not in (None, "0x0"):
        log.warning("Pi reports throttling/under-voltage: %s", throttled)
    return frames, inferences


def main():
    started_at = time.time()
    setup_logging()
    log.info("Night Security starting")

    state = ArmedState(config.STATE_FILE)
    log.info("armed=%s (from state.json)", state.armed)

    stop_event = threading.Event()

    # systemd stops the service with SIGTERM: treat it like Ctrl+C
    def on_sigterm(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_sigterm)

    camera = Camera(stop_event)
    events = EventManager(stop_event, camera)
    try:
        detector = Detector(camera, state, stop_event, on_event=events.on_event)
    except Exception:
        log.exception("could not load the model, exiting")
        return 1

    bot = None
    if config.TELEGRAM_TOKEN and config.TELEGRAM_CHAT_ID:
        bot = TelegramBot(state, camera, detector, stop_event, started_at)
        events.telegram = bot     # the events worker sends the alerts
    else:
        log.warning("TELEGRAM_TOKEN or TELEGRAM_CHAT_ID missing in .env, Telegram disabled")

    try:
        web = WebServer(camera, detector, state, stop_event,
                        notify=bot.notify if bot else None)
    except OSError:
        log.exception("could not start the dashboard (is port %d in use?)", config.WEB_PORT)
        return 1

    workers = [camera, events, detector, web]
    if bot:
        workers.append(bot)

    for worker in workers:
        worker.start()

    try:
        prev_counts = (0, 0)
        last_stats = time.time()
        while True:
            time.sleep(1)
            now = time.time()
            if now - last_stats >= config.STATS_INTERVAL_S:
                try:
                    prev_counts = log_stats(camera, detector, state, now - last_stats,
                                            prev_counts)
                except Exception:
                    log.exception("stats logging failed")
                last_stats = now
            if not all(t.is_alive() for t in workers):
                log.error("a worker thread died, exiting so systemd can restart us")
                return 1
    except KeyboardInterrupt:
        log.info("shutting down...")
    finally:
        stop_event.set()
        # The Telegram thread may be in a 20 s long poll; it is a daemon thread,
        # so we don't wait for it beyond the timeout.
        for worker in reversed(workers):
            worker.join(timeout=5 if worker.name != "telegram" else 1)
        log.info("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
