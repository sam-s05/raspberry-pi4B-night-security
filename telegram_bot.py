"""Poll Telegram for commands from one chat and rate-limit outgoing alerts."""

import logging
import threading
import time
from datetime import datetime

import cv2
import requests

import config
import db
import health
from events import disk_status, draw_boxes

log = logging.getLogger(__name__)

API_URL = "https://api.telegram.org/bot{token}/{method}"
POLL_TIMEOUT_S = 20          # long poll: Telegram holds getUpdates open this long
MIN_SEND_INTERVAL_S = 1.0    # ~1 message/s to our chat
RETRY_DELAY_S = 5            # wait after a network error

COMMANDS = [
    ("arm", "Arm the system"),
    ("disarm", "Disarm the system"),
    ("snap", "Live photo with detection boxes"),
    ("status", "Armed state, uptime, FPS, temperature, disk"),
]
HELP_TEXT = "Commands:\n" + "\n".join(f"/{c} - {d}" for c, d in COMMANDS)


class TelegramError(Exception):
    pass


def safe_error(e):
    """Error text without the bot token (requests errors include the URL)."""
    text = str(e)
    return text.replace(config.TELEGRAM_TOKEN, "<token>") if config.TELEGRAM_TOKEN else text


def format_duration(seconds):
    """e.g. 3725 -> '1h 2m 5s'."""
    seconds = int(seconds)
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if days:
        return f"{days}d {hours}h {minutes}m"
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    return f"{minutes}m {seconds}s"


class TelegramBot(threading.Thread):
    def __init__(self, state, camera, detector, stop_event, started_at):
        super().__init__(name="telegram", daemon=True)
        self.state = state
        self.camera = camera
        self.detector = detector
        self.stop_event = stop_event
        self.started_at = started_at
        self.chat_id = str(config.TELEGRAM_CHAT_ID).strip()

        self._session = requests.Session()
        self._send_lock = threading.Lock()   # event alerts will also send from another thread
        self._last_send = 0.0

    # ---- Bot API calls ----

    def _call(self, method, params=None, files=None, http_timeout=15):
        """Call a Bot API method and return its 'result'. Raises on any error."""
        url = API_URL.format(token=config.TELEGRAM_TOKEN, method=method)
        while True:
            if files:
                resp = self._session.post(url, data=params, files=files, timeout=http_timeout)
            else:
                resp = self._session.post(url, json=params or {}, timeout=http_timeout)
            try:
                body = resp.json()
            except ValueError:
                raise TelegramError(f"{method}: HTTP {resp.status_code}, not JSON")
            if resp.status_code == 429:
                wait = body.get("parameters", {}).get("retry_after", 5)
                log.warning("Telegram rate limit on %s, waiting %s s", method, wait)
                if self.stop_event.wait(wait):
                    raise TelegramError("shutting down")
                continue
            if not body.get("ok"):
                raise TelegramError(f"{method}: {body.get('description', resp.status_code)}")
            return body["result"]

    def _send(self, method, params, files=None, http_timeout=15):
        """Send to our chat, at most ~1 message per second."""
        with self._send_lock:
            wait = MIN_SEND_INTERVAL_S - (time.time() - self._last_send)
            if wait > 0:
                time.sleep(wait)
            try:
                return self._call(method, {"chat_id": self.chat_id, **params},
                                  files=files, http_timeout=http_timeout)
            finally:
                self._last_send = time.time()

    def send_message(self, text):
        return self._send("sendMessage", {"text": text})

    def send_photo(self, jpeg_bytes, caption=""):
        files = {"photo": ("snap.jpg", jpeg_bytes, "image/jpeg")}
        return self._send("sendPhoto", {"caption": caption}, files=files, http_timeout=30)

    def send_video(self, mp4_bytes, duration_s, caption=""):
        """Send an event clip (must be under 50 MB). Size and duration let
        Telegram show the right preview before it is downloaded."""
        files = {"video": ("clip.mp4", mp4_bytes, "video/mp4")}
        params = {"caption": caption, "duration": duration_s, "supports_streaming": "true",
                  "width": config.CAMERA_WIDTH, "height": config.CAMERA_HEIGHT}
        return self._send("sendVideo", params, files=files, http_timeout=120)

    def notify(self, text):
        """Send a message in the background and return at once. Used by the
        dashboard, so a slow or offline Telegram never delays the web page."""
        def worker():
            try:
                self.send_message(text)
            except Exception as e:
                log.warning("could not send Telegram notice %r: %s", text, safe_error(e))
        threading.Thread(target=worker, name="tg-notify", daemon=True).start()

    # ---- commands ----

    def cmd_set_armed(self, armed):
        if not self.state.set_armed(armed):
            return "Already armed." if armed else "Already disarmed."
        return "Armed. You will get an alert when a person is detected." if armed else "Disarmed."

    def cmd_snap(self):
        frame, _, frame_time = self.camera.latest()
        if frame is None or time.time() - frame_time > config.CAMERA_STALL_S:
            return "No camera frame available right now."
        boxes = self.detector.latest_boxes()
        now = datetime.now()
        img = draw_boxes(frame, boxes, now.strftime("%Y-%m-%d %H:%M:%S"))
        ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, config.SNAPSHOT_QUALITY])
        if not ok:
            return "Could not encode the frame."
        people = f"{len(boxes)} person(s) in view" if boxes else "nobody in view"
        armed = "ARMED" if self.state.armed else "disarmed"
        self.send_photo(jpeg.tobytes(), caption=f"Live {now:%H:%M:%S} - {people} - {armed}")
        return None   # the photo is the reply

    def cmd_status(self):
        temp = health.cpu_temp_c()
        disk = disk_status()
        today = db.count_events_since(datetime.now().strftime("%Y-%m-%d"))
        lines = [
            f"System: {'ARMED' if self.state.armed else 'disarmed'}",
            f"Uptime: {format_duration(time.time() - self.started_at)}",
            f"Events today: {today}",
            f"Detection: {self.detector.fps():.1f} FPS",
            f"Temperature: {f'{temp:.1f} °C' if temp is not None else 'n/a'}"
            + (" (hot, detection slowed)" if self.detector.hot else ""),
            f"Disk free: {disk['free_gb']:.1f} GB of {disk['total_gb']:.0f} GB "
            f"(media {disk['media_gb']:.2f} GB)",
        ]
        return "\n".join(lines)

    def _handle_update(self, update):
        msg = update.get("message")
        if not msg or "text" not in msg:
            return
        chat_id = str(msg["chat"]["id"])
        if chat_id != self.chat_id:
            log.warning("ignored message from unknown chat %s", chat_id)
            return

        # "/arm@my_bot extra words" -> "arm"
        command = msg["text"].split()[0].lstrip("/").split("@")[0].lower() \
            if msg["text"].startswith("/") else ""
        handler = {
            "arm": lambda: self.cmd_set_armed(True),
            "disarm": lambda: self.cmd_set_armed(False),
            "snap": self.cmd_snap,
            "status": self.cmd_status,
        }.get(command)
        log.info("telegram command: %s", msg["text"][:40])

        try:
            reply = handler() if handler else HELP_TEXT
        except (requests.RequestException, TelegramError):
            raise   # network problem: handled by the polling loop
        except Exception:
            log.exception("command %s failed", command)
            reply = f"Sorry, /{command} failed. Check app.log."
        if reply:
            self.send_message(reply)

    # ---- polling loop ----

    def _setup(self):
        """Register the command menu and drop commands sent while we were offline
        (an old /disarm should not suddenly run when the Pi comes back)."""
        self._call("setMyCommands",
                   {"commands": [{"command": c, "description": d} for c, d in COMMANDS]})
        self._call("deleteWebhook", {"drop_pending_updates": True})
        me = self._call("getMe")
        log.info("Telegram bot @%s ready, commands registered", me.get("username"))

    def run(self):
        ready = False
        offset = 0
        network_ok = True

        while not self.stop_event.is_set():
            try:
                if not ready:
                    self._setup()
                    ready = True
                updates = self._call(
                    "getUpdates",
                    {"offset": offset, "timeout": POLL_TIMEOUT_S, "allowed_updates": ["message"]},
                    http_timeout=POLL_TIMEOUT_S + 10)
                if not network_ok:
                    log.info("Telegram reachable again")
                    network_ok = True
                for update in updates:
                    offset = update["update_id"] + 1   # confirm it, even if handling fails
                    self._handle_update(update)
            except (requests.RequestException, TelegramError) as e:
                # Log the first failure only, then stay quiet until it works again
                if network_ok:
                    log.warning("Telegram unreachable (%s), retrying every %d s",
                                safe_error(e), RETRY_DELAY_S)
                    network_ok = False
                self.stop_event.wait(RETRY_DELAY_S)
            except Exception:
                log.exception("telegram thread error")
                self.stop_event.wait(RETRY_DELAY_S)

        log.info("telegram stopped")
