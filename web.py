"""Flask dashboard with one on-demand MJPEG encoder shared by all viewers."""

import collections
import logging
import threading
import time
from datetime import datetime

import cv2
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory
from werkzeug.serving import make_server

import config
import db
import health
from events import clear_all_events, disk_status, draw_boxes

log = logging.getLogger(__name__)

# Only these folders under media/ are served (events.db must not be downloadable)
MEDIA_SUBDIRS = {"snapshots", "thumbs", "clips"}
MAX_EVENTS = 200
# Temperature (runs vcgencmd) and disk usage (walks media/) are slow-ish,
# so /api/status refreshes them at most this often
STATUS_CACHE_S = 5


class QuietPollingFilter(logging.Filter):
    """Hide successful /api/events, /api/state, /api/status and /media requests from the werkzeug access
    log: the page polls every 2 s, which would flood app.log and wear the SD card.
    Errors (4xx/5xx) are still logged."""

    def filter(self, record):
        msg = record.getMessage()
        noisy = any(p in msg for p in ('"GET /api/events', '"GET /api/state', '"GET /api/status',
                                     '"GET /media/'))
        return not (noisy and (" 200 " in msg or " 304 " in msg))


logging.getLogger("werkzeug").addFilter(QuietPollingFilter())


class StreamEncoder:
    """Draws the overlay on the newest frame and encodes it as JPEG, at most
    STREAM_FPS times per second, shared by all viewers."""

    def __init__(self, camera, detector):
        self.camera = camera
        self.detector = detector
        self._lock = threading.Lock()
        self._jpeg = None
        self._encoded_at = 0.0
        self._last_frame_id = 0
        self._times = collections.deque(maxlen=config.STREAM_FPS * 2)

    def fps(self):
        return health.recent_fps(self._times, stale_after=1)

    def get_jpeg(self):
        """Return the newest overlay JPEG, encoding a new one if it is due."""
        with self._lock:
            now = time.time()
            if now - self._encoded_at < 1.0 / config.STREAM_FPS:
                return self._jpeg                     # another viewer just encoded it
            frame, frame_id, _ = self.camera.latest()
            if frame is None or frame_id == self._last_frame_id:
                return self._jpeg                     # no new camera frame yet
            self._last_frame_id = frame_id
            self._encoded_at = now
            self._times.append(now)

            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            img = draw_boxes(frame, self.detector.latest_boxes(), stamp)
            self._draw_fps(img)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY,
                                                 config.STREAM_JPEG_QUALITY])
            if ok:
                self._jpeg = buf.tobytes()
            return self._jpeg

    def _draw_fps(self, img):
        text = f"stream {self.fps():4.1f} fps | detect {self.detector.fps():3.1f} fps"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (4, 4), (12 + tw, 12 + th), (0, 0, 0), -1)
        cv2.putText(img, text, (8, 8 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)


def create_app(camera, detector, state, stop_event, notify=None):
    """notify(text) sends a Telegram message in the background (None = Telegram off)."""
    app = Flask(__name__)
    encoder = StreamEncoder(camera, detector)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/stream")
    def stream():
        def frames():
            interval = 1.0 / config.STREAM_FPS
            last_sent = None
            while not stop_event.is_set():
                started = time.time()
                jpeg = encoder.get_jpeg()
                if jpeg is not None and jpeg is not last_sent:
                    last_sent = jpeg
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n"
                           b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                           + jpeg + b"\r\n")
                time.sleep(max(0.0, interval - (time.time() - started)))

        log.info("stream viewer connected")
        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-cache"})

    @app.route("/api/events")
    def api_events():
        limit = min(max(request.args.get("limit", 50, type=int), 1), MAX_EVENTS)
        try:
            events = db.recent_events(limit)
        except Exception:
            log.exception("could not read events")
            return jsonify({"error": "could not read events"}), 500
        return jsonify(events)

    @app.route("/api/state")
    def api_state():
        return jsonify({"armed": state.armed})

    @app.route("/api/arm", methods=["POST"])
    def api_arm():
        # Require a JSON body: a plain HTML form on another website cannot send
        # one without the browser asking us first, so it cannot arm/disarm us
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get("armed"), bool):
            return jsonify({"error": 'send JSON {"armed": true} or {"armed": false}'}), 400

        armed = data["armed"]
        changed = state.set_armed(armed)
        if changed:
            log.info("%s from dashboard (%s)", "armed" if armed else "disarmed",
                     request.remote_addr)
            if notify:
                notify(f"System {'armed' if armed else 'disarmed'} from dashboard")
        return jsonify({"armed": state.armed, "changed": changed})

    slow_status = {"at": 0.0, "data": {}}
    slow_lock = threading.Lock()

    @app.route("/api/status")
    def api_status():
        with slow_lock:
            if time.time() - slow_status["at"] > STATUS_CACHE_S:
                try:
                    disk = disk_status()
                except OSError:
                    log.exception("could not read disk usage")
                    disk = {}
                slow_status["data"] = {"temp_c": health.cpu_temp_c(), **disk}
                slow_status["at"] = time.time()
            slow = dict(slow_status["data"])
        return jsonify({
            "armed": state.armed,
            "stream_fps": round(encoder.fps(), 1),
            "detect_fps": round(detector.fps(), 1),
            "hot": detector.hot,
            "ram_mb": round(health.rss_mb()),
            **slow,
        })

    @app.route("/api/events/clear", methods=["POST"])
    def api_clear():
        # JSON body required, same reason as /api/arm
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or data.get("confirm") is not True:
            return jsonify({"error": 'send JSON {"confirm": true}'}), 400
        try:
            deleted = clear_all_events()
        except Exception:
            log.exception("could not clear the event log")
            return jsonify({"error": "could not clear the event log"}), 500
        slow_status["at"] = 0.0          # show the freed disk space right away
        log.info("event log cleared from dashboard (%s)", request.remote_addr)
        if notify:
            notify(f"Event log cleared from dashboard ({deleted} events deleted)")
        return jsonify({"deleted": deleted})

    @app.route("/media/<subdir>/<path:filename>")
    def media(subdir, filename):
        if subdir not in MEDIA_SUBDIRS:
            abort(404)
        # The subfolder is the root, and send_from_directory rejects "../",
        # so a request can never reach events.db or anything outside it
        return send_from_directory(config.MEDIA_DIR / subdir, filename, max_age=3600)

    return app


class WebServer(threading.Thread):
    """Runs the Flask app in a background thread; stops when stop_event is set."""

    def __init__(self, camera, detector, state, stop_event, notify=None):
        super().__init__(name="web", daemon=True)
        self.stop_event = stop_event
        app = create_app(camera, detector, state, stop_event, notify)
        # threaded=True: one thread per request, so a stream never blocks the page
        self.server = make_server(config.WEB_HOST, config.WEB_PORT, app, threaded=True)

    def run(self):
        log.info("dashboard on port %d", config.WEB_PORT)
        # Shut the server down from a helper thread once stop_event is set
        threading.Thread(target=self._stop_when_asked, daemon=True).start()
        try:
            self.server.serve_forever()
        except Exception:
            log.exception("web server crashed")
        log.info("web server stopped")

    def _stop_when_asked(self):
        self.stop_event.wait()
        self.server.shutdown()
