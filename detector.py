"""Run person detection on the latest frame, skipping stale frames to avoid a backlog."""

import collections
import logging
import os
import threading
import time

# NCNN's worker threads busy-spin between layers by default. Passive waiting
# gives the same detection speed with ~40% less CPU. Must be set before import.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from ultralytics import YOLO  # noqa: E402

import config
import health

log = logging.getLogger(__name__)


class Detector(threading.Thread):
    def __init__(self, camera, state, stop_event, on_event=None):
        super().__init__(name="detector", daemon=True)
        self.camera = camera
        self.state = state
        self.stop_event = stop_event
        self.on_event = on_event          # called with (frame, boxes) on each event

        # Load the model here (on the main thread) so a missing model stops startup
        log.info("loading model %s", config.MODEL_PATH)
        self.model = YOLO(str(config.MODEL_PATH), task="detect")

        self._lock = threading.Lock()
        self._boxes = []                  # [(x1, y1, x2, y2, conf), ...] in frame pixels
        self.inferences = 0               # counter for the FPS stat
        self._recent = collections.deque(maxlen=20)   # times of the last inferences
        self.hot = False

        self._hits = 0                    # consecutive cycles with a person
        self._last_event = 0.0

    def latest_boxes(self):
        with self._lock:
            return list(self._boxes)

    def fps(self):
        return health.recent_fps(self._recent, stale_after=2)

    def _detect(self, frame):
        result = self.model.predict(frame, imgsz=config.IMGSZ, conf=config.CONF_THRESHOLD,
                                    classes=[config.PERSON_CLASS], verbose=False)[0]
        boxes = []
        for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            x1, y1, x2, y2 = (int(v) for v in xyxy)
            boxes.append((x1, y1, x2, y2, float(conf)))
        return boxes

    def _check_trigger(self, frame, boxes):
        self._hits = self._hits + 1 if boxes else 0
        if not self.state.armed or self._hits < config.TRIGGER_CYCLES:
            return
        now = time.time()
        if now - self._last_event < config.COOLDOWN_S:
            return

        self._last_event = now
        conf = max(b[4] for b in boxes)
        log.info("EVENT: person conf=%.2f", conf)
        if self.on_event is not None:
            try:
                self.on_event(frame, boxes)
            except Exception:
                log.exception("event handler failed")

    def _check_temperature(self):
        temp = health.cpu_temp_c()
        if temp is None:
            return
        hot = temp > config.HOT_TEMP_C
        if hot and not self.hot:
            log.warning("CPU %.1f C > %.0f C, slowing detection down", temp, config.HOT_TEMP_C)
        elif self.hot and not hot:
            log.info("CPU %.1f C, back to full detection speed", temp)
        self.hot = hot

    def run(self):
        last_id = 0
        last_temp_check = 0.0

        while not self.stop_event.is_set():
            try:
                now = time.time()
                if now - last_temp_check >= config.TEMP_CHECK_INTERVAL_S:
                    self._check_temperature()
                    last_temp_check = now

                frame, frame_id, _ = self.camera.latest()
                if frame is None or frame_id == last_id:
                    time.sleep(0.01)      # no new frame yet
                    continue
                last_id = frame_id

                started = time.time()
                boxes = self._detect(frame)
                with self._lock:
                    self._boxes = boxes
                self.inferences += 1
                self._recent.append(time.time())
                self._check_trigger(frame, boxes)

                # Rest until the next cycle (longer while the CPU is hot)
                pause = 1.0 / config.DETECT_MAX_FPS - (time.time() - started)
                if self.hot:
                    pause = max(pause, config.HOT_SLEEP_S)
                if pause > 0:
                    self.stop_event.wait(pause)
            except Exception:
                log.exception("detector thread error")
                self.stop_event.wait(1)

        log.info("detector stopped")
