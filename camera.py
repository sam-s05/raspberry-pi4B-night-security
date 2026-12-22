"""Camera thread: grabs frames continuously from the webcam.

- latest()  -> newest decoded frame for the detector and the live stream
- recent()  -> ring buffer of the last ~5 s as JPEG bytes (for event clips)
- If no frame arrives for CAMERA_STALL_S seconds, the camera is reopened.
"""
import collections
import glob
import logging
import os
import threading
import time

import cv2

import config

log = logging.getLogger(__name__)


def find_camera_device():
    """Prefer the stable /dev/v4l/by-id path; fall back to index 0."""
    matches = sorted(glob.glob(config.CAMERA_GLOB))
    if matches:
        return os.path.realpath(matches[0])   # e.g. /dev/video0
    return config.CAMERA_FALLBACK_INDEX


class Camera(threading.Thread):
    def __init__(self, stop_event):
        super().__init__(name="camera", daemon=True)
        self.stop_event = stop_event
        self._lock = threading.Lock()
        self._cap = None

        self._frame = None          # newest frame (numpy BGR); replaced, never modified
        self._frame_id = 0          # increases by 1 for every new frame
        self._frame_time = 0.0
        self._buffer = collections.deque(maxlen=config.BUFFER_SECONDS * config.BUFFER_FPS)
        self._last_buffered = 0.0

        self.frames_read = 0        # counter for the FPS stat
        self.reopens = 0

    # ---- public API (called from other threads) ----

    def latest(self):
        """Return (frame, frame_id, timestamp). frame is None until the first read.
        Callers must not modify the frame in place (copy it first)."""
        with self._lock:
            return self._frame, self._frame_id, self._frame_time

    def recent(self):
        """Return a list of (timestamp, jpeg_bytes) for the last ~BUFFER_SECONDS."""
        with self._lock:
            return list(self._buffer)

    # ---- camera handling ----

    def _open(self):
        device = find_camera_device()
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        # Make read() give up instead of blocking forever if the camera hangs
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, config.CAMERA_READ_TIMEOUT_MS)
        if not cap.isOpened():
            cap.release()
            return False
        self._cap = cap
        log.info("camera opened: %s", device)
        return True

    def _close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _store(self, frame, now):
        """Save the new frame and, at BUFFER_FPS, a JPEG copy for the ring buffer."""
        jpeg = None
        if now - self._last_buffered >= 1.0 / config.BUFFER_FPS:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
            if ok:
                jpeg = buf.tobytes()
                self._last_buffered = now
        with self._lock:
            self._frame = frame
            self._frame_id += 1
            self._frame_time = now
            if jpeg is not None:
                self._buffer.append((now, jpeg))
        self.frames_read += 1

    def run(self):
        last_good = time.time()
        warned_missing = False

        while not self.stop_event.is_set():
            try:
                # (Re)open the camera if needed; retry every 2 s if it is unplugged
                if self._cap is None:
                    if not self._open():
                        if not warned_missing:
                            log.warning("camera not available, retrying every 2 s")
                            warned_missing = True
                        self.stop_event.wait(2)
                        continue
                    warned_missing = False
                    last_good = time.time()

                ok, frame = self._cap.read()
                now = time.time()
                if ok and frame is not None:
                    self._store(frame, now)
                    last_good = now
                elif now - last_good > config.CAMERA_STALL_S:
                    log.warning("no frame for %.0f s, reopening camera", now - last_good)
                    self._close()
                    self.reopens += 1
                else:
                    time.sleep(0.05)
            except Exception:
                log.exception("camera thread error")
                self._close()
                self.stop_event.wait(1)

        self._close()
        log.info("camera stopped")
