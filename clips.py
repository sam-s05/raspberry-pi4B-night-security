"""Merge two JPEG buffer snapshots around a trigger and encode the clip in the background."""

import logging
import shutil
import subprocess
import threading
import time

import config

log = logging.getLogger(__name__)

# One ffmpeg at a time, so two close events can't take all 4 cores from detection
_encode_lock = threading.Lock()


def merge_frames(pre, post, start, end):
    """Merge two ring-buffer copies of (timestamp, jpeg), drop duplicates and keep
    only the frames between start and end (Unix times)."""
    by_time = {ts: jpeg for ts, jpeg in pre + post if start <= ts <= end}
    return sorted(by_time.items())


def encode_mp4(jpegs, fps, out_path):
    """Encode a list of JPEG bytes into an H.264 MP4. Returns True on success.
    ffmpeg writes to a .part file first, so a half-written clip is never served."""
    part = out_path.with_name(out_path.name + ".part")
    cmd = ["nice", "-n", "10", "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           # input: JPEG images on stdin at the real capture rate
           "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", f"{fps:.3f}", "-i", "-",
           # Convert full-range webcam JPEGs to standard-range video.
           "-vf", "scale=out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-threads", "2", "-an", "-f", "mp4", str(part)]
    try:
        result = subprocess.run(cmd, input=b"".join(jpegs), capture_output=True,
                                timeout=config.FFMPEG_TIMEOUT_S)
        ok = result.returncode == 0 and part.is_file() and part.stat().st_size > 0
        if not ok:
            err = result.stderr.decode(errors="replace").strip()[-300:]
            log.warning("ffmpeg failed (exit %d): %s", result.returncode, err)
    except subprocess.TimeoutExpired:
        log.warning("ffmpeg took more than %d s, clip dropped", config.FFMPEG_TIMEOUT_S)
        ok = False
    except OSError as e:
        log.warning("could not run ffmpeg (%s), clip dropped", e)
        ok = False

    if ok:
        part.replace(out_path)
    else:
        part.unlink(missing_ok=True)
    return ok


def media_path(folder, when, extension):
    """Add a suffix if multiple events share a timestamp."""
    stem = when.strftime("%Y%m%d_%H%M%S")
    path = folder / (stem + extension)
    n = 0
    while path.exists():
        n += 1
        path = folder / f"{stem}_{n}{extension}"
    return path


class ClipRecorder(threading.Thread):
    """Records the clip of one event. Create it at the trigger, then start() it."""

    def __init__(self, camera, when, stop_event, on_ready):
        super().__init__(name="clip", daemon=True)
        self.camera = camera
        self.when = when                      # datetime of the event (file name, caption)
        self.stop_event = stop_event
        self.on_ready = on_ready
        self.trigger_time = time.time()
        self._pre = camera.recent()           # copy now, before these frames leave the buffer
        self._event_id = None
        self._row_ready = threading.Event()

    def set_event_id(self, event_id):
        """Called by the events worker once the DB row exists (None if saving failed)."""
        self._event_id = event_id
        self._row_ready.set()

    def run(self):
        try:
            self._record()
        except Exception:
            log.exception("clip recording failed")
        finally:
            self._pre = None                  # free the JPEGs

    def _record(self):
        # Wait until the ring buffer holds the post-event frames
        start = self.trigger_time - config.CLIP_PRE_S
        end = self.trigger_time + config.CLIP_POST_S
        if self.stop_event.wait(max(0.0, end - time.time()) + 0.3):
            return                            # shutting down
        frames = merge_frames(self._pre, self.camera.recent(), start, end)
        self._pre = None
        if len(frames) < 2:
            log.warning("clip dropped: only %d frames in the buffer", len(frames))
            return

        # Real capture rate, so the clip plays at normal speed
        seconds = frames[-1][0] - frames[0][0]
        fps = (len(frames) - 1) / seconds

        # The events worker saves the row within a second; wait for its id
        if not self._row_ready.wait(30) or self._event_id is None:
            log.warning("clip dropped: the event was not saved")
            return

        free = shutil.disk_usage(config.MEDIA_DIR).free
        if free < config.MIN_FREE_FOR_CLIPS:
            log.warning("event %d: only %.1f GB free, clip not saved",
                        self._event_id, free / 1024**3)
            return

        started = time.time()
        with _encode_lock:
            path = media_path(config.CLIP_DIR, self.when, ".mp4")
            ok = encode_mp4([jpeg for _, jpeg in frames], fps, path)
        del frames
        if not ok:
            return
        log.info("event %d: clip saved %s (%.1f s, %.1f fps, %.0f KB, encoded in %.1f s)",
                 self._event_id, path.name, seconds, fps, path.stat().st_size / 1024,
                 time.time() - started)
        self.on_ready(self._event_id, f"clips/{path.name}", self.when, seconds)
