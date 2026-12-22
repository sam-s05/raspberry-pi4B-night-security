"""Save detections and send alerts on a worker thread while clips record separately."""

import logging
import queue
import shutil
import threading
from datetime import datetime

import cv2

import config
import db
from clips import ClipRecorder, media_path

log = logging.getLogger(__name__)

# Saving an event, the auto-cleanup and "Clear log" never run at the same time,
# so a clear can't leave a DB row pointing at a half-deleted snapshot
_media_lock = threading.Lock()



def free_bytes():
    return shutil.disk_usage(config.MEDIA_DIR).free


def media_bytes():
    """Total size of everything under media/."""
    return sum(p.stat().st_size for p in config.MEDIA_DIR.rglob("*") if p.is_file())


def clips_allowed():
    return free_bytes() >= config.MIN_FREE_FOR_CLIPS


def disk_status():
    """Numbers for the dashboard and /status."""
    usage = shutil.disk_usage(config.MEDIA_DIR)
    return {
        "free_gb": usage.free / 1024**3,
        "total_gb": usage.total / 1024**3,
        "used_pct": 100 * usage.used / usage.total,
        "media_gb": media_bytes() / 1024**3,
    }


def clear_all_events():
    """Delete all events and their snapshots, thumbnails and clips.
    Returns the number of events deleted. Clips still being encoded (*.part)
    are left alone; clip_ready deletes them when they finish."""
    with _media_lock:
        count = db.delete_all_events()
        files = 0
        for folder in (config.SNAPSHOT_DIR, config.THUMB_DIR, config.CLIP_DIR):
            for path in folder.iterdir():
                if path.is_file() and not path.name.endswith(".part"):
                    path.unlink(missing_ok=True)
                    files += 1
    log.info("event log cleared: %d events, %d files deleted", count, files)
    return count


BOX_COLOR = (255, 0, 160)   # purple, in OpenCV's BGR order


def box_label(conf):
    """0.9 -> 'Person (90% confidence)'. The dashboard cards use the same text."""
    return f"Person ({conf * 100:.0f}% confidence)"


def draw_boxes(frame, boxes, label_time):
    """Return a copy of the frame with person boxes and a timestamp drawn on it."""
    img = frame.copy()
    img_w = img.shape[1]
    for x1, y1, x2, y2, _ in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, 2)

    # Labels go on after all the boxes so no box line crosses a label.
    placed = []   # label rectangles already drawn: (left, top, right, bottom)
    for x1, y1, x2, y2, conf in boxes:
        text = box_label(conf)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        w, h = tw + 8, th + 8
        # Solid label just above the box, kept inside the top and right edges
        left = max(min(x1, img_w - w), 0)
        top = max(y1 - h, 0)
        # Two people side by side: move this label down until it no longer
        # covers a label we already drew
        while any(left < r and left + w > l and top < b and top + h > t
                  for l, t, r, b in placed):
            top += h
        placed.append((left, top, left + w, top + h))
        cv2.rectangle(img, (left, top), (left + w, top + h), BOX_COLOR, -1)
        cv2.putText(img, text, (left + 4, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, label_time, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def make_thumbnail(img):
    h, w = img.shape[:2]
    new_h = round(h * config.THUMB_WIDTH / w)
    return cv2.resize(img, (config.THUMB_WIDTH, new_h), interpolation=cv2.INTER_AREA)


# ---- event worker ----

class EventManager(threading.Thread):
    def __init__(self, stop_event, camera=None):
        super().__init__(name="events", daemon=True)
        self.stop_event = stop_event
        self.camera = camera      # source of the clip frames (None = no clips)
        self._queue = queue.Queue(maxsize=5)
        self.telegram = None      # set by main.py when the bot is enabled
        for d in (config.SNAPSHOT_DIR, config.THUMB_DIR, config.CLIP_DIR):
            d.mkdir(parents=True, exist_ok=True)
        db.init_db()

    def on_event(self, frame, boxes):
        """Called from the detector thread. Never blocks."""
        when = datetime.now()
        clip = self._new_clip(when)
        try:
            # The camera replaces frames instead of modifying them, so no copy is needed
            self._queue.put_nowait((when, frame, boxes, clip))
        except queue.Full:
            log.warning("event queue full, dropping event")
            return
        if clip:
            clip.start()          # recording starts before the Telegram alert is sent

    def _new_clip(self, when):
        """Clip recorder for this event, or None if clips are off or the disk is low."""
        if self.camera is None:
            return None
        if not clips_allowed():
            log.warning("less than %.0f GB free, no clip for this event",
                        config.MIN_FREE_FOR_CLIPS / 1024**3)
            return None
        return ClipRecorder(self.camera, when, self.stop_event, on_ready=self.clip_ready)

    def run(self):
        self.cleanup()
        while not self.stop_event.is_set():
            try:
                when, frame, boxes, clip = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            saved = None
            try:
                with _media_lock:
                    saved = self._save_event(when, frame, boxes)
            except Exception:
                log.exception("event handling failed")
            finally:
                del frame          # free the raw frame right away
                if clip:           # the clip needs the row id (None: drop the clip)
                    clip.set_event_id(saved[0] if saved else None)
            if saved:
                self._send_alert(when, *saved)
            try:
                self.cleanup()
            except Exception:
                log.exception("media cleanup failed")
        log.info("events stopped")

    def _save_event(self, when, frame, boxes):
        ts = when.isoformat(timespec="seconds")
        conf = max(b[4] for b in boxes)
        snapshot = thumbnail = None

        free = free_bytes()
        if free < config.MIN_FREE_FOR_MEDIA:
            log.warning("only %.0f MB free, not saving any media", free / 1024**2)
        else:
            if free < config.MIN_FREE_FOR_CLIPS:
                log.warning("only %.1f GB free, clips are disabled", free / 1024**3)
            name = media_path(config.SNAPSHOT_DIR, when, ".jpg").name
            img = draw_boxes(frame, boxes, when.strftime("%Y-%m-%d %H:%M:%S"))
            quality = [cv2.IMWRITE_JPEG_QUALITY, config.SNAPSHOT_QUALITY]
            if cv2.imwrite(str(config.SNAPSHOT_DIR / name), img, quality):
                snapshot = f"snapshots/{name}"
            if cv2.imwrite(str(config.THUMB_DIR / name), make_thumbnail(img), quality):
                thumbnail = f"thumbs/{name}"

        event_id = db.insert_event(ts, conf, snapshot, thumbnail)
        log.info("event %d saved: conf=%.2f snapshot=%s", event_id, conf, snapshot)
        return event_id, conf, snapshot

    def _send_alert(self, when, event_id, conf, snapshot):
        """Telegram alert for a saved event. Errors are logged, never raised."""
        if self.telegram is None:
            return
        caption = f"🚨 Person detected · {when:%H:%M:%S} · {conf * 100:.0f}%"
        try:
            if snapshot:
                photo = (config.MEDIA_DIR / snapshot).read_bytes()
                self.telegram.send_photo(photo, caption=caption)
            else:
                self.telegram.send_message(caption + "\n(no photo: disk almost full)")
            log.info("event %d: Telegram alert sent", event_id)
        except Exception as e:
            from telegram_bot import safe_error   # here, not at the top: avoids a circular import
            log.warning("event %d: Telegram alert failed (%s), event kept",
                        event_id, safe_error(e))

    def clip_ready(self, event_id, clip, when, seconds):
        """Called from the clip thread once the MP4 is saved: store it, then send it."""
        path = config.MEDIA_DIR / clip
        if not db.set_clip(event_id, clip):
            log.info("event %d was deleted (log cleared), dropping its clip", event_id)
            path.unlink(missing_ok=True)
            return
        if self.telegram is None:
            return
        if path.stat().st_size > config.TELEGRAM_VIDEO_MAX_BYTES:
            log.warning("event %d: clip too big for Telegram, not sent", event_id)
            return
        try:
            self.telegram.send_video(path.read_bytes(), round(seconds),
                                     caption=f"🎥 Clip · {when:%H:%M:%S}")
            log.info("event %d: Telegram clip sent", event_id)
        except Exception as e:
            from telegram_bot import safe_error
            log.warning("event %d: Telegram clip failed (%s), clip kept",
                        event_id, safe_error(e))

    def cleanup(self):
        """Delete the oldest events (files + DB row) while media/ is above MEDIA_MAX_BYTES."""
        with _media_lock:
            self._cleanup()

    def _cleanup(self):
        total = media_bytes()
        if total <= config.MEDIA_MAX_BYTES:
            return
        log.warning("media is %.2f GB, deleting the oldest events", total / 1024**3)
        removed = 0
        while total > config.MEDIA_MAX_BYTES:
            oldest = db.oldest_events(limit=20)
            if not oldest:
                break
            for ev in oldest:
                for rel in (ev["snapshot"], ev["thumbnail"], ev["clip"]):
                    if rel:
                        path = config.MEDIA_DIR / rel
                        try:
                            total -= path.stat().st_size
                            path.unlink()
                        except FileNotFoundError:
                            pass
                db.delete_event(ev["id"])
                removed += 1
                if total <= config.MEDIA_MAX_BYTES:
                    break
        log.info("cleanup removed %d events, media is now %.2f GB", removed, total / 1024**3)
