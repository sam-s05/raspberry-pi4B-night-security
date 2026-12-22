"""Offline test for clips.py: ring buffer -> ffmpeg -> browser-playable MP4.

Uses a fake camera (numbered test frames at 12 fps) and a temporary media
folder, so it never touches the real media/ and is safe to run while the app runs.

Usage (on the Pi, in ~/night_security):
    .venv/bin/python scripts/test_clips.py
"""
import atexit
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # import project modules

import clips   # noqa: E402
import config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

# On the SD card, not /tmp: /tmp is a small RAM disk and would trip the 2 GB check
tmp = Path(tempfile.mkdtemp(prefix="ns_clip_test_", dir=config.BASE_DIR))
atexit.register(shutil.rmtree, tmp, ignore_errors=True)   # also after a FAIL
config.MEDIA_DIR = tmp
config.CLIP_DIR = tmp / "clips"
config.CLIP_DIR.mkdir()
FPS = 12


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        sys.exit(1)


class FakeCamera:
    """recent() returns the last BUFFER_SECONDS of numbered JPEG frames, like camera.py."""

    def __init__(self):
        self._cache = {}

    def _jpeg(self, n):
        if n not in self._cache:
            img = np.full((480, 640, 3), 40, np.uint8)
            cv2.putText(img, f"frame {n}", (150, 260), cv2.FONT_HERSHEY_SIMPLEX, 2,
                        (255, 255, 255), 3)
            self._cache[n] = cv2.imencode(".jpg", img)[1].tobytes()
        return self._cache[n]

    def recent(self):
        now_n = int(time.time() * FPS)
        first_n = now_n - config.BUFFER_SECONDS * FPS + 1
        return [(n / FPS, self._jpeg(n)) for n in range(first_n, now_n + 1)]


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=codec_name,pix_fmt,width,height:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    return info["streams"][0], float(info["format"]["duration"])


# 1. merge_frames: overlapping copies give each frame once, in time order
pre = [(1.0, b"a"), (2.0, b"b"), (3.0, b"c")]
post = [(3.0, b"c"), (4.0, b"d"), (9.0, b"z")]
check("merge drops duplicates and frames outside the window",
      clips.merge_frames(pre, post, 1.5, 5.0) == [(2.0, b"b"), (3.0, b"c"), (4.0, b"d")])

# 2. Full clip: 5 s before + 5 s after, encoded and reported through on_ready
camera = FakeCamera()
ready = []
rec = clips.ClipRecorder(camera, datetime.now(), threading.Event(),
                         on_ready=lambda *args: ready.append(args))
rec.start()
rec.set_event_id(42)
print(f"recording... (~{config.CLIP_POST_S} s wait + encoding)")
rec.join(timeout=config.CLIP_POST_S + config.FFMPEG_TIMEOUT_S)
check("on_ready called once", len(ready) == 1)
event_id, clip, _, seconds = ready[0]
path = tmp / clip
check(f"clip saved as {clip} for event {event_id}", event_id == 42 and path.is_file())
check("no .part file left", not list(config.CLIP_DIR.glob("*.part")))
stream, duration = probe(path)
print("   ", stream, f"duration={duration:.2f}s", f"size={path.stat().st_size // 1024} KB")
check("H.264, yuv420p, 640x480", (stream["codec_name"], stream["pix_fmt"],
                                  stream["width"], stream["height"]) == ("h264", "yuv420p", 640, 480))
check(f"about 10 s long ({duration:.1f} s)", 9.0 <= duration <= 10.5)
check("faststart: moov atom before mdat", path.read_bytes().find(b"moov") < path.read_bytes().find(b"mdat"))

# 3. Disk below 2 GB at encode time: no clip, on_ready not called
ready.clear()
with mock.patch("clips.shutil.disk_usage", return_value=mock.Mock(free=1024**3)):
    config.CLIP_POST_S = 1
    rec = clips.ClipRecorder(camera, datetime.now(), threading.Event(),
                             on_ready=lambda *args: ready.append(args))
    rec.start()
    rec.set_event_id(43)
    rec.join(timeout=30)
check("no clip when the disk is low", not ready and len(list(config.CLIP_DIR.iterdir())) == 1)

# 4. Event row never saved: the clip is dropped
rec = clips.ClipRecorder(camera, datetime.now(), threading.Event(),
                         on_ready=lambda *args: ready.append(args))
rec.start()
rec.set_event_id(None)
rec.join(timeout=30)
check("no clip when the event was not saved", not ready)

print("all tests passed")
