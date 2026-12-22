"""Settings and thresholds. Secrets come from .env (which lives only on the Pi)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Optional Telegram credentials
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Files
STATE_FILE = BASE_DIR / "state.json"
LOG_FILE = BASE_DIR / "app.log"
MEDIA_DIR = BASE_DIR / "media"

# Camera (Logitech C270)
CAMERA_GLOB = "/dev/v4l/by-id/usb-*-video-index0"  # stable path, survives replugging
CAMERA_FALLBACK_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_STALL_S = 5          # no frame for this long -> reopen the camera
CAMERA_READ_TIMEOUT_MS = 2000

# Ring buffer of recent frames, stored as JPEG bytes to save RAM
BUFFER_SECONDS = 5
BUFFER_FPS = 15
JPEG_QUALITY = 80

# Detection
MODEL_PATH = BASE_DIR / "yolo11n_ncnn_model"   # NCNN export, never the .pt
IMGSZ = 320
CONF_THRESHOLD = 0.5
PERSON_CLASS = 0
# Cap detection speed: NCNN uses all 4 cores during an inference (~110 ms), so
# the pause between inferences leaves CPU for the camera and the dashboard.
DETECT_MAX_FPS = 5

# Trigger: armed AND person in N consecutive cycles AND cooldown since last event
TRIGGER_CYCLES = 5
COOLDOWN_S = 30

# Events and media (paths in the DB are relative to MEDIA_DIR)
DB_FILE = MEDIA_DIR / "events.db"
SNAPSHOT_DIR = MEDIA_DIR / "snapshots"
THUMB_DIR = MEDIA_DIR / "thumbs"
CLIP_DIR = MEDIA_DIR / "clips"
THUMB_WIDTH = 320
SNAPSHOT_QUALITY = 90

# Event clips (clips.py): built from the ring buffer, so CLIP_PRE_S <= BUFFER_SECONDS
CLIP_PRE_S = 5
CLIP_POST_S = 5
FFMPEG_TIMEOUT_S = 120
TELEGRAM_VIDEO_MAX_BYTES = 50 * 1024**2   # Telegram bot upload limit

# Disk safeguards (32 GB SD card)
MEDIA_MAX_BYTES = 5 * 1024**3        # above this, delete the oldest events' media
MIN_FREE_FOR_CLIPS = 2 * 1024**3     # below this, stop saving clips
MIN_FREE_FOR_MEDIA = 500 * 1024**2   # below this, stop saving any media

# Health safeguards
STATS_INTERVAL_S = 60
RAM_WARN_MB = 1200
HOT_TEMP_C = 80.0
HOT_SLEEP_S = 0.5           # pause between inferences while hot
TEMP_CHECK_INTERVAL_S = 10

# Dashboard (bind 0.0.0.0 so it is reachable over eth0 and wlan0)
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000
STREAM_FPS = 12
STREAM_JPEG_QUALITY = 70
