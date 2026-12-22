"""Thread-safe armed flag, persisted to state.json.

Single source of truth for the dashboard and Telegram. Starts disarmed if the
file is missing or unreadable. Written to disk only when the value changes.
"""
import json
import logging
import os
import threading

log = logging.getLogger(__name__)


class ArmedState:
    def __init__(self, path):
        self._path = path
        self._lock = threading.Lock()
        self._armed = self._load()

    def _load(self):
        try:
            with open(self._path) as f:
                return bool(json.load(f).get("armed", False))
        except FileNotFoundError:
            return False
        except (OSError, ValueError, AttributeError) as e:
            log.warning("could not read %s (%s), starting disarmed", self._path, e)
            return False

    def _save(self):
        # Write to a temp file then rename, so a crash never leaves a half-written file
        tmp = f"{self._path}.tmp"
        with open(tmp, "w") as f:
            json.dump({"armed": self._armed}, f)
        os.replace(tmp, self._path)

    @property
    def armed(self):
        with self._lock:
            return self._armed

    def set_armed(self, value):
        """Set the flag. Returns True if it changed, False if it already had
        that value (so callers only announce real changes)."""
        value = bool(value)
        with self._lock:
            if value == self._armed:
                return False
            self._armed = value
            try:
                self._save()
            except OSError:
                log.exception("could not save %s", self._path)
        log.info("system %s", "ARMED" if value else "DISARMED")
        return True
