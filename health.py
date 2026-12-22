"""Frame rate and Raspberry Pi health metrics."""
import subprocess
import time

import psutil

_process = psutil.Process()


def rss_mb():
    """Resident memory of this process in MB."""
    return _process.memory_info().rss / (1024 * 1024)


def _vcgencmd(*args):
    try:
        out = subprocess.run(["vcgencmd", *args], capture_output=True,
                             text=True, timeout=2)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_temp_c():
    """CPU temperature in degrees C, e.g. 52.1 (output: temp=52.1'C)."""
    out = _vcgencmd("measure_temp")
    try:
        return float(out.split("=")[1].split("'")[0])
    except (AttributeError, IndexError, ValueError):
        return None


def throttled():
    """Raw throttle flags, e.g. '0x0' means no under-voltage or throttling."""
    out = _vcgencmd("get_throttled")
    try:
        return out.split("=")[1]
    except (AttributeError, IndexError):
        return None


def recent_fps(timestamps, stale_after):
    """Return zero if the stream has stalled or just started."""
    times = list(timestamps)
    if len(times) < 2 or time.time() - times[-1] > stale_after:
        return 0.0
    elapsed = times[-1] - times[0]
    return (len(times) - 1) / elapsed if elapsed > 0 else 0.0
