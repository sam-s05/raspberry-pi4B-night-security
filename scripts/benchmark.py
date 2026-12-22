"""benchmark the NCNN yolo11n model (imgsz=320) for speed and RAM."""
import resource
import time

import cv2
from ultralytics import YOLO


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0


print(f"RSS before load: {rss_mb():.0f} MB")
model = YOLO("yolo11n_ncnn_model", task="detect")
frame = cv2.imread("test_frame.jpg")

# Warm-up
for _ in range(3):
    model.predict(frame, imgsz=320, classes=[0], conf=0.5, verbose=False)
print(f"RSS after load + warm-up: {rss_mb():.0f} MB")

n = 50
times = []
for _ in range(n):
    t0 = time.perf_counter()
    results = model.predict(frame, imgsz=320, classes=[0], conf=0.5, verbose=False)
    times.append(time.perf_counter() - t0)

times.sort()
avg = sum(times) / n
print(f"{n} runs: avg {avg * 1000:.0f} ms, median {times[n // 2] * 1000:.0f} ms, "
      f"p95 {times[int(n * 0.95)] * 1000:.0f} ms -> {1 / avg:.1f} FPS")
print(f"persons in test frame: {len(results[0].boxes)}")
print(f"RSS now: {rss_mb():.0f} MB, peak: "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
