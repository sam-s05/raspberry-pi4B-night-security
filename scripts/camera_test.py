"""open the C270 at 640x480 MJPG, save one frame, report capture fps."""
import time

import cv2

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
if not cap.isOpened():
    raise SystemExit("camera did not open")

# Let auto-exposure settle before the saved frame
for _ in range(30):
    cap.read()

ok, frame = cap.read()
if not ok:
    raise SystemExit("could not read a frame")
cv2.imwrite("test_frame.jpg", frame)

fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
fourcc_str = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
print(f"frame shape: {frame.shape}, fourcc: {fourcc_str}")

n, t0 = 60, time.time()
for _ in range(n):
    cap.read()
print(f"capture fps: {n / (time.time() - t0):.1f}")
cap.release()
