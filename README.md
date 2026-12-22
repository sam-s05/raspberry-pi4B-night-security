# Night Security | Raspberry Pi 4

I built a camera system that sends me a Telegram alert when someone walks into a room. I wanted to see **what happened before the alert**, so each recording starts five seconds before the detection and ends five seconds after it.

![Night Security dashboard with the live feed, arm button, system stats, and event log](docs/images/dashboard.png)

I built this for an ECE course. I used a Logitech C270 webcam and a Raspberry Pi 4 with **2 GB of RAM**. On that setup, the app used about **430 MB of RAM** and ran person detection at **5 frames per second**.

## How it works

1. I arm the system from a Flask dashboard or by sending `/arm` to my Telegram bot. The dashboard shows the live feed with bounding boxes, detection speed, CPU temperature, and free disk space.
2. YOLO11n looks for people locally on the Pi. I set a 50% confidence threshold and require five consecutive detections before triggering an alert. A 30-second cooldown limits repeat alerts.
3. The Pi saves a snapshot and thumbnail, logs the event in SQLite, and sends me the photo. FFmpeg encodes the 10-second clip in the background. I can play it from the event log or watch it in Telegram.

<p align="center">
  <img src="docs/images/detection.png" width="560" alt="YOLO11n detecting a person with 89% confidence">
</p>

| Telegram alert | Bot commands | My hardware |
|:---:|:---:|:---:|
| <img src="docs/images/telegram-alert.png" width="210" alt="Photo alert and video clip in Telegram"> | <img src="docs/images/telegram-commands.png" width="210" alt="System status and live snapshot from the bot"> | <img src="docs/images/hardware.png" width="270" alt="My Raspberry Pi 4 and Logitech C270 webcam"> |

<details>
<summary>How I connected the camera, Pi, laptop, and phone</summary>

![USB camera connected to the Pi, Ethernet to the laptop, and a Wi-Fi hotspot for Telegram](docs/images/connections.png)

</details>

## What I learned

The biggest challenge was keeping the video feed responsive while the Pi was busy running inference and encoding clips. Three choices helped.

- **Skip old frames.** I exported YOLO11n to NCNN at 320 pixels and ran it on the newest frame available. That keeps a slow inference from building up a queue.
- **Keep a short history in memory.** I stored five seconds of compressed JPEGs in a ring buffer. That gave me the lead-up to each event without continuously writing video to the SD card.
- **Keep detection independent of Wi-Fi.** I used Ethernet for the dashboard and Wi-Fi for Telegram. If Wi-Fi dropped, I could still view the stream and review events locally.

I tested this in a lit room. The webcam has no infrared capability, and the dashboard has no login, so I only use it on a trusted local network.

<details>
<summary><strong>Run it on a Raspberry Pi</strong></summary>

I used 64-bit Raspberry Pi OS, Python 3.13, and a 32 GB SD card. With a USB webcam connected, run these commands on the Pi.

```bash
sudo apt update
sudo apt install -y git python3-venv ffmpeg
git clone https://github.com/sam-s05/raspberry-pi-night-security.git ~/night_security
cd ~/night_security
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Ultralytics also installs the GUI build. Keep only headless OpenCV.
pip uninstall -y opencv-python opencv-python-headless
pip install --no-deps opencv-python-headless==5.1.0.95
pip cache purge
yolo export model=yolo11n.pt format=ncnn imgsz=320
python main.py
```

Open `http://<pi-hostname>.local:5000` on the same network. The first launch starts disarmed. Arm the system, walk into view, and open the newest event after the clip finishes encoding.

### Optional Telegram alerts

Create a bot with [BotFather](https://t.me/BotFather). Add these values to a local `.env` file in the project folder and restart the app.

```dotenv
TELEGRAM_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

The bot accepts `/arm`, `/disarm`, `/snap`, and `/status` from the configured chat only.

### Start on boot

Stop the manual run with Ctrl+C first. These commands install the service for the current Pi user.

```bash
sed "s|@USER@|$(whoami)|g; s|@HOME@|$HOME|g" systemd/night-security.service | sudo tee /etc/systemd/system/night-security.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now night-security
```

### Offline tests

I used synthetic frames and temporary folders to check event storage, disk limits, and MP4 encoding without a camera or Telegram account.

```bash
.venv/bin/python scripts/test_events.py
.venv/bin/python scripts/test_clips.py
```

</details>
