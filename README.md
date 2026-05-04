# face-track

Desktop app that tracks a face in a video, estimates head pose, attaches a transparent PNG that follows and rotates with the head, and exports the result as a new video.

## Requirements

- Python **3.10 or newer** (use a version with a matching MediaPipe wheel — `pip install -r requirements.txt` will pick the right one)
- Windows / macOS / Linux

FFmpeg is bundled via `imageio-ffmpeg` — you do not need to install it separately.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## Run

```
python main.py
```

## Usage

1. Click **Browse** next to *Video* and pick an `.mp4` / `.mov` / `.avi`.
2. Click **Browse** next to *Overlay PNG* and pick a transparent PNG.
3. Drag the *Frame* slider to scrub through the video and confirm the overlay tracks the face.
4. Adjust *Scale*, *Offset X*, *Offset Y* sliders to position the overlay on the face.
5. Click **Export**, choose an output path, watch the progress bar.

The exported file preserves the source resolution, framerate, and audio track (if present).

## Run on your phone (same WiFi)

You can also drive face-track from an iPhone / Android browser without copying the video to your computer first.

1. Start the web server on your computer:
   ```
   python server.py
   ```
   It binds to `0.0.0.0:8000`.
2. Find your computer's LAN IP. On Windows, run `ipconfig` and look for the `IPv4 Address` under your active adapter (e.g. `192.168.1.42`).
3. The first time you start the server, Windows Firewall will prompt to allow Python — click **Allow access**.
4. On your phone (connected to the same WiFi), open Safari / Chrome and go to `http://<that-ip>:8000` (e.g. `http://192.168.1.42:8000`).
5. Tap **Video**, pick a clip from the Photos library; tap **Overlay PNG**, pick a transparent PNG; tweak Scale / Offset X / Y / Z; tap **Upload & Render**. The page polls progress and offers a Download link when it's done.

> Tip: the server is meant for your own LAN. Don't expose port 8000 to the public internet without putting it behind authentication.
