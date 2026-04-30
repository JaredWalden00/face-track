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
