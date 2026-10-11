# AI vision studio

[![tests](https://github.com/DylanTombs/ai-vision-demos/actions/workflows/tests.yml/badge.svg)](https://github.com/DylanTombs/ai-vision-demos/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12-3776ab)
![MediaPipe](https://img.shields.io/badge/MediaPipe-hands-0097a7)
![YOLO11](https://img.shields.io/badge/YOLO11-detect%20%7C%20pose%20%7C%20segment-111f68)

Real-time computer vision on a laptop webcam. One window runs hand tracking, object detection, body pose,
segmentation and a people counter. You switch between them live, and **your hands are the remote**: hold a
peace sign to take a screenshot, a thumbs up to start recording, or an open palm to change mode.

![detect, pose and segment on the same frame](docs/modes.jpg)

## What's in it

| Mode | What you see | Model |
|---|---|---|
| `hands` | 21-point hand skeletons with the gesture named above (thumbs up, peace, fist…) | MediaPipe Gesture Recognizer |
| `detect` | A labelled box on every object in the room (80 COCO classes) | YOLO11n |
| `pose` | A 17-keypoint skeleton over every person | YOLO11n-pose |
| `segment` | Every object filled in pixel by pixel | YOLO11n-seg |
| `count` | People tracked across frames (ByteTrack IDs) and counted as they cross a line, each way | YOLO11n + tracker |

A HUD shows the mode, live FPS and per-frame latency, the line-crossing totals, and a ring that fills while you
hold a gesture.

## Quick start

```bash
./setup.sh                    # uv env + MediaPipe model (YOLO weights download on first use)
uv run python studio.py       # fullscreen; add --windowed or --camera 1
```

| Key | Gesture (hold ~0.6 s) | Does |
|---|---|---|
| `1`–`5` / `n` | ✋ open palm | change mode |
| `s` | ✌️ peace | screenshot → `captures/` |
| `r` | 👍 thumbs up | start / stop recording → `captures/` |
| `q` | | quit |

Gestures only fire once they have been held and then wait out a cooldown, so a hand passing through a pose
doesn't trigger anything (`gesture_actions.py`).

## How it fits together

```mermaid
flowchart LR
    cam[Webcam frame] --> hands[MediaPipe hands]
    hands --> trig[GestureTrigger<br/>hold + cooldown]
    trig -->|screenshot / record / next mode| studio
    cam --> mode{mode}
    mode -->|hands| draw[draw landmarks]
    mode -->|detect / pose / segment| yolo[YOLO11]
    mode -->|count| track[YOLO11 + ByteTrack] --> line[LineCounter]
    draw & yolo & line --> studio[Studio]
    studio --> hud[HUD: fps, latency, counts] --> screen[Window / recording]
```

The decision logic (`gesture_actions.py`, `zones.py`, `overlay.py`) has no camera or model in it, so it's
unit tested on its own.

## Benchmark

How many frames per second each YOLO11 size manages, on CPU and on the Apple GPU (M-series, MPS):

![YOLO11 FPS on CPU vs Apple GPU](docs/benchmark.png)

The Apple GPU runs YOLO11 about 2-3.5× faster than the CPU. Nano holds about 60 fps on the GPU, plenty
for a live webcam. GPU timings vary by roughly 20% between runs; CPU timings are steady. Full numbers are in
[docs/benchmark.md](docs/benchmark.md). Run it on your machine with:

```bash
uv run python bench.py --sizes n s m
```

## Single demos

```bash
uv run python hand_gestures/demo.py                       # just hands
uv run python yolo_live/demo.py --mode detect             # or pose / segment
uv run python yolo_live/demo.py --mode pose --video ~/Movies/clip.mov   # annotate a video file -> clip_pose.mp4
uv run python hand_gestures/demo.py --image path/to/hand.jpg            # a still image, no webcam
```

In VS Code: Run and Debug (⇧⌘D) → pick a demo → ▶. The first time, macOS asks for camera access. Allow it,
then restart VS Code.

## Tests

```bash
uv run pytest
```

## Credits

- Hand tracking and gestures: Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe) Gesture
  Recognizer (Apache 2.0).
- Detection, pose, segmentation and tracking: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
  (AGPL-3.0).
- The sample photo in `docs/modes.jpg` is Ultralytics' bundled `bus.jpg`.
