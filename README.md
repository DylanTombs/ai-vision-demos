# AI vision demos

Live webcam demos to record for reels.

| Demo | What you see | Built on |
|---|---|---|
| Hand gestures | Dots and lines on your hands, gesture name above (Thumbs up, Peace, Fist…) | Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe) |
| YOLO detect | A box and label on everything in the room | [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) |
| YOLO pose | A skeleton over every person | Ultralytics YOLO |
| YOLO segment | Every object coloured in | Ultralytics YOLO |

## Setup (once)

```bash
./setup.sh
```

## Run in VS Code

1. Open this folder in VS Code (install the Python extension if asked).
2. Run and Debug (⇧⌘D) → pick a demo from the dropdown → ▶.
3. First time: macOS asks for camera access for VS Code. Allow it, then quit and reopen VS Code.
4. Press `q` in the demo window to quit.

VS Code runs them in a window. For recording, run fullscreen from the terminal:

```bash
uv run python hand_gestures/demo.py
uv run python yolo_live/demo.py --mode detect    # or pose / segment
```

Add `--camera 1` if it opens the wrong camera.

## Recording

- Cmd+Shift+5 → record selected portion, or QuickTime → File → New Screen Recording.
- Good light on your hands and face makes tracking steadier.

## Run YOLO on a video file

```bash
uv run python yolo_live/demo.py --mode detect --video ~/Movies/clip.mov    # or pose / segment
```

Plays a preview while it works (press `q` to stop early) and saves `clip_detect.mp4` in this folder.
Add `--no-preview` to just save, or `--out name.mp4` to pick the file name.

## Test without a webcam

```bash
uv run python hand_gestures/demo.py --image path/to/hand.jpg
```
