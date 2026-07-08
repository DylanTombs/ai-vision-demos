#!/bin/bash
# One-time setup: Python env + the MediaPipe gesture model. YOLO models download on first run.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --python 3.12
mkdir -p models
if [ ! -f models/gesture_recognizer.task ]; then
  curl -fL -o models/gesture_recognizer.task \
    https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task
fi
echo "Ready. Open this folder in VS Code and pick a demo from Run and Debug."
