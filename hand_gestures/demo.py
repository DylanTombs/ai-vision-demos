"""Live hand tracking + gesture names with Google's MediaPipe.

Run:  uv run python hand_gestures/demo.py [--camera 1] [--windowed]
Test: uv run python hand_gestures/demo.py --image path/to/hand.jpg
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import run_loop  # noqa: E402

MODEL = ROOT / "models" / "gesture_recognizer.task"
WINDOW = "Hand gestures"
LINE_COLOR = (255, 255, 0)   # BGR cyan
DOT_COLOR = (0, 255, 120)    # BGR bright green
TEXT_COLOR = (255, 255, 255)
LINE_PX, DOT_PX = 6, 11
FONT, FONT_SCALE = cv2.FONT_HERSHEY_DUPLEX, 1.8
CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS

# Model's raw names -> what shows on screen
LABELS = {
    "Thumb_Up": "Thumbs up",
    "Thumb_Down": "Thumbs down",
    "Victory": "Peace",
    "Open_Palm": "Open palm",
    "Closed_Fist": "Fist",
    "Pointing_Up": "Pointing up",
    "ILoveYou": "I love you",
}


def build_recognizer(running_mode):
    if not MODEL.exists():
        sys.exit(f"Missing model file: {MODEL}\nRun ./setup.sh to download it.")
    options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=running_mode,
        num_hands=2,
    )
    return vision.GestureRecognizer.create_from_options(options)


def to_mp_image(bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def gesture_label(gestures):
    """Friendly label for a hand's top gesture, or None."""
    if not gestures or gestures[0].category_name == "None":
        return None
    return LABELS.get(gestures[0].category_name, gestures[0].category_name)


def draw_label(img, text, pts):
    w = img.shape[1]
    (tw, _), _ = cv2.getTextSize(text, FONT, FONT_SCALE, 3)
    x = max(10, min(w - tw - 10, min(p[0] for p in pts)))
    y = max(60, min(p[1] for p in pts) - 30)
    cv2.putText(img, text, (x, y), FONT, FONT_SCALE, (0, 0, 0), 9, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, FONT_SCALE, TEXT_COLOR, 3, cv2.LINE_AA)


def draw_hands(frame, result):
    """Return a new frame with landmarks and gesture labels drawn."""
    out = frame.copy()
    h, w = out.shape[:2]
    for i, hand in enumerate(result.hand_landmarks):
        pts = [(int(p.x * w), int(p.y * h)) for p in hand]
        for c in CONNECTIONS:
            cv2.line(out, pts[c.start], pts[c.end], LINE_COLOR, LINE_PX, cv2.LINE_AA)
        for p in pts:
            cv2.circle(out, p, DOT_PX, DOT_COLOR, -1, cv2.LINE_AA)
        label = gesture_label(result.gestures[i] if i < len(result.gestures) else [])
        if label:
            draw_label(out, label, pts)
    return out


def run_image(path, out_path):
    bgr = cv2.imread(path)
    if bgr is None:
        sys.exit(f"Could not read image: {path}")
    with build_recognizer(vision.RunningMode.IMAGE) as rec:
        result = rec.recognize(to_mp_image(bgr))
    print(f"hands={len(result.hand_landmarks)} gestures={[gesture_label(g) for g in result.gestures]}")
    cv2.imwrite(out_path, draw_hands(bgr, result))
    print(f"saved {out_path}")


def run_camera(index, fullscreen):
    start = time.monotonic()
    with build_recognizer(vision.RunningMode.VIDEO) as rec:
        def process(frame):
            ms = int((time.monotonic() - start) * 1000)
            return draw_hands(frame, rec.recognize_for_video(to_mp_image(frame), ms))
        run_loop(index, WINDOW, process, fullscreen)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--windowed", action="store_true", help="don't go fullscreen")
    p.add_argument("--image", help="test on a still image instead of the webcam")
    p.add_argument("--out", default="annotated.jpg")
    args = p.parse_args()
    if args.image:
        run_image(args.image, args.out)
    else:
        run_camera(args.camera, not args.windowed)


if __name__ == "__main__":
    main()
