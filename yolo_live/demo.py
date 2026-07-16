"""Live YOLO on your webcam: boxes + labels, body skeletons, or coloured-in objects.

Run:  uv run python yolo_live/demo.py --mode detect|pose|segment [--camera 1] [--windowed]
Test: uv run python yolo_live/demo.py --mode detect --image some.jpg
Video: uv run python yolo_live/demo.py --mode detect --video clip.mp4  (saves clip_detect.mp4)
"""
import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import default_video_out, run_loop, run_video  # noqa: E402

MODELS_DIR = ROOT / "models"
# Nano models: fast enough for a live webcam on a Mac. Downloaded on first run.
MODELS = {
    "detect": "yolo11n.pt",
    "pose": "yolo11n-pose.pt",
    "segment": "yolo11n-seg.pt",
}
WINDOWS = {"detect": "YOLO detection", "pose": "YOLO pose", "segment": "YOLO segmentation"}
CONFIDENCE = 0.4
LINE_WIDTH = 4


def load_model(mode):
    try:
        return YOLO(str(MODELS_DIR / MODELS[mode]))
    except Exception as err:  # download or load failure
        sys.exit(f"Could not load {MODELS[mode]}: {err}\nCheck your internet connection for the first run.")


def annotate(model, frame):
    result = model.predict(frame, conf=CONFIDENCE, verbose=False)[0]
    return result.plot(line_width=LINE_WIDTH)


def run_image(model, path, out_path):
    bgr = cv2.imread(path)
    if bgr is None:
        sys.exit(f"Could not read image: {path}")
    cv2.imwrite(out_path, annotate(model, bgr))
    print(f"saved {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODELS, default="detect")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--windowed", action="store_true", help="don't go fullscreen")
    p.add_argument("--image", help="test on a still image instead of the webcam")
    p.add_argument("--video", help="run on a video file and save an annotated copy")
    p.add_argument("--no-preview", action="store_true", help="with --video: don't show it playing, just save")
    p.add_argument("--out", help="output file (default: yolo_annotated.jpg, or <video>_<mode>.mp4)")
    args = p.parse_args()
    model = load_model(args.mode)
    if args.image:
        run_image(model, args.image, args.out or "yolo_annotated.jpg")
    elif args.video:
        out = args.out or default_video_out(args.video, args.mode)
        run_video(args.video, WINDOWS[args.mode], lambda f: annotate(model, f), out, show=not args.no_preview)
    else:
        run_loop(args.camera, WINDOWS[args.mode], lambda f: annotate(model, f), not args.windowed)


if __name__ == "__main__":
    main()
