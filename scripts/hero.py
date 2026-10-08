"""Make docs/modes.jpg: detect, pose and segment side by side on Ultralytics' sample photo.

Run: uv run python scripts/hero.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import ultralytics

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from overlay import draw_hud  # noqa: E402
from yolo_live.demo import annotate, load_model  # noqa: E402

SAMPLE = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
OUT = ROOT / "docs" / "modes.jpg"
PANEL_W = 480
GAP = 8


def main():
    img = cv2.imread(str(SAMPLE))
    if img is None:
        sys.exit(f"Sample image missing at {SAMPLE}.")
    panels = []
    for mode in ("detect", "pose", "segment"):
        out = annotate(load_model(mode), img)
        scale = PANEL_W / out.shape[1]
        small = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        panels.append(draw_hud(small, [mode.upper()]))
    h = panels[0].shape[0]
    gap = np.full((h, GAP, 3), 255, dtype=np.uint8)
    row = np.hstack([p for pair in zip(panels, [gap] * len(panels)) for p in pair][:-1])
    OUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT), row, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
