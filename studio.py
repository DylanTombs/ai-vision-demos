"""Vision studio: every demo in one window, switchable live, with gesture controls.

Run: uv run python studio.py [--camera 1] [--windowed]

Keys      1 hands  2 detect  3 pose  4 segment  5 people counter   n next mode
          s screenshot   r start/stop recording   q quit
Gestures  (hold ~0.6 s, any mode)  peace = screenshot   thumbs up = record on/off   open palm = next mode
Saved to captures/.
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import QUIT_KEY, open_camera  # noqa: E402
from gesture_actions import GestureTrigger  # noqa: E402
from hand_gestures.demo import build_recognizer, draw_hands, to_mp_image  # noqa: E402
from overlay import FpsMeter, draw_hud, draw_progress_ring  # noqa: E402
from yolo_live.demo import CONFIDENCE, LINE_WIDTH, load_model  # noqa: E402
from zones import LineCounter  # noqa: E402

WINDOW = "Vision studio"
MODES = ["hands", "detect", "pose", "segment", "count"]
CAPTURES = ROOT / "captures"
PERSON = 0
REC_FPS = 30.0
RED = (0, 0, 255)


class Studio:
    def __init__(self):
        self.mode = 0
        self.models = {}
        self.recognizer = build_recognizer(vision.RunningMode.VIDEO)
        self.trigger = GestureTrigger()
        self.counter = None
        self.writer = None
        self.fps = FpsMeter()
        self.start = time.monotonic()
        self.flash_until, self.flash_text = 0.0, ""

    def yolo(self, mode):
        key = "detect" if mode == "count" else mode
        if key not in self.models:
            self.models[key] = load_model(key)
        return self.models[key]

    def hands(self, frame, now):
        """Always run the hand model: it drives the gesture controls in every mode."""
        result = self.recognizer.recognize_for_video(to_mp_image(frame), int((now - self.start) * 1000))
        top = result.gestures[0][0].category_name if result.gestures and result.gestures[0] else None
        return result, top

    def annotate(self, frame, hand_result):
        name = MODES[self.mode]
        if name == "hands":
            return draw_hands(frame, hand_result)
        model = self.yolo(name)
        if name != "count":
            return model.predict(frame, conf=CONFIDENCE, verbose=False)[0].plot(line_width=LINE_WIDTH)
        result = model.track(frame, conf=CONFIDENCE, classes=[PERSON], persist=True, verbose=False)[0]
        if self.counter is None:
            self.counter = LineCounter(frame.shape[1] // 2)
        boxes = result.boxes
        positions = {}
        if boxes is not None and boxes.id is not None:
            for tid, (x1, y1, x2, y2) in zip(boxes.id.int().tolist(), boxes.xyxy.tolist()):
                positions[tid] = ((x1 + x2) / 2, (y1 + y2) / 2)
        self.counter.update(positions)
        out = result.plot(line_width=LINE_WIDTH)
        x = self.counter.x
        cv2.line(out, (x, 0), (x, out.shape[0]), (255, 200, 0), 3, cv2.LINE_AA)
        return out

    def act(self, action, frame):
        if action == "screenshot":
            path = self.capture_path("jpg")
            cv2.imwrite(str(path), frame)
            self.flash(f"saved {path.name}")
        elif action == "toggle_recording":
            self.toggle_recording(frame)
        elif action == "next_mode":
            self.set_mode((self.mode + 1) % len(MODES))

    def toggle_recording(self, frame):
        if self.writer:
            self.writer.release()
            self.writer = None
            self.flash("recording saved")
            return
        h, w = frame.shape[:2]
        path = self.capture_path("mp4")
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), REC_FPS, (w, h))
        self.flash("recording")

    def set_mode(self, index):
        self.mode = index
        self.counter = None
        self.flash(MODES[index].upper())

    def capture_path(self, ext):
        CAPTURES.mkdir(exist_ok=True)
        return CAPTURES / f"{MODES[self.mode]}_{datetime.now():%Y%m%d_%H%M%S}.{ext}"

    def flash(self, text):
        self.flash_text, self.flash_until = text, time.monotonic() + 1.5

    def hud(self, frame, latency_ms, now):
        lines = [MODES[self.mode].upper(), f"{self.fps.fps:4.1f} fps   {latency_ms:4.0f} ms"]
        if MODES[self.mode] == "count" and self.counter:
            lines.append(f"-> {self.counter.forward}   <- {self.counter.backward}")
        if now < self.flash_until:
            lines.append(self.flash_text)
        out = draw_hud(frame, lines)
        if self.writer:
            cv2.circle(out, (out.shape[1] - 40, 40), 14, RED, -1, cv2.LINE_AA)
        return draw_progress_ring(out, (out.shape[1] - 40, 100), self.trigger.progress(now))

    def step(self, raw):
        now = time.monotonic()
        hand_result, gesture = self.hands(raw, now)
        out = self.annotate(raw, hand_result)
        action = self.trigger.update(gesture, now)
        if action:
            self.act(action, out)
        if self.writer:
            self.writer.write(out)
        self.fps.tick(time.monotonic())
        return self.hud(out, (time.monotonic() - now) * 1000, now)

    def key(self, k, frame):
        if ord("1") <= k <= ord(str(len(MODES))):
            self.set_mode(k - ord("1"))
        elif k == ord("n"):
            self.act("next_mode", frame)
        elif k == ord("s"):
            self.act("screenshot", frame)
        elif k == ord("r"):
            self.toggle_recording(frame)

    def close(self):
        if self.writer:
            self.writer.release()
        self.recognizer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--windowed", action="store_true", help="don't go fullscreen")
    args = p.parse_args()
    cap = open_camera(args.camera)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    if not args.windowed:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    studio = Studio()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                sys.exit("Lost the camera feed.")
            shown = studio.step(cv2.flip(frame, 1))
            cv2.imshow(WINDOW, shown)
            k = cv2.waitKey(1) & 0xFF
            if k == QUIT_KEY:
                break
            studio.key(k, shown)
    finally:
        studio.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
