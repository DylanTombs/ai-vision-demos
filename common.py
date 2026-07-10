"""Shared webcam and video-file helpers for every demo."""
import sys
from pathlib import Path

import cv2

QUIT_KEY = ord("q")
VIDEO_CODEC = "mp4v"
FALLBACK_FPS = 30.0


def open_camera(index):
    """Open the webcam or exit with a clear reason."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(
            f"Could not open camera {index}.\n"
            "- Is another app using it? Try another index, e.g. --camera 1\n"
            "- macOS: System Settings > Privacy & Security > Camera, allow VS Code / your terminal, then restart it."
        )
    ok, _ = cap.read()
    if not ok:
        sys.exit(
            "Camera opened but returned no frames. This is usually missing camera permission.\n"
            "Allow VS Code / your terminal in System Settings > Privacy & Security > Camera, then restart it."
        )
    return cap


def run_loop(index, window, process_frame, fullscreen=True):
    """Read mirrored frames, pass each to process_frame, show the result until q is pressed."""
    cap = open_camera(index)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                sys.exit("Lost the camera feed.")
            cv2.imshow(window, process_frame(cv2.flip(frame, 1)))
            if cv2.waitKey(1) & 0xFF == QUIT_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def default_video_out(video_path, tag):
    """Output file for an annotated video: <input name>_<tag>.mp4 in the current folder."""
    return Path(f"{Path(video_path).stem}_{tag}.mp4")


def open_video(path):
    """Open a video file or exit with a clear reason."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Could not open video: {path}\nCheck the path, and that it's a normal video file (.mp4, .mov).")
    return cap


def run_video(path, window, process_frame, out_path, show=True):
    """Run process_frame over every frame of a video file and save the result.

    Frames are not mirrored (unlike the webcam). With show=True a preview window
    plays as it works; press q to stop early and keep what's done so far.
    """
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or FALLBACK_FPS
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out = process_frame(frame)
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*VIDEO_CODEC), fps, (w, h))
            writer.write(out)
            count += 1
            if show:
                cv2.imshow(window, out)
                if cv2.waitKey(1) & 0xFF == QUIT_KEY:
                    print("Stopped early.")
                    break
            elif count % 100 == 0:
                print(f"{count}/{total} frames")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    if count == 0:
        sys.exit(f"No frames could be read from {path}.")
    print(f"saved {out_path} ({count} frames)")
