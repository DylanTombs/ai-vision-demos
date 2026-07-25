"""Tests for running a demo over a video file instead of the webcam."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from common import default_video_out, run_video

WIDTH, HEIGHT, FPS, FRAMES = 64, 48, 10, 5


@pytest.fixture
def sample_video(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    for i in range(FRAMES):
        writer.write(np.full((HEIGHT, WIDTH, 3), i * 40, dtype=np.uint8))
    writer.release()
    return path


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return frames, fps


def test_run_video_processes_every_frame_and_saves(sample_video, tmp_path):
    out = tmp_path / "out.mp4"
    seen = []

    def process(frame):
        seen.append(frame.shape)
        return cv2.rectangle(frame.copy(), (0, 0), (10, 10), (0, 0, 255), -1)

    run_video(sample_video, "test", process, out, show=False)

    assert len(seen) == FRAMES
    frames, fps = read_frames(out)
    assert len(frames) == FRAMES
    assert frames[0].shape == (HEIGHT, WIDTH, 3)
    assert fps == pytest.approx(FPS, abs=0.5)


def test_run_video_does_not_mirror(sample_video, tmp_path):
    out = tmp_path / "out.mp4"
    firsts = []
    run_video(sample_video, "test", lambda f: firsts.append(f) or f, out, show=False)
    original, _ = read_frames(sample_video)
    assert np.array_equal(firsts[0], original[0])


def test_run_video_missing_file_exits_clearly(tmp_path):
    with pytest.raises(SystemExit, match="Could not open video"):
        run_video(tmp_path / "nope.mp4", "test", lambda f: f, tmp_path / "o.mp4", show=False)


def test_default_video_out_names_after_input_and_mode():
    assert default_video_out(Path("/clips/dance.mov"), "pose") == Path("dance_pose.mp4")
