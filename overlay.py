"""Heads-up display drawn over every demo: mode, FPS, latency and status lines."""
from collections import deque

import cv2

FONT = cv2.FONT_HERSHEY_DUPLEX
PANEL_ALPHA = 0.55
PAD, LINE_H, SCALE = 14, 34, 0.8
TEXT = (255, 255, 255)
ACCENT = (255, 200, 0)  # BGR


class FpsMeter:
    """Frames per second over the last `window` frames."""

    def __init__(self, window=30):
        self._times = deque(maxlen=window + 1)

    def tick(self, now):
        self._times.append(now)

    @property
    def fps(self):
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0


def draw_hud(frame, lines, accent_first=True):
    """A new frame with a translucent panel in the top-left listing `lines`."""
    out = frame.copy()
    if not lines:
        return out
    width = max(cv2.getTextSize(line, FONT, SCALE, 1)[0][0] for line in lines) + 2 * PAD
    height = LINE_H * len(lines) + PAD
    panel = out.copy()
    cv2.rectangle(panel, (0, 0), (width, height), (0, 0, 0), -1)
    out = cv2.addWeighted(panel, PANEL_ALPHA, out, 1 - PANEL_ALPHA, 0)
    for i, line in enumerate(lines):
        colour = ACCENT if (i == 0 and accent_first) else TEXT
        cv2.putText(out, line, (PAD, PAD + LINE_H * i + 18), FONT, SCALE, colour, 1, cv2.LINE_AA)
    return out


def draw_progress_ring(frame, centre, fraction, radius=34):
    """A new frame with an arc showing how long a gesture has been held."""
    out = frame.copy()
    if fraction > 0:
        cv2.ellipse(out, centre, (radius, radius), -90, 0, int(360 * fraction), ACCENT, 6, cv2.LINE_AA)
    return out
