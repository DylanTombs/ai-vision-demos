"""Tests for the camera-free logic: gesture triggers, line-crossing counts and the FPS meter."""
import numpy as np
import pytest

from gesture_actions import GestureTrigger
from overlay import FpsMeter, draw_hud
from zones import LineCounter


# --- gesture triggers -------------------------------------------------------------------------------

def feed(trigger, frames):
    """frames: [(time, gesture)] -> list of fired actions."""
    fired = []
    for t, g in frames:
        action = trigger.update(g, t)
        if action:
            fired.append(action)
    return fired


def test_trigger_fires_once_gesture_is_held_long_enough():
    trig = GestureTrigger({"Victory": "screenshot"}, hold=0.5, cooldown=2.0)
    assert feed(trig, [(0.0, "Victory"), (0.3, "Victory"), (0.6, "Victory"), (0.7, "Victory")]) == ["screenshot"]


def test_trigger_ignores_flicker():
    trig = GestureTrigger({"Victory": "screenshot"}, hold=0.5, cooldown=2.0)
    assert feed(trig, [(0.0, "Victory"), (0.3, None), (0.4, "Victory"), (0.8, "Victory")]) == []


def test_trigger_respects_cooldown():
    trig = GestureTrigger({"Victory": "screenshot"}, hold=0.2, cooldown=2.0)
    frames = [(t / 10, "Victory") for t in range(0, 30)]  # held for 3 s
    assert feed(trig, frames) == ["screenshot", "screenshot"]  # at ~0.2 s and again after 2 s cooldown


def test_trigger_ignores_unmapped_gestures():
    trig = GestureTrigger({"Victory": "screenshot"}, hold=0.1, cooldown=1.0)
    assert feed(trig, [(0.0, "Closed_Fist"), (0.5, "Closed_Fist")]) == []


def test_trigger_progress_reports_hold_fraction():
    trig = GestureTrigger({"Thumb_Up": "record"}, hold=1.0, cooldown=1.0)
    trig.update("Thumb_Up", 0.0)
    trig.update("Thumb_Up", 0.5)
    assert trig.progress(0.5) == pytest.approx(0.5)
    assert trig.pending == "Thumb_Up"


def test_trigger_rejects_bad_settings():
    with pytest.raises(ValueError):
        GestureTrigger({}, hold=-1, cooldown=1)


# --- line crossing ----------------------------------------------------------------------------------

def test_counter_counts_a_crossing_each_way():
    c = LineCounter(x=100)
    c.update({1: (90, 50)})
    c.update({1: (110, 50)})
    c.update({2: (120, 50)})
    c.update({2: (80, 50)})
    assert (c.forward, c.backward) == (1, 1)


def test_counter_ignores_jitter_on_one_side_and_new_tracks():
    c = LineCounter(x=100)
    c.update({1: (90, 50)})
    c.update({1: (95, 50)})
    c.update({3: (130, 50)})
    assert (c.forward, c.backward) == (0, 0)


def test_counter_does_not_double_count_after_track_disappears():
    c = LineCounter(x=100)
    c.update({1: (90, 50)})
    c.update({1: (110, 50)})
    c.update({})
    c.update({1: (112, 50)})
    assert c.forward == 1


# --- overlay ----------------------------------------------------------------------------------------

def test_fps_meter_averages_recent_frames():
    m = FpsMeter(window=4)
    for t in (0.0, 0.1, 0.2, 0.3, 0.4):
        m.tick(t)
    assert m.fps == pytest.approx(10.0)


def test_fps_meter_starts_at_zero():
    assert FpsMeter().fps == 0.0


def test_draw_hud_returns_new_frame():
    frame = np.zeros((120, 320, 3), dtype=np.uint8)
    out = draw_hud(frame, ["DETECT", "30 fps"])
    assert out is not frame
    assert frame.sum() == 0 and out.sum() > 0
