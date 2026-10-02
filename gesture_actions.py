"""Turn a stream of per-frame gesture names into actions: hold a gesture to fire, then cool down.

Holding (rather than firing on the first frame) stops a passing hand shape from triggering anything.
"""

DEFAULT_ACTIONS = {
    "Victory": "screenshot",
    "Thumb_Up": "toggle_recording",
    "Open_Palm": "next_mode",
}
DEFAULT_HOLD = 0.6      # seconds a gesture must be held
DEFAULT_COOLDOWN = 1.5  # seconds before the same trigger can fire again


class GestureTrigger:
    def __init__(self, actions=None, hold=DEFAULT_HOLD, cooldown=DEFAULT_COOLDOWN):
        if hold < 0 or cooldown < 0:
            raise ValueError("hold and cooldown must be >= 0")
        self.actions = dict(DEFAULT_ACTIONS if actions is None else actions)
        self.hold, self.cooldown = hold, cooldown
        self.pending, self._since, self._ready_at = None, 0.0, 0.0

    def update(self, gesture, now):
        """Feed this frame's gesture (or None). Returns an action name when one fires, else None."""
        if gesture not in self.actions:
            self.pending = None
            return None
        if gesture != self.pending:
            self.pending, self._since = gesture, now
        if now - self._since >= self.hold and now >= self._ready_at:
            self._ready_at = now + self.cooldown
            self._since = now
            return self.actions[gesture]
        return None

    def progress(self, now):
        """0..1 of the way through the current hold, for drawing a progress ring."""
        if self.pending is None or self.hold == 0:
            return 0.0
        return min(1.0, (now - self._since) / self.hold)
