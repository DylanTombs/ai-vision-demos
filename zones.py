"""Count tracked objects crossing a vertical line, e.g. people walking past the camera."""


class LineCounter:
    """forward = crossed left -> right, backward = right -> left. Positions are (x, y) per track id."""

    def __init__(self, x):
        self.x = x
        self.forward = 0
        self.backward = 0
        self._side = {}

    def update(self, positions):
        """positions: {track_id: (x, y)} for this frame. Returns (forward, backward) totals."""
        for track_id, (x, _) in positions.items():
            side = x >= self.x
            last = self._side.get(track_id)
            if last is not None and side != last:
                if side:
                    self.forward += 1
                else:
                    self.backward += 1
            self._side = {**self._side, track_id: side}
        return self.forward, self.backward
