"""
PERCLOS + rolling window: maintain a fixed-length deque of recent frame labels,
compute percentage of "closed" over the window, and expose is_drowsy() to reduce
false fatigue alerts from normal blinking.
"""

from collections import deque


class PERCLOSAggregator:
    """
    Maintains a rolling window of eye-state labels (0=open, 1=closed).
    PERCLOS = fraction of frames in the window that are "closed".
    Drowsy when perclos >= threshold.
    """

    def __init__(self, window_seconds: float = 5.0, fps: float = 20.0, perclos_threshold: float = 0.3):
        self.window_seconds = window_seconds
        self.fps = fps
        self.perclos_threshold = perclos_threshold
        self.maxlen = max(1, int(window_seconds * fps))
        self.deque: deque = deque(maxlen=self.maxlen)

    def update(self, closed: int):
        """Append one frame label: 0 = open, 1 = closed (or drowsy)."""
        self.deque.append(1 if closed else 0)

    def perclos(self) -> float:
        """Percentage of eye closure over the current window (0.0 to 1.0)."""
        if len(self.deque) == 0:
            return 0.0
        return sum(self.deque) / len(self.deque)

    def is_drowsy(self) -> bool:
        """True if PERCLOS >= threshold (sustained drowsiness)."""
        return self.perclos() >= self.perclos_threshold

    def reset(self):
        self.deque.clear()
