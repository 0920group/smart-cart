"""A generic staleness tracker.

Shared by Ros2OdometryProvider (odometry freshness) and PersonFollowerNode
(command freshness) so "how stale is too stale" is answered the same way in
both places rather than two ad hoc age computations drifting apart. Pure
Python, no rclpy -- the two callers decide what "stale" means for them.
"""

from __future__ import annotations

import time
from typing import Optional


class Watchdog:
    """Tracks the time since the last `touch()`, against a fixed timeout."""

    def __init__(self, timeout_s: float):
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.timeout_s = timeout_s
        self._last: Optional[float] = None

    def touch(self, now: Optional[float] = None) -> None:
        self._last = time.monotonic() if now is None else now

    def age(self, now: Optional[float] = None) -> Optional[float]:
        """Seconds since the last touch, or None if never touched."""
        if self._last is None:
            return None
        now = time.monotonic() if now is None else now
        return now - self._last

    def is_stale(self, now: Optional[float] = None) -> bool:
        """True if never touched, or the last touch is older than timeout_s."""
        age = self.age(now)
        return age is None or age > self.timeout_s
