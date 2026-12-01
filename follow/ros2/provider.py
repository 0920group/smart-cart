"""Ros2OdometryProvider: the real hardware-backed OdometryProvider.

Sits beside StaticOdometryProvider and SimulatedOdometryProvider
(follow.odometry) as a third implementation of the same abstract interface --
FollowController and FollowPipeline never know which one is live. See
follow.odometry's module docstring for why that separation exists.

Thread safety matters here specifically: `update_from_msg` runs on whatever
thread rclpy delivers the `odom` subscription callback on, while `get_pose`
runs on the control-loop timer's thread. A lock around the shared pose is
cheaper and harder to get wrong than trying to prove the two never overlap.
"""

from __future__ import annotations

import threading
from typing import Optional

from ..geometry import RobotPose
from ..odometry import OdometryProvider
from .odometry_adapter import odometry_msg_to_xyz_yaw
from .watchdog import Watchdog


class Ros2OdometryProvider(OdometryProvider):
    def __init__(self, timeout_s: float = 0.5, initial: Optional[RobotPose] = None):
        pose0 = initial or RobotPose(0.0, 0.0, 0.0, 0.0)
        self._lock = threading.Lock()
        self._x, self._y, self._yaw = pose0.x, pose0.y, pose0.yaw
        # 只給 runner --cmd-log 記錄用；不參與任何決策。
        self._linear: Optional[float] = None
        self._angular: Optional[float] = None
        self._watchdog = Watchdog(timeout_s)

    def update_from_msg(self, msg, now: Optional[float] = None) -> None:
        """Feed one `odom` message in. Call this from the subscription callback."""
        x, y, yaw = odometry_msg_to_xyz_yaw(msg)
        linear = angular = None
        twist = getattr(getattr(msg, "twist", None), "twist", None)
        if twist is not None:
            try:
                linear, angular = float(twist.linear.x), float(twist.angular.z)
            except (AttributeError, TypeError, ValueError):
                linear = angular = None
        with self._lock:
            self._x, self._y, self._yaw = x, y, yaw
            self._linear, self._angular = linear, angular
            self._watchdog.touch(now)

    def get_pose(self, now: float) -> RobotPose:
        """Latest known pose, stamped with the caller's tick time -- not the
        message's own timestamp, matching StaticOdometryProvider's and
        SimulatedOdometryProvider's convention (see follow.odometry)."""
        with self._lock:
            return RobotPose(self._x, self._y, self._yaw, now)

    def is_stale(self, now: Optional[float] = None) -> bool:
        """True if no `odom` message has ever arrived, or the last one is
        older than the configured timeout."""
        with self._lock:
            return self._watchdog.is_stale(now)

    def age_s(self, now: Optional[float] = None) -> Optional[float]:
        with self._lock:
            return self._watchdog.age(now)

    def snapshot(self, now: Optional[float] = None) -> tuple:
        """(age_s, x, y, yaw, linear, angular)，給 --cmd-log 用；從未收到時 age_s 是 None。"""
        with self._lock:
            return (self._watchdog.age(now), self._x, self._y, self._yaw,
                    self._linear, self._angular)


__all__ = ["Ros2OdometryProvider"]
