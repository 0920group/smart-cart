"""Robot pose sources: the backend behind RobotPose.

Mirrors follow.depth's DepthProvider pattern -- one abstract interface,
swappable implementations, nothing downstream (FollowController,
FollowPipeline) knows or cares which one is live. The wheel-odometry backend
used on the car is follow.ros2.provider.Ros2OdometryProvider; only the two
backends this package needs to stay self-contained (no camera, no robot) are
implemented here.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Optional

from .geometry import RobotPose, wrap_angle


class OdometryProvider(ABC):
    """Robot pose in the WORLD frame. See follow.geometry for frame meaning.

    The controller depends only on this interface, never on a concrete
    backend -- nothing in follow.control imports pyrealsense2, a wheel
    encoder driver, or a SLAM library, and none of that should ever be
    necessary for it to consume a pose.
    """

    @abstractmethod
    def get_pose(self, now: float) -> RobotPose:
        """Best current estimate of the robot's pose in the world frame."""


class StaticOdometryProvider(OdometryProvider):
    """Fixed pose: the robot never moves.

    This reproduces the pre-odometry assumption exactly -- robot frame ==
    world frame, every tick -- and is FollowPipeline's default when no
    odometry source is configured: a stationary rig, a bench test, or any
    caller that hasn't wired up real localisation yet. It is not a
    simulator; it does not react to commanded velocity.
    """

    def __init__(self, pose: Optional[RobotPose] = None):
        self._pose = pose or RobotPose(0.0, 0.0, 0.0, 0.0)

    def get_pose(self, now: float) -> RobotPose:
        # x/y/yaw are frozen, but the timestamp still advances so a staleness
        # check elsewhere sees a live pose, not one stuck in the past.
        return RobotPose(self._pose.x, self._pose.y, self._pose.yaw, now)


class SimulatedOdometryProvider(OdometryProvider):
    """Dead-reckoning simulator: integrates a unicycle model from whatever
    velocity FollowPipeline last commanded.

    Stands in for wheel odometry in the demo and in tests that need to exercise
    real rotation -- it is
    closed-loop with the controller: FollowPipeline.step() calls
    `integrate()` with the command it just computed, so the *next* tick's
    `get_pose()` reflects that motion.

    This is deliberately simple forward-Euler integration -- adequate at the
    follow loop's tick rate for validating the frame-transform logic, but not
    a substitute for real wheel odometry; it
    accumulates drift exactly like real dead reckoning does, just without
    real-world noise.
    """

    def __init__(self, initial: Optional[RobotPose] = None):
        self._pose = initial or RobotPose(0.0, 0.0, 0.0, 0.0)

    def get_pose(self, now: float) -> RobotPose:
        return self._pose

    def integrate(self, now: float, linear_x: float, angular_z: float) -> RobotPose:
        """Advance the simulated pose by dt = now - last timestamp, using the
        velocity command just issued.

        Call this at most once per tick, with the command that was actually
        sent -- calling it with a different value than what FollowController
        produced (or skipping ticks) will desynchronise the simulated pose
        from the commands driving it, the same way it would on real hardware
        fed the wrong wheel ticks.
        """
        dt = now - self._pose.timestamp
        if dt <= 0:
            self._pose = RobotPose(self._pose.x, self._pose.y, self._pose.yaw, now)
            return self._pose
        yaw = self._pose.yaw
        x = self._pose.x + linear_x * math.cos(yaw) * dt
        y = self._pose.y + linear_x * math.sin(yaw) * dt
        new_yaw = wrap_angle(yaw + angular_z * dt)
        self._pose = RobotPose(x, y, new_yaw, now)
        return self._pose


__all__ = ["OdometryProvider", "StaticOdometryProvider", "SimulatedOdometryProvider"]
