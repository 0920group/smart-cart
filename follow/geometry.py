"""2D pose primitives and the frame transforms the control stack is built on.

Two frames matter throughout the follow pipeline, and nothing downstream
should ever be unsure which one a pair of numbers is in:

- **WORLD frame** (a.k.a. the odometry frame): fixed for the duration of a
  run. Origin and zero heading are wherever the OdometryProvider was zeroed
  -- typically wherever/however the robot was facing at start-up.
  `RobotPose` is expressed here, and so are stored breadcrumbs. That is the
  whole point of a world frame: a point recorded in it stays correct as the
  robot moves, which is impossible in a frame that itself moves.

- **BODY frame** (a.k.a. the robot frame): centred on the robot, +x forward,
  +y left, translating and rotating with it every tick. Steering geometry
  (heading error, range to goal) is only meaningful here, because "turn
  left" means relative to where the robot is facing *right now*, not where
  it was facing when a waypoint was laid.

A `RobotPose` is the bridge between them: `body_to_world` / `world_to_body`
are the only two functions in this codebase allowed to cross that bridge, so
a frame conversion is always a visible, named call -- never an implicit
assumption baked into arithmetic elsewhere.

This module is a leaf: pure coordinate-frame arithmetic, no ROS, no sensor,
no follow-specific types. It is safe to unit test, and safe to import from
anywhere in the package, without pulling in anything else.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose2D:
    """A bare 2D pose: x, y in metres, yaw in radians (CCW-positive, 0 = +x).

    Frame-agnostic by itself -- it takes on a frame's meaning only through
    how it's used. `RobotPose` is the one that actually commits to a frame.
    """

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class RobotPose:
    """The robot's pose in the WORLD frame at `timestamp`.

    x/y follow the world frame's own axes (see module docstring); yaw is
    radians, CCW-positive, 0 meaning "facing the world frame's +x axis". A
    positive commanded angular_z increases yaw -- turning left is a CCW
    turn, matching control.FollowController's existing sign convention
    (target on the left -> positive angular_z -> left turn -> yaw grows).
    """

    x: float
    y: float
    yaw: float
    timestamp: float

    def as_pose2d(self) -> Pose2D:
        return Pose2D(self.x, self.y, self.yaw)


@dataclass(frozen=True)
class CameraIntrinsics:
    """方位角需要的彩色相機內參：水平焦距與水平主點，單位都是像素。

    只放這兩個值是刻意的：從 bbox 求水平方位角用不到 fy/ppy，多帶的欄位
    會讓呼叫端以為這裡能做完整的反投影。來源是錄影檔或相機自己回報的
    內參，不是設定檔——同一套程式換一台相機，這兩個數字就不一樣。
    """

    fx: float
    ppx: float


@dataclass(frozen=True)
class TargetObservation:
    """One sighting of the target in the BODY frame, at `timestamp`.

    x/y/bearing follow control.bearing_from_bbox's convention: +x forward,
    +y left, bearing in radians positive to the left. Deliberately not tied
    to Person or Config -- building one from a detection is
    control.observe_target's job; this is just the geometric value it
    produces, and the shape the controller and the diagnostics framework
    both consume.
    """

    x: float
    y: float
    distance: float
    bearing: float
    timestamp: float


@dataclass(frozen=True)
class CameraExtrinsics:
    """相機相對車體（base_footprint）的安裝方式，用來把深度換成地面上的距離與方位角。

    - pitch_deg：相機往上仰的角度，度，往上為正
    - height_m：光心離地高度，只用來記錄與檢查合理性，換算不需要它
    - forward_m：光心在 base_footprint 原點前方的距離
    - lateral_m：光心在 base_footprint 原點左方的距離（往左為正）
    - yaw_deg：鏡頭水平偏航，度。從上往下看鏡頭往左轉（逆時針）為正（REP-103），
      機器人座標的方位角 = 相機座標的方位角 + yaw

    五個都是 0 時 `is_identity` 為真，呼叫端應該走舊的路徑（深度 Z 直接當距離、
    方位角由 bbox 算），這樣輸出和加入外參之前逐位元相同。
    """

    pitch_deg: float = 0.0
    height_m: float = 0.0
    forward_m: float = 0.0
    lateral_m: float = 0.0
    yaw_deg: float = 0.0

    @property
    def is_identity(self) -> bool:
        return (self.pitch_deg == 0.0 and self.height_m == 0.0
                and self.forward_m == 0.0 and self.lateral_m == 0.0 and self.yaw_deg == 0.0)

    @classmethod
    def from_config(cls, config) -> "CameraExtrinsics":
        return cls(pitch_deg=config.camera_pitch_deg, height_m=config.camera_height_m,
                   forward_m=config.camera_forward_m, lateral_m=config.camera_lateral_m,
                   yaw_deg=config.camera_yaw_deg)


def camera_point_to_body(
    u: float, v: float, z: float, fx: float, fy: float, ppx: float, ppy: float,
    extrinsics: CameraExtrinsics,
) -> tuple[float, float]:
    """深度圖上的一點 (u, v, Z) → BODY 座標 (x 向前, y 向左)，公尺。

    1. 反投影到相機座標：X = (u-ppx)·Z/fx（右為正），Y = (v-ppy)·Z/fy（下為正），Z 沿光軸。
    2. 相機往上仰 θ，轉成水平座標：fwd = Z·cosθ + Y·sinθ、left = −X
       （up = Z·sinθ − Y·cosθ 用不到：跟隨只需要地面上的位置）。
    3. 鏡頭偏航 ψ（左轉為正）：(fwd, left) 逆時針轉 ψ，方位角因此加上 ψ。
    4. 平移到車體原點：x = fwd + forward_m、y = left + lateral_m。
    """
    x_cam = (u - ppx) * z / fx
    y_cam = (v - ppy) * z / fy
    th = math.radians(extrinsics.pitch_deg)
    fwd = z * math.cos(th) + y_cam * math.sin(th)
    left = -x_cam
    if extrinsics.yaw_deg != 0.0:
        psi = math.radians(extrinsics.yaw_deg)
        c, s = math.cos(psi), math.sin(psi)
        fwd, left = c * fwd - s * left, s * fwd + c * left
    return fwd + extrinsics.forward_m, left + extrinsics.lateral_m


def wrap_angle(theta: float) -> float:
    """Wrap an angle to [-pi, pi). Python's `%` keeps the divisor's sign, so
    this is exact for any finite input, not just small excursions."""
    return (theta + math.pi) % (2 * math.pi) - math.pi


def body_to_world(pose: RobotPose, x: float, y: float) -> tuple[float, float]:
    """Project a BODY-frame point into the WORLD frame using `pose`.

    Standard SE(2) composition: rotate the body-frame offset by the robot's
    yaw, then translate by its world position. This is the only place a
    fresh target observation is allowed to leave the body frame -- do it
    here, once, rather than re-deriving the rotation inline wherever a
    breadcrumb gets stored.
    """
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return pose.x + c * x - s * y, pose.y + s * x + c * y


def world_to_body(pose: RobotPose, x: float, y: float) -> tuple[float, float]:
    """Project a WORLD-frame point into the robot's CURRENT body frame.

    The inverse of `body_to_world`. This is what makes stored breadcrumbs
    immune to robot motion: a waypoint laid three ticks ago, before the
    robot turned, is re-derived relative to *this* tick's heading rather
    than trusted as still being "10 degrees left" just because it was then.
    """
    dx, dy = x - pose.x, y - pose.y
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return c * dx + s * dy, -s * dx + c * dy


__all__ = [
    "CameraExtrinsics",
    "CameraIntrinsics",
    "camera_point_to_body",
    "Pose2D",
    "RobotPose",
    "TargetObservation",
    "wrap_angle",
    "body_to_world",
    "world_to_body",
]
