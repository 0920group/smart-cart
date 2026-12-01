"""P controller for person following (CONTROL_MODE "direct" or "breadcrumb").

The deployed mode is "direct": linear speed follows the distance to the person,
angular speed follows the person's bearing. The breadcrumb mode is kept for
comparison and is not used on the car (docs/follow/FLAGS.md, section 10).

Breadcrumbs are stored in the WORLD frame and re-projected into the robot's
CURRENT body frame on every tick via `follow.geometry.world_to_body`. This is
the fix for the drift the previous Wave A version of this module explicitly
warned about: a waypoint laid three ticks ago used to be trusted as still
being "1.2 m, 10 degrees left" forever, even after the robot turned -- so a
robot that rotated in place would steer at a target it was no longer facing.
Storing world-frame points and re-deriving the body-frame bearing/range from
the robot's live pose on every tick removes that assumption; see
follow.geometry for what "world frame" and "body frame" mean here, and
follow.odometry for where a RobotPose comes from.

On the car `RobotPose` comes from wheel odometry (/odom) through
follow.ros2.provider.Ros2OdometryProvider; follow.odometry only holds the
fixed-origin fallback and the dead-reckoning simulator used offline. Passing no
pose at all reproduces the non-odometry behaviour exactly: see
`FollowController.update`'s `robot_pose` parameter.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from typing import Optional

from .config import Config
from .diagnostics import ControlDiagnostics
from .geometry import (
    CameraIntrinsics,
    RobotPose,
    TargetObservation,
    body_to_world,
    world_to_body,
)
from .types import Command, Person


def bearing_from_bbox(
    person: Person, config: Config, intrinsics: Optional[CameraIntrinsics] = None
) -> float:
    """Horizontal angle to the person, radians, positive to the left.

    With intrinsics this is the exact pinhole answer, `-atan((u - ppx) / fx)`.
    Without them it falls back to interpolating linearly across a nominal
    horizontal FOV, which is what this function always used to do. That
    fallback is wrong twice over: it puts the optical centre at the middle of
    the frame (the D435's ppx is not), and it treats angle as linear in pixel
    offset (atan is not). Measured on this project's own recordings the two
    errors are worth about +0.8 degrees at the centre and up to +2.8 degrees
    at half the frame radius. The fallback is kept, byte-identical, for
    callers that have no intrinsics to give.
    """
    cx, _ = person.center
    if intrinsics is not None and intrinsics.fx:
        return -math.atan((cx - intrinsics.ppx) / intrinsics.fx)
    half_w = config.frame_width / 2.0
    if half_w <= 0:
        return 0.0
    normalized = (cx - half_w) / half_w  # -1 (left edge) .. +1 (right edge)
    half_fov = math.radians(config.horizontal_fov_deg) / 2.0
    return -normalized * half_fov


def target_point(
    person: Person, distance_m: float, config: Config,
    intrinsics: Optional[CameraIntrinsics] = None,
) -> tuple[float, float]:
    """Target position in the BODY frame: +x forward, +y left."""
    theta = bearing_from_bbox(person, config, intrinsics)
    return distance_m * math.cos(theta), distance_m * math.sin(theta)


def observe_target(
    person: Person, distance_m: float, config: Config, now: float,
    intrinsics: Optional[CameraIntrinsics] = None,
) -> TargetObservation:
    """Build a structured BODY-frame observation from one detection.

    The only place a Person/Config-flavoured detection is turned into the
    frame-agnostic TargetObservation the controller (and the diagnostics
    framework) actually consume -- see follow.geometry.TargetObservation.
    """
    bearing = bearing_from_bbox(person, config, intrinsics)
    x, y = target_point(person, distance_m, config, intrinsics)
    return TargetObservation(x=x, y=y, distance=distance_m, bearing=bearing, timestamp=now)


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


class BreadcrumbTrail:
    """Bounded store of WORLD-frame waypoints, spaced so near-duplicates are
    not stored.

    This class itself does not know about robot poses -- it is a generic,
    frame-agnostic container: push a point, find the nearest to a reference
    point, prune what's near a reference point. Committing its contents to a
    particular frame is the caller's decision (see FollowController.update,
    which pushes WORLD-frame points and queries relative to the robot's
    current world position).

    `nearest()` / `prune_reached()` are kept for backward compatibility: they
    are `nearest_to(0, 0)` / `prune_reached_from(0, 0)`, i.e. "treat the
    origin as the reference point" -- exactly the old behaviour, from back
    when every stored point was implicitly assumed to already be in the
    robot's own frame.
    """

    def __init__(self, config: Config):
        self.config = config
        self._points: deque[tuple[float, float]] = deque(maxlen=config.breadcrumb_max)

    def __len__(self) -> int:
        return len(self._points)

    @property
    def points(self) -> list[tuple[float, float]]:
        return list(self._points)

    def clear(self) -> None:
        self._points.clear()

    def push(self, point: tuple[float, float]) -> bool:
        if self._points:
            lx, ly = self._points[-1]
            if math.hypot(point[0] - lx, point[1] - ly) < self.config.breadcrumb_min_spacing_m:
                return False
        self._points.append((float(point[0]), float(point[1])))
        return True

    def nearest(self) -> Optional[tuple[float, float]]:
        return self.nearest_to(0.0, 0.0)

    def nearest_to(self, x: float, y: float) -> Optional[tuple[float, float]]:
        """Nearest stored point to an arbitrary reference point.

        Euclidean distance is rotation-invariant, so only a reference
        *position* is needed here -- a pose-aware caller still has to rotate
        the chosen point into its own frame afterwards (see world_to_body)
        before using it for steering.
        """
        if not self._points:
            return None
        return min(self._points, key=lambda p: math.hypot(p[0] - x, p[1] - y))

    def prune_reached(self) -> int:
        return self.prune_reached_from(0.0, 0.0)

    def prune(self, keep) -> int:
        """Drop every crumb for which keep(point) is False. Returns how many went."""
        before = len(self._points)
        kept = [p for p in self._points if keep(p)]
        self._points.clear()
        self._points.extend(kept)
        return before - len(self._points)

    def prune_reached_from(self, x: float, y: float) -> int:
        """Drop crumbs already within the reached radius of (x, y)."""
        before = len(self._points)
        kept = [
            p
            for p in self._points
            if math.hypot(p[0] - x, p[1] - y) > self.config.waypoint_reached_m
        ]
        self._points.clear()
        self._points.extend(kept)
        return before - len(self._points)


class FollowController:
    """P control with speed and acceleration limits.

    Linear speed always tracks the distance to the **person** (not to a
    breadcrumb): an earlier version measured it to the nearest crumb, and
    since a crumb is only dropped once the robot is within
    `waypoint_reached_m` of it, a robot holding `target_dist_m` behind the
    oldest crumb never reached it and stopped for good once real odometry
    moved it (it stalled after ~5 s).

    Steering depends on `config.control_mode`:
    - "direct": point at the person's current bearing.
    - "breadcrumb": point at the first crumb (oldest first) that is ahead of
      the robot (body x > 0) and farther than `lookahead_m`; crumbs within
      `waypoint_reached_m` or behind the robot are dropped. With no usable
      crumb, point at the person.
    Both modes: never reverse, WAITING turns in place, limits apply.
    """

    def __init__(self, config: Config, intrinsics: Optional[CameraIntrinsics] = None):
        self.config = config
        # Fixed for a run: the camera does not change mid-flight. None keeps the
        # pre-intrinsics bearing maths, so existing callers are unaffected.
        self.intrinsics = intrinsics
        self.trail = BreadcrumbTrail(config)
        self._last = Command(0.0, 0.0)
        self._last_t: Optional[float] = None
        # Diagnostics for whichever of stop()/halt_immediately()/update() ran
        # most recently, so a caller can read "why this command" right after
        # getting the Command back, without changing any return signature.
        self.last_diagnostics: Optional[ControlDiagnostics] = None

    def reset(self) -> None:
        self.trail.clear()
        self._last = Command(0.0, 0.0)
        self._last_t = None
        self.last_diagnostics = None

    def _rate_limit(self, target: Command, now: Optional[float]) -> Command:
        cfg = self.config
        if now is None or self._last_t is None:
            dt = None
        else:
            dt = now - self._last_t
        if dt is None or dt <= 0:
            limited = Command(target.linear_x, target.angular_z)
        else:
            dv = _clamp(target.linear_x - self._last.linear_x, cfg.max_linear_accel_ms2 * dt)
            dw = _clamp(target.angular_z - self._last.angular_z, cfg.max_angular_accel_rads2 * dt)
            limited = Command(self._last.linear_x + dv, self._last.angular_z + dw)

        limited.linear_x = _clamp(limited.linear_x, cfg.max_linear_ms)
        limited.angular_z = _clamp(limited.angular_z, cfg.max_angular_rads)
        self._last = limited
        self._last_t = now
        return limited

    def _no_target_diagnostics(
        self, command: Command, raw: Command, robot_pose: Optional[RobotPose]
    ) -> ControlDiagnostics:
        return ControlDiagnostics(
            target_distance_m=None,
            distance_error_m=None,
            heading_error_rad=None,
            linear_cmd_raw=raw.linear_x,
            angular_cmd_raw=raw.angular_z,
            linear_cmd_clamped=command.linear_x,
            angular_cmd_clamped=command.angular_z,
            wait_mode=False,
            allow_linear=False,
            allow_angular=False,
            robot_pose=robot_pose,
        )

    def stop(self, now: Optional[float] = None, robot_pose: Optional[RobotPose] = None) -> Command:
        """Command a halt, still respecting deceleration limits."""
        command = self._rate_limit(Command(0.0, 0.0), now)
        self.last_diagnostics = self._no_target_diagnostics(command, Command(0.0, 0.0), robot_pose)
        return command

    def halt_immediately(
        self, now: Optional[float] = None, robot_pose: Optional[RobotPose] = None
    ) -> Command:
        """Hard zero, bypassing the rate limiter. Used by the watchdog."""
        self._last = Command(0.0, 0.0)
        self._last_t = now
        command = Command(0.0, 0.0)
        self.last_diagnostics = self._no_target_diagnostics(command, command, robot_pose)
        return command

    def drive(self, now: float, linear: float, angular: float,
              robot_pose: Optional[RobotPose] = None, linear_cap: Optional[float] = None) -> Command:
        """沒有目標觀測時直接給速度目標（lost_continue_trail 用）。照常經過加速度與速度上限，
        之後線速度再截斷到 linear_cap（往下截斷不受減速度限制）。不倒車。"""
        raw = Command(max(0.0, float(linear)), float(angular))
        command = self._rate_limit(raw, now)
        if linear_cap is not None and command.linear_x > linear_cap:
            command = Command(linear_cap, command.angular_z)
            self._last = command
        self.last_diagnostics = self._no_target_diagnostics(command, raw, robot_pose)
        return command

    def override(self, command: Command) -> Command:
        """以外部決定的指令取代剛算好的指令（FOLLOW_AVOID 用），下一拍的加速度限制從這個值起算。"""
        self._last = command
        if self.last_diagnostics is not None:
            self.last_diagnostics = replace(self.last_diagnostics, linear_cmd_clamped=command.linear_x,
                                            angular_cmd_clamped=command.angular_z)
        return command

    def zero_linear(self, command: Command) -> Command:
        """把剛算好的指令的線速度歸零（不經過加速度限制），角速度不動。

        breadcrumb_strict 在里程計過期或跳動時用：位姿不可信時不往前開。"""
        zeroed = Command(0.0, command.angular_z)
        self._last = zeroed
        if self.last_diagnostics is not None:
            self.last_diagnostics = replace(self.last_diagnostics, linear_cmd_clamped=0.0)
        return zeroed

    def update(
        self,
        now: float,
        allow_linear: bool,
        allow_angular: bool,
        target: Optional[Person] = None,
        distance_m: Optional[float] = None,
        robot_pose: Optional[RobotPose] = None,
        target_obs: Optional[TargetObservation] = None,
        push_crumb: bool = True,
        steer_to_person: bool = False,
        heading_override=None,
    ) -> Command:
        """Advance one control tick.

        `push_crumb=False`（breadcrumb_strict 用）：這一拍照常轉向與控制距離，但不放新的
        crumb。預設 True，行為與加入參數之前相同。

        `heading_override`（BREADCRUMB_LOS_V2 用）：可呼叫，放點與刪點之後傳入 (pose)，回傳這一拍的方向（rad）或 None。
        預設 None，行為與加入參數之前相同。

        `steer_to_person=True`（BREADCRUMB_LOS 用）：breadcrumb 模式照常放點與刪點，但這一拍方向朝人。
        預設 False，行為與加入參數之前相同。

        Two ways to describe this tick's target observation, from oldest to
        newest API:
        - `target` (a Person) + `distance_m`: converted internally via
          `observe_target`. Kept for backward compatibility.
        - `target_obs` (a TargetObservation): passed straight through: the
          preferred path per Requirement 4/5, and what `FollowPipeline` uses.
        If both are given, `target_obs` wins.

        `robot_pose` is the robot's current pose in the WORLD frame. Omitting
        it (the default) is equivalent to passing `RobotPose(0, 0, 0, now)`
        every tick -- a robot that is always at its own origin, facing its
        own +x axis, which is exactly the pre-odometry assumption. Under that
        default, `body_to_world` / `world_to_body` are no-ops (identity
        pose), so callers that never pass `robot_pose` see numerically
        identical behaviour to before odometry existed.
        """
        cfg = self.config
        pose = robot_pose if robot_pose is not None else RobotPose(0.0, 0.0, 0.0, now)

        obs = target_obs
        if obs is None and target is not None and distance_m is not None:
            obs = observe_target(target, distance_m, cfg, now, self.intrinsics)

        if obs is None:
            # No distance this tick (depth rejected): no basis for either the
            # distance term or a trustworthy crumb. Decelerate within limits.
            return self.stop(now, pose)

        if cfg.control_mode == "breadcrumb":
            if push_crumb:
                self.trail.push(body_to_world(pose, obs.x, obs.y))
            # Drop crumbs already reached or already behind the robot. Both are
            # re-derived against the robot's pose *right now*, which is what
            # makes the trail immune to robot motion.
            self.trail.prune(
                lambda p: (math.hypot(p[0] - pose.x, p[1] - pose.y) > cfg.waypoint_reached_m
                           and world_to_body(pose, *p)[0] > 0.0))
            heading_err = None
            for p in self.trail.points:            # oldest first
                gx, gy = world_to_body(pose, *p)
                if gx > 0.0 and math.hypot(gx, gy) > cfg.lookahead_m:
                    heading_err = math.atan2(gy, gx)
                    break
            if heading_err is None or steer_to_person:
                heading_err = math.atan2(obs.y, obs.x)
            elif heading_override is not None:
                override = heading_override(pose)
                if override is not None:
                    heading_err = override
        else:
            heading_err = obs.bearing

        distance_error = obs.distance - cfg.target_dist_m

        angular_raw = cfg.kp_angular * heading_err if allow_angular else 0.0
        linear_raw = cfg.kp_linear * distance_error if allow_linear else 0.0
        # Never reverse: backing up blind is unsafe with a rear-facing blind spot.
        linear_raw = max(0.0, linear_raw)

        command = self._rate_limit(Command(linear_raw, angular_raw), now)
        self.last_diagnostics = ControlDiagnostics(
            target_distance_m=obs.distance,
            distance_error_m=distance_error,
            heading_error_rad=heading_err,
            linear_cmd_raw=linear_raw,
            angular_cmd_raw=angular_raw,
            linear_cmd_clamped=command.linear_x,
            angular_cmd_clamped=command.angular_z,
            wait_mode=(not allow_linear) and allow_angular,
            allow_linear=allow_linear,
            allow_angular=allow_angular,
            robot_pose=pose,
            target_pose=obs,
        )
        return command
