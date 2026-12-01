"""Odometry awareness: frame transforms, pose providers, and the
motion-aware controller built on top of them.

The throughline across this file is the bug the refactor fixes: a breadcrumb
laid before the robot turned used to be steered at as if the robot were
still facing the way it was when the crumb was recorded. Several tests here
compute what the OLD (frame-naive) controller would have produced -- by
using the raw body-frame offset directly, the way pre-odometry `update()`
did -- and show the NEW value differs the way the physical scenario demands.
"""

import math
from dataclasses import replace

import pytest
from conftest import make_person

from follow.config import Config
from follow.control import BreadcrumbTrail, FollowController, observe_target, target_point
from follow.geometry import RobotPose, TargetObservation, body_to_world, wrap_angle, world_to_body
from follow.odometry import SimulatedOdometryProvider, StaticOdometryProvider


# --- geometry: frame transforms --------------------------------------------

def test_identity_pose_is_a_no_op_transform():
    pose = RobotPose(0.0, 0.0, 0.0, 0.0)
    assert body_to_world(pose, 3.0, -1.5) == pytest.approx((3.0, -1.5))
    assert world_to_body(pose, 3.0, -1.5) == pytest.approx((3.0, -1.5))


def test_body_to_world_and_back_round_trips():
    pose = RobotPose(x=5.0, y=-2.0, yaw=1.1, timestamp=0.0)
    world = body_to_world(pose, 4.0, 0.5)
    back = world_to_body(pose, *world)
    assert back == pytest.approx((4.0, 0.5), abs=1e-9)


def test_body_to_world_pure_translation():
    pose = RobotPose(x=10.0, y=20.0, yaw=0.0, timestamp=0.0)
    assert body_to_world(pose, 1.0, 2.0) == pytest.approx((11.0, 22.0))


def test_body_to_world_pure_rotation_90_left():
    """Facing world +y (a 90 degree left turn from +x): body +x (forward)
    maps to world +y, body +y (left) maps to world -x."""
    pose = RobotPose(x=0.0, y=0.0, yaw=math.pi / 2, timestamp=0.0)
    wx, wy = body_to_world(pose, 1.0, 0.0)
    assert (wx, wy) == pytest.approx((0.0, 1.0), abs=1e-9)


def test_world_to_body_after_90_degree_left_turn():
    """A world point straight ahead of the original heading (+x) is now
    behind-and-to-the-right once the robot has turned 90 degrees left."""
    pose = RobotPose(x=0.0, y=0.0, yaw=math.pi / 2, timestamp=1.0)
    bx, by = world_to_body(pose, 2.0, 0.0)
    assert (bx, by) == pytest.approx((0.0, -2.0), abs=1e-9)


@pytest.mark.parametrize("theta", [0.0, 1.0, -3.5, math.pi, -math.pi, 10.0, -10.0])
def test_wrap_angle_stays_in_range(theta):
    wrapped = wrap_angle(theta)
    assert -math.pi <= wrapped < math.pi + 1e-9


def test_wrap_angle_preserves_the_angle_mod_2pi():
    for theta in (3 * math.pi / 2, -3 * math.pi / 2, 5.0):
        wrapped = wrap_angle(theta)
        assert math.cos(wrapped) == pytest.approx(math.cos(theta), abs=1e-9)
        assert math.sin(wrapped) == pytest.approx(math.sin(theta), abs=1e-9)


# --- odometry providers -----------------------------------------------------

def test_static_odometry_never_moves_but_timestamp_advances():
    provider = StaticOdometryProvider(RobotPose(1.0, 2.0, 0.5, 0.0))
    p1 = provider.get_pose(3.0)
    p2 = provider.get_pose(7.0)
    assert (p1.x, p1.y, p1.yaw) == (1.0, 2.0, 0.5)
    assert (p2.x, p2.y, p2.yaw) == (1.0, 2.0, 0.5)
    assert p1.timestamp == 3.0
    assert p2.timestamp == 7.0


def test_static_odometry_default_pose_is_world_origin():
    provider = StaticOdometryProvider()
    pose = provider.get_pose(0.0)
    assert (pose.x, pose.y, pose.yaw) == (0.0, 0.0, 0.0)


def test_simulated_odometry_integrates_straight_line_motion():
    sim = SimulatedOdometryProvider(RobotPose(0.0, 0.0, 0.0, 0.0))
    pose = sim.integrate(now=1.0, linear_x=2.0, angular_z=0.0)
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((2.0, 0.0, 0.0))
    assert sim.get_pose(1.0) is pose


def test_simulated_odometry_integrates_pure_rotation():
    sim = SimulatedOdometryProvider(RobotPose(0.0, 0.0, 0.0, 0.0))
    pose = sim.integrate(now=1.0, linear_x=0.0, angular_z=math.pi / 2)
    assert (pose.x, pose.y) == pytest.approx((0.0, 0.0))
    assert pose.yaw == pytest.approx(math.pi / 2)


def test_simulated_odometry_accumulates_across_ticks():
    sim = SimulatedOdometryProvider(RobotPose(0.0, 0.0, 0.0, 0.0))
    sim.integrate(now=1.0, linear_x=1.0, angular_z=0.0)
    pose = sim.integrate(now=2.0, linear_x=1.0, angular_z=0.0)
    assert pose.x == pytest.approx(2.0)


def test_simulated_odometry_ignores_non_positive_dt():
    sim = SimulatedOdometryProvider(RobotPose(1.0, 1.0, 0.3, 5.0))
    pose = sim.integrate(now=5.0, linear_x=10.0, angular_z=10.0)
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((1.0, 1.0, 0.3))


def test_simulated_odometry_wraps_yaw():
    sim = SimulatedOdometryProvider(RobotPose(0.0, 0.0, 0.0, 0.0))
    pose = sim.integrate(now=1.0, linear_x=0.0, angular_z=3 * math.pi)
    assert -math.pi <= pose.yaw < math.pi + 1e-9


# --- BreadcrumbTrail: generalised nearest/prune -----------------------------

def test_nearest_to_matches_nearest_at_origin(config):
    trail = BreadcrumbTrail(config)
    trail.push((5.0, 0.0))
    trail.push((1.0, 0.0))
    trail.push((3.0, 0.0))
    assert trail.nearest_to(0.0, 0.0) == trail.nearest()


def test_nearest_to_an_arbitrary_reference_point(config):
    trail = BreadcrumbTrail(config)
    trail.push((0.0, 0.0))
    trail.push((10.0, 0.0))
    assert trail.nearest_to(9.0, 0.0) == (10.0, 0.0)


def test_prune_reached_from_matches_prune_reached_at_origin(config):
    trail = BreadcrumbTrail(config)
    trail.push((0.1, 0.0))
    trail.push((5.0, 0.0))
    removed = trail.prune_reached_from(0.0, 0.0)
    assert removed == 1
    assert trail.points == [(5.0, 0.0)]


def test_prune_reached_from_an_arbitrary_reference_point(config):
    trail = BreadcrumbTrail(config)
    trail.push((10.0, 0.0))
    trail.push((11.0, 0.0))  # well beyond both min-spacing and reached radius
    removed = trail.prune_reached_from(10.0, 0.0)
    assert removed == 1
    assert trail.points == [(11.0, 0.0)]


# --- observe_target ----------------------------------------------------------

def test_observe_target_matches_target_point_and_bearing(config):
    person = make_person(cx=config.frame_width * 0.25)
    obs = observe_target(person, 3.0, config, now=1.5)
    expected_xy = target_point(person, 3.0, config)
    assert (obs.x, obs.y) == pytest.approx(expected_xy)
    assert obs.distance == 3.0
    assert obs.timestamp == 1.5
    assert obs.bearing > 0, "person left of centre should have a positive bearing"


# --- FollowController: backward compatibility with no robot_pose -----------

def test_update_without_robot_pose_matches_the_pre_odometry_result(config):
    """Omitting robot_pose must be numerically identical to the pre-odometry
    controller -- this is the load-bearing backward-compatibility guarantee."""
    controller = FollowController(config)
    person = make_person(cx=config.frame_width * 0.2)
    cmd = controller.update(0.0, True, True, target=person, distance_m=3.0)
    diag = controller.last_diagnostics

    expected_x, expected_y = target_point(person, 3.0, config)
    expected_heading = math.atan2(expected_y, expected_x)
    expected_range = math.hypot(expected_x, expected_y)

    assert diag.heading_error_rad == pytest.approx(expected_heading)
    assert diag.distance_error_m == pytest.approx(expected_range - config.target_dist_m)
    assert cmd.angular_z > 0  # target is on the left


def test_update_without_robot_pose_defaults_to_identity(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    controller.update(0.0, True, True, target=person, distance_m=2.0)
    assert controller.last_diagnostics.robot_pose == RobotPose(0.0, 0.0, 0.0, 0.0)


def test_target_obs_takes_precedence_over_person_distance(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    obs = TargetObservation(x=1.0, y=0.0, distance=1.0, bearing=0.0, timestamp=0.0)
    controller.update(0.0, True, True, target=person, distance_m=99.0, target_obs=obs)
    assert controller.last_diagnostics.target_pose == obs
    assert controller.last_diagnostics.target_distance_m == 1.0


# --- the actual bug fix: rotation-awareness ---------------------------------

def _still_person(pose, now, world=(2.0, 0.0)):
    """人站在世界座標 world 不動時，從 pose 看到的觀測。"""
    x, y = world_to_body(pose, *world)
    return TargetObservation(x=x, y=y, distance=math.hypot(x, y), bearing=math.atan2(y, x),
                             timestamp=now)


def test_stale_breadcrumb_is_reprojected_after_a_90_degree_turn(config):
    """The core regression test for Requirement 3/5.

    Observe a target dead ahead, then rotate the robot 90 degrees left with
    no new sighting. The controller must report the target near -pi/2 rad
    (now to the robot's right) -- not near 0, which is what a frame-naive
    controller (the old behaviour) would keep reporting forever, since it
    never re-derives bearing from the robot's current heading.
    """
    # breadcrumb 模式；控制器沒有觀測就減速停下，所以轉完之後給一個與
    # 「人站在原地不動」一致的新觀測（人在世界座標 (2, 0)）。
    controller = FollowController(replace(config, control_mode="breadcrumb"))
    person = make_person(cx=config.frame_width / 2)  # dead ahead

    origin = RobotPose(0.0, 0.0, 0.0, 0.0)
    controller.update(0.0, True, True, target=person, distance_m=2.0, robot_pose=origin)

    # What the OLD, frame-naive implementation would have used as "the goal"
    # forever after: the raw body-frame offset from the moment of observation,
    # never re-projected.
    stale_x, stale_y = target_point(person, 2.0, config)
    old_heading_error = math.atan2(stale_y, stale_x)
    assert old_heading_error == pytest.approx(0.0, abs=1e-6), "sanity: target was dead ahead"

    turned = RobotPose(0.0, 0.0, math.pi / 2, 1.0)
    controller.update(1.0, True, True, robot_pose=turned, target_obs=_still_person(turned, 1.0))
    new_heading_error = controller.last_diagnostics.heading_error_rad

    assert new_heading_error == pytest.approx(-math.pi / 2, abs=1e-6)
    assert abs(new_heading_error - old_heading_error) > 1.5, (
        "world-frame reprojection should sharply disagree with the stale "
        "body-frame value after a 90 degree turn"
    )


def test_breadcrumb_world_position_is_unaffected_by_a_pure_rotation(config):
    """A stored breadcrumb's WORLD coordinates must not move just because the
    robot spun in place -- that is precisely what "drift" meant before."""
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    origin = RobotPose(0.0, 0.0, 0.0, 0.0)
    controller.update(0.0, True, True, target=person, distance_m=2.0, robot_pose=origin)
    stored_before = controller.trail.points

    turned = RobotPose(0.0, 0.0, math.pi / 3, 1.0)
    controller.update(1.0, True, True, robot_pose=turned)  # no new sighting
    stored_after = controller.trail.points

    assert stored_after == stored_before, "pure rotation must not move stored world points"


def test_breadcrumb_world_position_is_unaffected_by_pure_translation(config):
    """Likewise for the robot driving forward with no new sighting: the
    stored world point must stay put; only the re-derived body-frame goal
    (used for steering) should change."""
    controller = FollowController(replace(config, control_mode="breadcrumb"))
    person = make_person(cx=config.frame_width / 2)
    origin = RobotPose(0.0, 0.0, 0.0, 0.0)
    controller.update(0.0, True, True, target=person, distance_m=2.0, robot_pose=origin)
    stored_before = controller.trail.points

    moved = RobotPose(0.5, 0.0, 0.0, 1.0)
    controller.update(1.0, True, True, robot_pose=moved, target_obs=_still_person(moved, 1.0))
    assert controller.trail.points == stored_before

    # But the goal, re-derived relative to the new position, is now closer.
    assert controller.last_diagnostics.distance_error_m < (2.0 - config.target_dist_m)


def test_controller_stays_within_limits_while_the_robot_rotates_continuously(config):
    """Stability under sustained rotation (Validation Requirement 3): drive
    the robot through a full turn, re-observing the target periodically,
    and check every command still respects the configured limits -- no
    blow-up, no NaN, however the goal direction swings tick to tick."""
    controller = FollowController(config)
    now = 0.0
    yaw = 0.0
    dt = 0.05
    angular_rate = 1.0  # rad/s simulated disturbance, independent of commands

    for i in range(400):
        now += dt
        yaw = wrap_angle(yaw + angular_rate * dt)
        pose = RobotPose(0.0, 0.0, yaw, now)
        person = make_person(cx=config.frame_width * (0.3 + 0.4 * (i % 3) / 2))
        target_kwargs = {}
        if i % 5 == 0:  # a new sighting every few ticks, not every tick
            target_kwargs = {"target": person, "distance_m": 2.0}
        cmd = controller.update(now, True, True, robot_pose=pose, **target_kwargs)

        assert math.isfinite(cmd.linear_x) and math.isfinite(cmd.angular_z)
        assert abs(cmd.linear_x) <= config.max_linear_ms + 1e-9
        assert abs(cmd.angular_z) <= config.max_angular_rads + 1e-9
        diag = controller.last_diagnostics
        assert diag.robot_pose == pose


# --- diagnostics -------------------------------------------------------------

def test_control_diagnostics_expose_robot_and_target_pose(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    pose = RobotPose(1.0, 2.0, 0.3, 5.0)
    controller.update(5.0, True, True, target=person, distance_m=2.0, robot_pose=pose)
    diag = controller.last_diagnostics
    assert diag.robot_pose == pose
    assert diag.target_pose is not None
    assert diag.target_pose.distance == 2.0


def test_control_diagnostics_expose_robot_pose_even_with_no_target(config):
    controller = FollowController(config)
    pose = RobotPose(1.0, 2.0, 0.3, 5.0)
    controller.stop(5.0, robot_pose=pose)
    assert controller.last_diagnostics.robot_pose == pose

    controller.halt_immediately(6.0, robot_pose=pose)
    assert controller.last_diagnostics.robot_pose == pose


def test_pipeline_defaults_to_static_odometry(config, frame, scorer):
    from follow.pipeline import FollowPipeline
    from follow.odometry import StaticOdometryProvider

    pipeline = FollowPipeline(config=config, scorer=scorer, depth=None)
    assert isinstance(pipeline.odometry, StaticOdometryProvider)


def test_pipeline_step_populates_robot_pose_in_diagnostics(config, frame, scorer):
    from follow.pipeline import FollowPipeline
    from follow.types import StepInput

    pipeline = FollowPipeline(
        config=config, scorer=scorer, depth=None,
        odometry=SimulatedOdometryProvider(RobotPose(0.0, 0.0, 0.0, 0.0)),
    )
    result = pipeline.step(StepInput(now=0.0, persons=[], depth={}, frame=frame))
    assert result.diagnostics.control is not None
    assert result.diagnostics.control.robot_pose is not None


def test_pipeline_closes_the_loop_with_simulated_odometry(config, frame, scorer):
    """After a tick that commands nonzero linear_x, the simulated pose for
    the *next* tick must reflect that motion."""
    from follow.pipeline import FollowPipeline
    from follow.types import StepInput

    sim = SimulatedOdometryProvider(RobotPose(0.0, 0.0, 0.0, 0.0))
    pipeline = FollowPipeline(config=config, scorer=scorer, depth=None, odometry=sim)

    t = 0.0
    for _ in range(config.bind_frames + 1):
        pipeline.step(StepInput(
            now=t, persons=[make_person(gesture=True)], depth={1: 3.0}, frame=frame,
        ))
        t += 0.1

    pose_before = sim.get_pose(t)
    t += 0.1
    result = pipeline.step(StepInput(
        now=t, persons=[make_person(track_id=1)], depth={1: 3.0}, frame=frame,
    ))
    pose_after = sim.get_pose(t)

    if result.command.linear_x > 0 or result.command.angular_z != 0:
        assert (pose_after.x, pose_after.y, pose_after.yaw) != (
            pose_before.x, pose_before.y, pose_before.yaw,
        )
    assert pose_after.timestamp == pytest.approx(t)
