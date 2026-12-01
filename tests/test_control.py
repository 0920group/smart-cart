import math

import pytest

from conftest import make_person
from follow.control import BreadcrumbTrail, FollowController, bearing_from_bbox, target_point
from follow.geometry import CameraIntrinsics


def test_bearing_sign(config):
    """Left of centre is a positive (counter-clockwise) bearing."""
    left = make_person(cx=config.frame_width * 0.25)
    right = make_person(cx=config.frame_width * 0.75)
    centre = make_person(cx=config.frame_width / 2)
    assert bearing_from_bbox(left, config) > 0
    assert bearing_from_bbox(right, config) < 0
    assert abs(bearing_from_bbox(centre, config)) < 1e-9


def test_target_point_geometry(config):
    centre = make_person(cx=config.frame_width / 2)
    x, y = target_point(centre, 2.0, config)
    assert math.isclose(x, 2.0, abs_tol=1e-6)
    assert math.isclose(y, 0.0, abs_tol=1e-6)


def test_no_waypoints_gives_zero_command(config):
    controller = FollowController(config)
    cmd = controller.update(now=0.0, allow_linear=True, allow_angular=True)
    assert cmd.is_zero()


def test_turns_toward_target_on_the_left(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width * 0.2)
    cmd = controller.update(0.0, True, True, target=person, distance_m=3.0)
    assert cmd.angular_z > 0, "target on the left should command a left turn"


def test_turns_toward_target_on_the_right(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width * 0.8)
    cmd = controller.update(0.0, True, True, target=person, distance_m=3.0)
    assert cmd.angular_z < 0


def test_drives_forward_when_far(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    cmd = controller.update(0.0, True, True, target=person, distance_m=4.0)
    assert cmd.linear_x > 0


def test_never_reverses_when_too_close(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    cmd = controller.update(0.0, True, True, target=person, distance_m=0.5)
    assert cmd.linear_x >= 0.0


def test_speed_limits_respected(config):
    controller = FollowController(config)
    person = make_person(cx=10)
    t = 0.0
    for _ in range(200):
        cmd = controller.update(t, True, True, target=person, distance_m=50.0)
        assert abs(cmd.linear_x) <= config.max_linear_ms + 1e-9
        assert abs(cmd.angular_z) <= config.max_angular_rads + 1e-9
        t += 0.1


def test_acceleration_is_limited(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    dt = 0.1
    first = controller.update(0.0, True, True, target=person, distance_m=30.0)
    second = controller.update(dt, True, True, target=person, distance_m=30.0)
    assert second.linear_x - first.linear_x <= config.max_linear_accel_ms2 * dt + 1e-9


def test_angular_only_when_linear_disallowed(config):
    """WAITING: keep facing the target, do not advance."""
    controller = FollowController(config)
    person = make_person(cx=config.frame_width * 0.2)
    cmd = controller.update(0.0, allow_linear=False, allow_angular=True,
                            target=person, distance_m=0.6)
    assert cmd.linear_x == 0.0
    assert cmd.angular_z != 0.0


def test_breadcrumb_spacing_suppresses_duplicates(config):
    trail = BreadcrumbTrail(config)
    assert trail.push((2.0, 0.0))
    assert not trail.push((2.0 + config.breadcrumb_min_spacing_m / 2, 0.0))
    assert trail.push((2.0 + config.breadcrumb_min_spacing_m * 2, 0.0))
    assert len(trail) == 2


def test_breadcrumb_capacity_is_bounded(config):
    trail = BreadcrumbTrail(config)
    for i in range(config.breadcrumb_max * 3):
        trail.push((float(i), 0.0))
    assert len(trail) == config.breadcrumb_max


def test_nearest_waypoint_selected(config):
    trail = BreadcrumbTrail(config)
    trail.push((5.0, 0.0))
    trail.push((1.0, 0.0))
    trail.push((3.0, 0.0))
    assert trail.nearest() == (1.0, 0.0)


def test_reached_waypoints_pruned(config):
    trail = BreadcrumbTrail(config)
    trail.push((0.1, 0.0))          # inside the reached radius
    trail.push((5.0, 0.0))
    removed = trail.prune_reached()
    assert removed == 1
    assert trail.points == [(5.0, 0.0)]


def test_halt_immediately_bypasses_rate_limit(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    for i in range(20):
        controller.update(i * 0.1, True, True, target=person, distance_m=30.0)
    cmd = controller.halt_immediately(2.0)
    assert cmd.is_zero()


def test_stop_decelerates_within_limits(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    t = 0.0
    for _ in range(20):
        moving = controller.update(t, True, True, target=person, distance_m=30.0)
        t += 0.1
    stopped = controller.stop(t)
    assert stopped.linear_x < moving.linear_x
    assert moving.linear_x - stopped.linear_x <= config.max_linear_accel_ms2 * 0.1 + 1e-9


# --- 方位角：有內參走 atan，沒內參維持原算法 --------------------------------
INTR = CameraIntrinsics(fx=908.52, ppx=627.24)


def test_bearing_with_intrinsics_is_zero_at_principal_point(config):
    """主點正上方的人，方位角必須是 0——不是畫面正中央，是主點。"""
    at_ppx = make_person(cx=INTR.ppx)
    assert bearing_from_bbox(at_ppx, config, INTR) == pytest.approx(0.0, abs=1e-12)
    # 舊算法在同一個位置不是 0，因為它把光心當成畫面正中央
    assert bearing_from_bbox(at_ppx, config) != pytest.approx(0.0, abs=1e-6)


def test_bearing_with_intrinsics_matches_atan_at_right_edge(config):
    right_edge = make_person(cx=1280.0)
    expected = -math.atan((1280.0 - INTR.ppx) / INTR.fx)
    assert bearing_from_bbox(right_edge, config, INTR) == pytest.approx(expected, abs=1e-12)


def test_bearing_with_intrinsics_keeps_sign_convention(config):
    assert bearing_from_bbox(make_person(cx=100.0), config, INTR) > 0    # 偏左為正
    assert bearing_from_bbox(make_person(cx=1200.0), config, INTR) < 0   # 偏右為負


def legacy_bearing(person, config):
    """commit 4 之前 bearing_from_bbox 的實作，逐字抄過來當對照組。"""
    cx, _ = person.center
    half_w = config.frame_width / 2.0
    if half_w <= 0:
        return 0.0
    normalized = (cx - half_w) / half_w
    half_fov = math.radians(config.horizontal_fov_deg) / 2.0
    return -normalized * half_fov


@pytest.mark.parametrize("cx", [0.0, 1.0, 320.0, 627.24, 639.5, 640.0, 900.0, 1279.0, 1280.0])
def test_bearing_without_intrinsics_is_bit_identical_to_old_implementation(config, cx):
    person = make_person(cx=cx)
    assert bearing_from_bbox(person, config) == legacy_bearing(person, config)
    assert bearing_from_bbox(person, config, None) == legacy_bearing(person, config)


def test_target_point_and_controller_thread_intrinsics_through(config):
    person = make_person(cx=1200.0)
    x_old, y_old = target_point(person, 2.0, config)
    x_new, y_new = target_point(person, 2.0, config, INTR)
    assert (x_old, y_old) != (x_new, y_new)
    assert math.hypot(x_new, y_new) == pytest.approx(2.0)
    assert FollowController(config).intrinsics is None
    assert FollowController(config, intrinsics=INTR).intrinsics is INTR
