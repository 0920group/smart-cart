"""Wave B: pure adapter logic (watchdog, quaternion/yaw, Command<->Twist,
Ros2OdometryProvider) plus the rotation regression test through the real
message-shaped path.

None of this spins an rclpy node -- see test_ros2_node.py for that. Building
a geometry_msgs.msg.Twist does not require rclpy.init(), so these tests need
no ROS2 graph at all, only the `rclpy`/`geometry_msgs` packages to be
importable (they are: this deployment runs ROS2 Humble, see follow/README.md).
"""

import math
from types import SimpleNamespace

import pytest
from conftest import make_person

geometry_msgs = pytest.importorskip("geometry_msgs.msg")

from follow.config import Config  # noqa: E402
from follow.control import FollowController, target_point  # noqa: E402
from follow.geometry import RobotPose, TargetObservation, world_to_body  # noqa: E402
from follow.ros2.command_adapter import command_to_twist, zero_twist  # noqa: E402
from follow.ros2.odometry_adapter import (  # noqa: E402
    odometry_msg_to_xyz_yaw,
    quaternion_to_yaw,
)
from follow.ros2.provider import Ros2OdometryProvider  # noqa: E402
from follow.ros2.watchdog import Watchdog  # noqa: E402
from follow.types import Command  # noqa: E402


# --- Watchdog ----------------------------------------------------------

def test_watchdog_rejects_non_positive_timeout():
    with pytest.raises(ValueError):
        Watchdog(0.0)


def test_watchdog_is_stale_before_any_touch():
    wd = Watchdog(0.5)
    assert wd.age() is None
    assert wd.is_stale() is True


def test_watchdog_fresh_immediately_after_touch():
    wd = Watchdog(0.5)
    wd.touch(now=10.0)
    assert wd.age(now=10.2) == pytest.approx(0.2)
    assert wd.is_stale(now=10.2) is False


def test_watchdog_stale_past_timeout():
    wd = Watchdog(0.5)
    wd.touch(now=10.0)
    assert wd.is_stale(now=10.51) is True


# --- quaternion -> yaw ---------------------------------------------------

def _yaw_quaternion(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


@pytest.mark.parametrize(
    "yaw", [0.0, math.pi / 2, -math.pi / 2, math.pi, -math.pi, 0.3, -2.7]
)
def test_quaternion_to_yaw_round_trips_pure_yaw_rotations(yaw):
    x, y, z, w = _yaw_quaternion(yaw)
    recovered = quaternion_to_yaw(x, y, z, w)
    assert math.cos(recovered) == pytest.approx(math.cos(yaw), abs=1e-9)
    assert math.sin(recovered) == pytest.approx(math.sin(yaw), abs=1e-9)


def test_quaternion_to_yaw_identity_is_exactly_zero():
    assert quaternion_to_yaw(0.0, 0.0, 0.0, 1.0) == pytest.approx(0.0, abs=1e-12)


def _fake_odometry_msg(x: float, y: float, yaw: float):
    qx, qy, qz, qw = _yaw_quaternion(yaw)
    return SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=y, z=0.0),
                orientation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
            )
        )
    )


def test_odometry_msg_to_xyz_yaw_maps_position_and_orientation():
    msg = _fake_odometry_msg(1.5, -2.25, math.pi / 2)
    x, y, yaw = odometry_msg_to_xyz_yaw(msg)
    assert (x, y) == pytest.approx((1.5, -2.25))
    assert yaw == pytest.approx(math.pi / 2)


# --- Ros2OdometryProvider -------------------------------------------------

def test_ros2_odometry_provider_starts_stale_and_at_the_given_initial_pose():
    provider = Ros2OdometryProvider(timeout_s=0.5, initial=RobotPose(1.0, 2.0, 0.3, 0.0))
    assert provider.is_stale(now=0.0) is True
    pose = provider.get_pose(now=9.0)
    assert (pose.x, pose.y, pose.yaw, pose.timestamp) == (1.0, 2.0, 0.3, 9.0)


def test_ros2_odometry_provider_updates_from_a_message_and_becomes_fresh():
    provider = Ros2OdometryProvider(timeout_s=0.5)
    provider.update_from_msg(_fake_odometry_msg(3.0, 4.0, math.pi), now=100.0)
    assert provider.is_stale(now=100.1) is False
    pose = provider.get_pose(now=100.1)
    assert (pose.x, pose.y) == pytest.approx((3.0, 4.0))
    assert pose.yaw == pytest.approx(math.pi)
    assert pose.timestamp == 100.1  # stamped with the query time, not the message


def test_ros2_odometry_provider_goes_stale_again_after_the_timeout():
    provider = Ros2OdometryProvider(timeout_s=0.2)
    provider.update_from_msg(_fake_odometry_msg(0.0, 0.0, 0.0), now=0.0)
    assert provider.is_stale(now=0.19) is False
    assert provider.is_stale(now=0.21) is True
    assert provider.age_s(now=0.21) == pytest.approx(0.21)


# --- the rotation regression test, through the real message-shaped path ---

def test_stale_breadcrumb_is_reprojected_after_a_90_degree_turn_via_odometry_msgs():
    """The Wave A bug fix (see test_odometry.py), exercised through the exact
    path RO2 hardware will drive: an Odometry-shaped message -> quaternion ->
    yaw -> RobotPose -> FollowController. A frame-naive controller would keep
    reporting the target dead ahead forever; this must not."""
    # breadcrumb 模式；沒有觀測就減速停下，所以轉完之後給一個與「人站在
    # 世界座標 (2, 0) 不動」一致的新觀測。
    config = Config(control_mode="breadcrumb")
    controller = FollowController(config)
    provider = Ros2OdometryProvider(timeout_s=1.0)

    provider.update_from_msg(_fake_odometry_msg(0.0, 0.0, 0.0), now=0.0)
    person = make_person(cx=config.frame_width / 2)  # dead ahead
    controller.update(0.0, True, True, target=person, distance_m=2.0, robot_pose=provider.get_pose(0.0))

    stale_x, stale_y = target_point(person, 2.0, config)
    old_heading_error = math.atan2(stale_y, stale_x)
    assert old_heading_error == pytest.approx(0.0, abs=1e-6)

    provider.update_from_msg(_fake_odometry_msg(0.0, 0.0, math.pi / 2), now=1.0)
    turned = provider.get_pose(1.0)
    bx, by = world_to_body(turned, 2.0, 0.0)
    still = TargetObservation(x=bx, y=by, distance=math.hypot(bx, by), bearing=math.atan2(by, bx),
                              timestamp=1.0)
    controller.update(1.0, True, True, robot_pose=turned, target_obs=still)
    new_heading_error = controller.last_diagnostics.heading_error_rad

    assert new_heading_error == pytest.approx(-math.pi / 2, abs=1e-6)
    assert abs(new_heading_error - old_heading_error) > 1.5


# --- Command -> Twist ------------------------------------------------------

def test_command_to_twist_maps_linear_and_angular():
    twist = command_to_twist(Command(linear_x=0.5, angular_z=0.2))
    assert twist.linear.x == pytest.approx(0.5)
    assert twist.angular.z == pytest.approx(0.2)
    assert twist.linear.y == 0.0 and twist.linear.z == 0.0
    assert twist.angular.x == 0.0 and twist.angular.y == 0.0


def test_command_to_twist_preserves_waiting_semantics_zero_linear_nonzero_angular():
    twist = command_to_twist(Command(linear_x=0.0, angular_z=0.5))
    assert twist.linear.x == 0.0
    assert twist.angular.z == pytest.approx(0.5)


def test_command_to_twist_zero_command_is_zero_twist():
    twist = command_to_twist(Command())
    assert twist.linear.x == 0.0
    assert twist.angular.z == 0.0


def test_command_to_twist_does_not_flip_signs():
    twist = command_to_twist(Command(linear_x=-0.3, angular_z=-0.7))
    assert twist.linear.x == pytest.approx(-0.3)
    assert twist.angular.z == pytest.approx(-0.7)


def test_zero_twist_is_all_zero():
    twist = zero_twist()
    assert twist.linear.x == twist.linear.y == twist.linear.z == 0.0
    assert twist.angular.x == twist.angular.y == twist.angular.z == 0.0
