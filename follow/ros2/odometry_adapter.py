"""nav_msgs/msg/Odometry -> (x, y, yaw). Pure math, no rclpy import.

Verified against this deployment's actual odometry source: RO2 runs on
turtlebot3_node (see /home/user01/turtlebot3_ws/src/turtlebot3/turtlebot3_node/
src/odometry.cpp), which publishes nav_msgs/msg/Odometry on `odom`, frame_id
"odom", child_frame_id "base_footprint", orientation built via
`tf2::Quaternion::setRPY(0, 0, theta)` -- i.e. a pure-yaw quaternion under
REP-103 axis conventions (x forward, y left, yaw CCW-positive). That already
matches follow.geometry's RobotPose convention exactly, so no axis remapping
is needed here, only the quaternion -> yaw extraction.
"""

from __future__ import annotations

import math


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """Yaw (rotation about +z) from a quaternion, via the standard ZYX-Euler
    formula. Correct for any orientation, not just a pure-yaw one -- roll and
    pitch are simply ignored, which is the right thing for a ground robot's
    2-D pose.
    """
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def odometry_msg_to_xyz_yaw(msg) -> tuple[float, float, float]:
    """Extract (x, y, yaw) from anything shaped like nav_msgs/msg/Odometry.

    Deliberately duck-typed rather than importing nav_msgs.msg.Odometry for a
    type check: it lets tests build a plain stand-in object instead of
    depending on the ROS2 message classes, and this module needing no rclpy
    means it stays importable (and testable) anywhere.
    """
    pos = msg.pose.pose.position
    q = msg.pose.pose.orientation
    return float(pos.x), float(pos.y), quaternion_to_yaw(q.x, q.y, q.z, q.w)
