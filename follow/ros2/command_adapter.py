"""Command -> geometry_msgs/msg/Twist. The only place a Wave A Command touches
a ROS2 message type.

Mapping is a direct field copy, verified against RO2's actual command
consumer: turtlebot3_node subscribes `cmd_vel` as geometry_msgs/msg/Twist and
reads only `linear.x` and `angular.z` (see
/home/user01/turtlebot3_ws/src/turtlebot3/turtlebot3_node/src/turtlebot3.cpp,
`cmd_vel_callback`) -- the same two fields follow.types.Command already has,
in the same units (m/s, rad/s). No unit conversion, no sign flip, no other
Twist component populated: everything else stays at Twist()'s zero default.
"""

from __future__ import annotations

from geometry_msgs.msg import Twist

from ..types import Command


def command_to_twist(command: Command) -> Twist:
    twist = Twist()
    twist.linear.x = float(command.linear_x)
    twist.angular.z = float(command.angular_z)
    return twist


def zero_twist() -> Twist:
    return Twist()


__all__ = ["command_to_twist", "zero_twist"]
