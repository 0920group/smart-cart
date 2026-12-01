"""PersonFollowerNode: the ROS2 runtime that closes the loop around
FollowPipeline.

Not deployed: the car runs `follow.runner --ros2` plus cmd_vel_guard on the
Raspberry Pi. This node is kept, with its tests, as the earlier design.
"RO2" below means the TurtleBot3 base controller (turtlebot3_node).

    RO2 odometry -> ROS2 `odom` -> Ros2OdometryProvider -> FollowController
    FollowPipeline.step_frame() -> StepResult.command -> CommandPublisher
        -> ROS2 `cmd_vel` -> RO2 base controller -> motors

This module -- and only this module plus the rest of `follow.ros2` -- is
allowed to import rclpy. It contains no person-following logic: perception,
guarding, state transitions, WAITING/LOST handling and the breadcrumb
controller all stay inside FollowPipeline, exactly as in Wave A. This file's
only jobs are: run one pipeline tick per timer period, publish exactly the
Command that tick produced, keep the odometry provider fed, and fail safe
(zero Twist) on any staleness, exception, or shutdown.

Real RO2 interfaces this node was built against (see follow/README.md for
how these were confirmed against /home/user01/turtlebot3_ws's turtlebot3_node
source -- ROS_DOMAIN_ID=30 had no bringup running when this was written, so
these come from source inspection, not a live `ros2 topic echo`):

    command topic:   cmd_vel   (geometry_msgs/msg/Twist)
    odometry topic:  odom      (nav_msgs/msg/Odometry)

Both are configurable via ROS2 parameters -- see __init__ -- in case a
namespaced launch or a different RO2 unit uses something else.
"""

from __future__ import annotations

import signal
import traceback
from pathlib import Path
from typing import Optional, Protocol

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from ..config import load_config
from ..depth import DepthError
from ..pipeline import FollowPipeline
from .command_adapter import command_to_twist, zero_twist
from .provider import Ros2OdometryProvider
from .watchdog import Watchdog


class FrameSource(Protocol):
    """What this node needs from a camera. RealSenseDepth (follow.depth)
    satisfies this already; tests pass a lightweight fake with the same
    shape instead of a real camera."""

    def poll(self, timeout_ms: Optional[int] = None):
        ...


def _default_weights_path() -> str:
    # yolo26n-pose.engine lives at the repo root in this deployment (see
    # run.sh, which mounts $HOME/follow_pipeline as /workspace).
    return str(Path(__file__).resolve().parents[2] / "yolo26n-pose.engine")


class PersonFollowerNode(Node):
    def __init__(
        self,
        *,
        pipeline: Optional[FollowPipeline] = None,
        camera: Optional[FrameSource] = None,
        odometry_provider: Optional[Ros2OdometryProvider] = None,
        node_name: str = "person_follower",
    ):
        super().__init__(node_name)

        self.declare_parameter("command_topic", "cmd_vel")
        self.declare_parameter("odometry_topic", "odom")
        self.declare_parameter("control_rate_hz", 10.0)
        self.declare_parameter("command_timeout_s", 0.5)
        self.declare_parameter("odometry_timeout_s", 0.5)
        self.declare_parameter("weights_path", _default_weights_path())

        command_topic = str(self.get_parameter("command_topic").value)
        odometry_topic = str(self.get_parameter("odometry_topic").value)
        control_rate_hz = float(self.get_parameter("control_rate_hz").value)
        command_timeout_s = float(self.get_parameter("command_timeout_s").value)
        odometry_timeout_s = float(self.get_parameter("odometry_timeout_s").value)

        self._odometry_provider = odometry_provider or Ros2OdometryProvider(
            timeout_s=odometry_timeout_s
        )

        if camera is not None:
            self._camera = camera
            self._pipeline = pipeline or FollowPipeline(odometry=self._odometry_provider)
        else:
            # Real hardware path: only reached when no fake camera was
            # injected, so tests never touch pyrealsense2/TensorRT.
            from ..depth import RealSenseDepth
            from ..perception import Perception

            weights_path = str(self.get_parameter("weights_path").value)
            real_camera = RealSenseDepth(load_config())
            real_camera.start()
            self._camera = real_camera
            self._pipeline = pipeline or FollowPipeline(
                perception=Perception(weights_path),
                depth=real_camera,
                odometry=self._odometry_provider,
            )

        self._command_watchdog = Watchdog(command_timeout_s)
        self._shutting_down = False

        self._cmd_pub = self.create_publisher(Twist, command_topic, 10)
        self._odom_sub = self.create_subscription(
            Odometry, odometry_topic, self._on_odometry, 10
        )
        self._control_timer = self.create_timer(1.0 / control_rate_hz, self._tick)
        self._watchdog_timer = self.create_timer(
            max(command_timeout_s / 2.0, 0.02), self._check_command_watchdog
        )

    # -- odometry in ------------------------------------------------------
    def _on_odometry(self, msg: Odometry) -> None:
        self._odometry_provider.update_from_msg(msg)

    # -- one pipeline tick, one publish ------------------------------------
    def _tick(self) -> None:
        if self._shutting_down:
            return
        try:
            self._tick_once()
        except Exception:
            # A pipeline exception must not leave the last non-zero command
            # standing -- see PERSON.watchdog docstring / Wave B section 23.
            self.get_logger().error(
                "pipeline tick failed; publishing zero\n" + traceback.format_exc()
            )
            self._publish(zero_twist())

    def _tick_once(self) -> None:
        if self._odometry_provider.is_stale():
            age = self._odometry_provider.age_s()
            self.get_logger().warn(
                f"odometry stale ({'never received' if age is None else f'{age:.2f}s'}); "
                "publishing zero"
            )
            self._publish(zero_twist())
            return
        try:
            frame = self._camera.poll()
        except DepthError as exc:
            self.get_logger().warn(f"camera poll failed: {exc}; publishing zero")
            self._publish(zero_twist())
            return
        result = self._pipeline.step_frame(frame.timestamp_s, frame.color)
        self._publish(command_to_twist(result.command))

    # -- command timeout: catches a stalled/crashed control loop ----------
    def _check_command_watchdog(self) -> None:
        if self._shutting_down:
            return
        if self._command_watchdog.is_stale():
            self._publish(zero_twist())

    def _publish(self, twist: Twist) -> None:
        self._cmd_pub.publish(twist)
        self._command_watchdog.touch()

    # -- shutdown -----------------------------------------------------------
    def shutdown(self) -> None:
        """Zero the robot, then release the camera and diagnostics file.
        Idempotent, and safe to call even if __init__ raised partway."""
        if self._shutting_down:
            return
        self._shutting_down = True
        cmd_pub = getattr(self, "_cmd_pub", None)
        if cmd_pub is not None:
            cmd_pub.publish(zero_twist())
        stopper = getattr(getattr(self, "_camera", None), "stop", None)
        if callable(stopper):
            stopper()
        pipeline = getattr(self, "_pipeline", None)
        if pipeline is not None:
            pipeline.close()


def main(args=None) -> int:
    rclpy.init(args=args)
    node = PersonFollowerNode()

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
