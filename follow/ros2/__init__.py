"""The ROS 2 transport layer.

Everything under `follow.ros2` is allowed to import rclpy; nothing outside it
is. This package only ever *consumes* `follow.pipeline.FollowPipeline` -- it
never recomputes a Command, never reimplements WAITING/LOST/watchdog
semantics. The runtime used on the car is `follow.runner --ros2`, which loads
runner_link.py (rclpy node) and bridge.py (clamping, watchdog, shutdown zeros)
only when asked. node.py is the earlier stand-alone node; it is kept with its
tests but not deployed.
"""
