# follow

Person-following pipeline: perception -> physics guard -> state machine ->
controller -> velocity command.

> **Start here instead:** [docs/follow/README.md](../docs/follow/README.md)
> (architecture, how to run, how to verify, known limits) and
> [docs/follow/FLAGS.md](../docs/follow/FLAGS.md) (every environment variable).
>
> The rest of this file describes the first two development stages ("Wave A":
> offline skeleton, "Wave B": the stand-alone ROS 2 node `follow/ros2/node.py`).
> It is kept as background. The car does **not** run that node: it runs
> `follow.runner --ros2` plus `tools/robot/cmd_vel_guard.py`. "RO2"
> below means the TurtleBot3 base controller.

## Wave A -- offline skeleton (unchanged by Wave B)

`follow/` (excluding `follow/ros2/`) has no ROS2 dependency and never will --
`FollowPipeline.step()` / `step_frame()` compute a `Command` and stop there.
The only consumer in Wave A is `pipeline.py::run_demo()`, which prints it.

```
Camera frame -> Perception -> PhysicsGuard -> FollowStateMachine -> FollowController -> Command
                                                        ^
                                                 OdometryProvider
```

Run the scripted demo (no camera, no robot, no ROS2):

```
BIND_RULE=r0 ENROLL_PHASE=0 python3 -m follow.pipeline --demo
BIND_RULE=r0 ENROLL_PHASE=0 python3 -m follow.pipeline --demo-odometry
```

Run the Wave A test suite (also has no ROS2 dependency):

```
python3 -m pytest tests/ -q
```

## Wave B -- real RO2 / ROS2 hardware integration

Everything ROS2-specific lives under `follow/ros2/` and is the *only* part of
this package allowed to `import rclpy`. `FollowPipeline` itself was not
modified: Wave B adds a transport layer around the existing output boundary
(`StepResult.command`), it does not touch how that command is computed.

```
RO2 (turtlebot3_node) odometry ("odom", nav_msgs/Odometry)
        |
        v
follow.ros2.provider.Ros2OdometryProvider   (quaternion -> yaw, thread-safe)
        |
        v
follow.odometry.OdometryProvider            (unchanged interface)
        |
        v
FollowController / FollowPipeline.step_frame()   (unchanged Wave A logic)
        |
        v
StepResult.command
        |
        v
follow.ros2.command_adapter.command_to_twist()
        |
        v
geometry_msgs/msg/Twist on "cmd_vel"
        |
        v
RO2 (turtlebot3_node) -> motors
```

`follow.ros2.node.PersonFollowerNode` is the runtime that wires this
together: one control-loop timer per tick, reading the camera once, running
one `FollowPipeline.step_frame()`, and publishing exactly the `Command` it
returned. Odometry arrives asynchronously on a subscription callback and is
only ever read back through `Ros2OdometryProvider.get_pose()` -- there is no
second command-computation path anywhere in `follow/ros2/`.

`StaticOdometryProvider` and `SimulatedOdometryProvider` (`follow/odometry.py`)
are both unchanged and still the defaults for the demo and for tests that
don't inject a real odometry source.

### What RO2 actually is, here

`ROS_DISTRO=humble`, `ROS_DOMAIN_ID=30`. The robot base is a TurtleBot3
running ROBOTIS's `turtlebot3_node` (found at
`~/turtlebot3_ws/src/turtlebot3/turtlebot3_node`, built into
`~/turtlebot3_ws/install`). No bringup was running when this was written
(`ros2 topic list` showed only `/parameter_events` and `/rosout`), so the
topic names, message types and frame convention below come from reading
`turtlebot3_node`'s C++ source directly, not from `ros2 topic echo` against a
live robot -- see "Hardware validation status" for exactly what that does and
does not prove.

| | Topic | Type | Source |
|---|---|---|---|
| Command (in) | `cmd_vel` | `geometry_msgs/msg/Twist` | `turtlebot3.cpp::cmd_vel_callback`, `rclcpp::QoS(KeepLast(10))` |
| Odometry (out)| `odom` | `nav_msgs/msg/Odometry` | `odometry.cpp`, `frame_id="odom"`, `child_frame_id="base_footprint"` |

Both are ROS2 parameters on `PersonFollowerNode` (`command_topic`,
`odometry_topic`), in case a namespaced launch or a different RO2 unit uses
something else -- **do not assume these names hold on every deployment.**

### Coordinate frames

`turtlebot3_node` builds the odometry orientation via
`tf2::Quaternion::setRPY(0, 0, theta)` -- a pure-yaw quaternion under REP-103
axis conventions: **x forward, y left, yaw CCW-positive**. That is exactly
`follow.geometry.RobotPose`'s existing convention (see `geometry.py`'s module
docstring), so `follow/ros2/odometry_adapter.py` only extracts yaw from the
quaternion (`quaternion_to_yaw`, the standard ZYX-Euler formula); it does
*not* remap axes or flip any sign. If a different RO2 unit uses a different
convention, that remapping belongs in `odometry_adapter.py` alone -- never
spread into `control.py`.

### Command mapping

| `Command` field | `Twist` field | Unit |
|---|---|---|
| `linear_x` | `linear.x` | m/s |
| `angular_z` | `angular.z` | rad/s |

Everything else on `Twist` stays at its zero default. No unit conversion, no
sign flip -- `turtlebot3_node` reads exactly these two fields
(`turtlebot3.cpp::cmd_vel_callback`) in exactly these units. WAITING's
`linear_x = 0, angular_z != 0` and LOST's all-zero `Command` are published
unmodified; the adapter never inspects `StepResult.state`.

### Odometry mapping

| `nav_msgs/Odometry` field | `RobotPose` field |
|---|---|
| `pose.pose.position.x` | `x` |
| `pose.pose.position.y` | `y` |
| `pose.pose.orientation` (quaternion) | `yaw` (via `quaternion_to_yaw`) |
| *(the tick's own `now`, not the message stamp)* | `timestamp` |

`RobotPose.timestamp` is always stamped with the caller's tick time, matching
`StaticOdometryProvider` and `SimulatedOdometryProvider`'s existing
convention -- see `follow/odometry.py`.

### ROS2 parameters (`PersonFollowerNode`)

| Parameter | Default | Meaning |
|---|---|---|
| `command_topic` | `cmd_vel` | Twist publisher topic |
| `odometry_topic` | `odom` | Odometry subscription topic |
| `control_rate_hz` | `10.0` | pipeline ticks per second |
| `command_timeout_s` | `0.5` | zero Twist if nothing was published this long |
| `odometry_timeout_s` | `0.5` | treat odometry as stale (safe stop) past this age |
| `weights_path` | `<repo root>/yolo26n-pose.engine` | pose model for the real-hardware `Perception` |

### Safety behaviour

- **Odometry stale** (`odometry_timeout_s` exceeded, or no `odom` message
  ever received): the node publishes zero and does **not** call
  `FollowPipeline.step_frame()` that tick -- it skips the tick rather than
  steering on a pose it knows is out of date. State-machine bookkeeping
  (tracking, ReID gallery, WAITING/LOST) simply does not advance that tick;
  it resumes normally once odometry is fresh again. This is a deliberate
  trade-off: simpler and safer than running the algorithm on stale pose data
  and discarding the result.
- **Camera / pipeline exception**: caught per tick, logged, zero published.
  The node keeps running (it does not crash and stop publishing entirely).
- **Command timeout**: a second timer, independent of the control-loop
  timer, publishes zero if nothing has been published in `command_timeout_s`
  -- the backstop for an app crash, GPU stall, or infinite loop inside a
  tick that the try/except above didn't catch.
- **Shutdown** (`Ctrl+C` / `SIGINT` / `SIGTERM`): zero Twist is published
  *before* the camera is stopped and the node is destroyed. `SIGTERM` is
  remapped to the same path as `SIGINT` (`main()` installs a handler that
  raises `KeyboardInterrupt`, which `rclpy.spin()` already unwinds cleanly).

None of this lives inside `FollowPipeline`, `FollowController`, or
`FollowStateMachine` -- see `follow/ros2/node.py`'s module docstring.

### Running it

```
# from the repo root, with ROS2 Humble sourced (already done in this
# deployment's shell profile -- ROS_DISTRO/ROS_DOMAIN_ID are set globally)
python3 -m follow.ros2.node --ros-args \
    -p command_topic:=cmd_vel \
    -p odometry_topic:=odom \
    -p control_rate_hz:=10.0 \
    -p command_timeout_s:=0.5 \
    -p odometry_timeout_s:=0.5
```

This path constructs a real `RealSenseDepth` camera and `Perception` (YOLO
pose + TensorRT) -- it needs the D435 attached and the container's `nvidia`
runtime, exactly as in Wave A's `run.sh`.

### Safe hardware test procedure

Do this in order, on an unobstructed floor, with a hand on the robot's power
switch:

1. Confirm the physical e-stop / power switch is reachable.
2. `ros2 topic info cmd_vel` -- confirm `turtlebot3_node` (or the real base
   controller) is a subscriber before publishing anything.
3. `ros2 topic hz odom` -- confirm odometry is actually flowing, and note the
   real rate (used to sanity-check `odometry_timeout_s`).
4. Publish a single zero `Twist` manually first:
   `ros2 topic pub -1 cmd_vel geometry_msgs/msg/Twist "{}"`.
5. Start `follow.ros2.node`; verify it publishes only zero while no gesture
   has bound a target (IDLE).
6. Ctrl+C it; confirm the wheels stop immediately (shutdown-zero).
7. Bind a target and check low-speed forward motion only, in an open area.
8. Check rotation only (stand the robot's target off to one side).
9. Kill perception (e.g. unplug the camera) mid-follow; confirm the command
   timeout / camera-failure path zeroes the robot rather than continuing on
   the last command.
10. Only after 1-9 pass, run a full person-following test.

### Hardware validation status

> Historical: this table is about `follow/ros2/node.py` at the time it was
> written. The deployed path is `follow.runner --ros2` + `cmd_vel_guard.py`
> (see `docs/follow/HANDOVER.md`).

| | Status |
|---|---|
| Unit tested (fakes, no camera/robot/ROS graph) | **Yes** -- `tests/test_ros2_adapters.py`, `tests/test_ros2_node.py` |
| Simulation tested (`SimulatedOdometryProvider` + `--demo`) | Yes, unchanged from Wave A |
| ROS2 node constructed and its callbacks exercised in-process | Yes (same test files, direct `_tick()`/`_check_command_watchdog()`/`shutdown()` calls, no `rclpy.spin`) |
| `ros2 topic list` / `ros2 topic info` run against a live RO2 bringup | **No** -- no bringup was running in this session; topic/type/frame facts above come from reading `turtlebot3_node`'s source, not a live echo |
| Command topic subscriber verified live | **No** |
| Odometry topic verified live (`ros2 topic hz`, `ros2 topic echo`) | **No** |
| Physical robot tested | **No** |
| Low-speed movement tested on hardware | **No** |
| Person-following tested on hardware | **No** |

`follow/ros2/node.py` itself was never driven on hardware; do not use it on a
real robot without the "Safe hardware test procedure" above.
