"""Wave B: PersonFollowerNode wiring, with a fake pipeline and a fake camera
so no GPU, TensorRT, RealSense, or physical robot is needed.

Requires only that `rclpy` be importable (true in this deployment -- ROS2
Humble, see follow/README.md); if it is not, the whole module is skipped so
the Wave A suite still passes on a machine without ROS2 installed.

These tests call the node's internal callbacks directly (`_tick`,
`_check_command_watchdog`, `shutdown`) rather than `rclpy.spin`-ing it: that
is what lets them run in milliseconds without a real control-rate timer
actually elapsing, and it is the standard way to unit test an rclpy node.
"""

import time
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")

from follow.depth import DepthError  # noqa: E402
from follow.ros2.node import PersonFollowerNode  # noqa: E402
from follow.ros2.provider import Ros2OdometryProvider  # noqa: E402
from follow.types import Command, State, StepResult  # noqa: E402


# PersonFollowerNode 會真的建立 cmd_vel publisher 與 odom subscriber（測試再把
# publisher 換成 RecordingPublisher）。為了不在車子用的 domain 30 上出現，這個模組
# 固定在隔離網段：ROS_DOMAIN_ID=77、ROS_LOCALHOST_ONLY=1，在建立任何 rclpy 物件之前
# 設定，測試結束後還原。
ISOLATED_ENV = {"ROS_DOMAIN_ID": "77", "ROS_LOCALHOST_ONLY": "1"}


@pytest.fixture(scope="module", autouse=True)
def ros2_context():
    import os

    if rclpy.ok():
        # 已經有別的測試在這個行程初始化了 rclpy：那個 context 可能在別的 domain，
        # 不能沿用。拒絕執行，而不是冒險在錯的網段建立 publisher。
        pytest.fail("rclpy 已在這個行程初始化，test_ros2_node 無法保證使用隔離網段")
    saved = {k: os.environ.get(k) for k in ISOLATED_ENV}
    os.environ.update(ISOLATED_ENV)
    rclpy.init(domain_id=int(ISOLATED_ENV["ROS_DOMAIN_ID"]))
    try:
        yield
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_runs_on_isolated_domain():
    import os

    ctx = rclpy.get_default_context()
    assert ctx.get_domain_id() == 77
    assert os.environ["ROS_LOCALHOST_ONLY"] == "1"


class RecordingPublisher:
    """Stand-in for the real cmd_vel rclpy.Publisher: records Twists instead
    of putting them on the DDS bus."""

    def __init__(self):
        self.published = []

    def publish(self, msg):
        self.published.append(msg)


class FakePipeline:
    """Stand-in for FollowPipeline: returns canned StepResults (or raises) in
    order, and records the (now, frame) it was called with -- enough to
    prove the node calls it at most once per tick and never recomputes a
    Command itself."""

    def __init__(self, results):
        self._results = list(results)
        self.calls = []
        self.closed = False

    def step_frame(self, now, frame):
        self.calls.append((now, frame))
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def close(self):
        self.closed = True


class FakeCamera:
    """Stand-in for RealSenseDepth: poll() returns a fixed frame, or raises."""

    def __init__(self, frame_or_error=None):
        self._frame_or_error = frame_or_error
        self.polled = 0
        self.stopped = False

    def poll(self, timeout_ms=None):
        self.polled += 1
        if isinstance(self._frame_or_error, Exception):
            raise self._frame_or_error
        return self._frame_or_error

    def stop(self):
        self.stopped = True


def _frame(now=1.0):
    return SimpleNamespace(color="a frame", timestamp_s=now)


def _step_result(linear_x=0.0, angular_z=0.0):
    return StepResult(
        state=State.FOLLOWING,
        target_id=1,
        target=None,
        distance_m=1.5,
        command=Command(linear_x=linear_x, angular_z=angular_z),
        watchdog_tripped=False,
    )


def _fresh_odometry_msg():
    return SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        )
    )


def _build_node(pipeline, camera, odometry_timeout_s=0.5, command_timeout_s=0.5):
    odometry = Ros2OdometryProvider(timeout_s=odometry_timeout_s)
    node = PersonFollowerNode(
        pipeline=pipeline,
        camera=camera,
        odometry_provider=odometry,
        node_name=f"test_person_follower_{id(pipeline)}",
    )
    node._cmd_pub = RecordingPublisher()
    node._command_watchdog.timeout_s = command_timeout_s
    return node, odometry


# --- odomety staleness: the ROS2-layer safe stop (section 22) --------------

def test_tick_with_stale_odometry_publishes_zero_and_never_calls_the_pipeline():
    pipeline = FakePipeline([])
    camera = FakeCamera(_frame())
    node, _odometry = _build_node(pipeline, camera)
    try:
        node._tick()
        published = node._cmd_pub.published
        assert len(published) == 1
        assert published[0].linear.x == 0.0 and published[0].angular.z == 0.0
        assert pipeline.calls == []  # the algorithm never ran, on purpose
        assert camera.polled == 0
    finally:
        node.destroy_node()


def test_tick_with_fresh_odometry_runs_the_pipeline_once_and_publishes_its_command():
    pipeline = FakePipeline([_step_result(linear_x=0.3, angular_z=-0.1)])
    camera = FakeCamera(_frame(now=42.0))
    node, odometry = _build_node(pipeline, camera)
    try:
        odometry.update_from_msg(_fresh_odometry_msg())
        node._tick()
        assert len(pipeline.calls) == 1
        assert pipeline.calls[0][0] == 42.0
        published = node._cmd_pub.published
        assert len(published) == 1
        assert published[0].linear.x == pytest.approx(0.3)
        assert published[0].angular.z == pytest.approx(-0.1)
    finally:
        node.destroy_node()


# --- WAITING must survive the transport layer unmodified (section 14) -----

def test_tick_publishes_zero_linear_nonzero_angular_unchanged_for_waiting_like_command():
    pipeline = FakePipeline([_step_result(linear_x=0.0, angular_z=0.4)])
    camera = FakeCamera(_frame())
    node, odometry = _build_node(pipeline, camera)
    try:
        odometry.update_from_msg(_fresh_odometry_msg())
        node._tick()
        published = node._cmd_pub.published[0]
        assert published.linear.x == 0.0
        assert published.angular.z == pytest.approx(0.4)
    finally:
        node.destroy_node()


# --- camera and pipeline failures must fail safe (section 23) --------------

def test_tick_with_camera_failure_publishes_zero():
    pipeline = FakePipeline([])
    camera = FakeCamera(DepthError("camera stalled"))
    node, odometry = _build_node(pipeline, camera)
    try:
        odometry.update_from_msg(_fresh_odometry_msg())
        node._tick()
        published = node._cmd_pub.published
        assert len(published) == 1
        assert published[0].linear.x == 0.0 and published[0].angular.z == 0.0
        assert pipeline.calls == []
    finally:
        node.destroy_node()


def test_tick_with_pipeline_exception_publishes_zero_instead_of_crashing():
    pipeline = FakePipeline([RuntimeError("perception blew up")])
    camera = FakeCamera(_frame())
    node, odometry = _build_node(pipeline, camera)
    try:
        odometry.update_from_msg(_fresh_odometry_msg())
        node._tick()  # must not raise
        published = node._cmd_pub.published
        assert len(published) == 1
        assert published[0].linear.x == 0.0 and published[0].angular.z == 0.0
    finally:
        node.destroy_node()


# --- command timeout: catches a stalled control loop (section 23) ----------

def test_command_watchdog_publishes_zero_once_the_last_publish_is_stale():
    pipeline = FakePipeline([])
    camera = FakeCamera(_frame())
    node, _odometry = _build_node(pipeline, camera, command_timeout_s=0.05)
    try:
        stale_reference = time.monotonic() - 100.0
        node._command_watchdog.touch(now=stale_reference)
        node._check_command_watchdog()
        published = node._cmd_pub.published
        assert len(published) == 1
        assert published[0].linear.x == 0.0 and published[0].angular.z == 0.0
    finally:
        node.destroy_node()


def test_command_watchdog_does_nothing_while_publishes_are_fresh():
    pipeline = FakePipeline([])
    camera = FakeCamera(_frame())
    node, _odometry = _build_node(pipeline, camera, command_timeout_s=5.0)
    try:
        node._command_watchdog.touch()  # just published, e.g. by a real tick
        node._check_command_watchdog()
        assert node._cmd_pub.published == []
    finally:
        node.destroy_node()


# --- shutdown safety (section 24) ------------------------------------------

def test_shutdown_publishes_zero_stops_the_camera_and_closes_the_pipeline():
    pipeline = FakePipeline([])
    camera = FakeCamera(_frame())
    node, _odometry = _build_node(pipeline, camera)
    try:
        node.shutdown()
        published = node._cmd_pub.published
        assert len(published) == 1
        assert published[0].linear.x == 0.0 and published[0].angular.z == 0.0
        assert camera.stopped is True
        assert pipeline.closed is True
    finally:
        node.destroy_node()


def test_shutdown_is_idempotent():
    pipeline = FakePipeline([])
    camera = FakeCamera(_frame())
    node, _odometry = _build_node(pipeline, camera)
    try:
        node.shutdown()
        node.shutdown()
        assert len(node._cmd_pub.published) == 1  # not published twice
    finally:
        node.destroy_node()


def test_shutdown_prevents_further_ticks_from_publishing():
    pipeline = FakePipeline([_step_result(linear_x=0.5)])
    camera = FakeCamera(_frame())
    node, odometry = _build_node(pipeline, camera)
    try:
        odometry.update_from_msg(_fresh_odometry_msg())
        node.shutdown()
        node._cmd_pub.published.clear()
        node._tick()
        assert node._cmd_pub.published == []
        assert pipeline.calls == []
    finally:
        node.destroy_node()
