"""runner --ros2：發布邏輯（follow/ros2/bridge.py）、各種結束方式都送零、上限檢查，
以及一個真的 rclpy 整合測試。

整合測試只在隔離的 DDS 網路上跑：子行程固定 ROS_DOMAIN_ID=77、ROS_LOCALHOST_ONLY=1，
子行程裡的腳本自己也會檢查這兩個值，不符就拒絕執行。絕不在 domain 30 發布任何東西。
"""
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeScorer
from follow import runner as R
from follow.geometry import RobotPose
from follow.odometry import OdometryProvider
from follow.ros2.bridge import CommandBridge

REPO = Path(__file__).resolve().parents[1]


# --- bridge：假的 publisher 與時鐘 -------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make_bridge(stale=False, **kw):
    sent = []
    clock = Clock()
    state = {"stale": stale}
    b = CommandBridge(lambda lin, ang: sent.append((lin, ang)), max_linear=0.22, max_angular=1.2,
                      odom_is_stale=lambda: state["stale"], clock=clock, **kw)
    return b, sent, clock, state


def test_command_is_clamped_to_limits():
    b, sent, _, _ = make_bridge()
    assert b.publish_command(0.5, -3.0) == (0.22, -1.2)
    assert b.publish_command(0.1, 0.3) == (0.1, 0.3)
    assert sent == [(0.22, -1.2), (0.1, 0.3)]


def test_watchdog_zero_when_main_loop_is_quiet():
    b, sent, clock, _ = make_bridge()
    assert b.watchdog_tick() == "command_timeout"          # 從未有指令
    b.publish_command(0.1, 0.2)
    clock.t += 0.29
    assert b.watchdog_tick() is None
    clock.t += 0.02                                          # 0.31 s 沒有新指令
    assert b.watchdog_tick() == "command_timeout"
    assert sent[-1] == (0.0, 0.0)


def test_watchdog_zero_when_odometry_is_stale():
    b, sent, clock, state = make_bridge()
    b.publish_command(0.1, 0.2)
    state["stale"] = True
    assert b.watchdog_tick() == "odom_stale"
    assert sent[-1] == (0.0, 0.0)
    # 主迴圈的指令在里程計過期時也改送零，不會和看門狗互相覆蓋
    assert b.publish_command(0.2, 0.5) == (0.0, 0.0)
    assert b.stats.odom_gated == 1


def test_shutdown_sends_five_zeros_once():
    b, sent, _, _ = make_bridge()
    b.publish_command(0.2, 0.1)
    naps = []
    b.shutdown_zero(sleep=naps.append)
    assert sent[-5:] == [(0.0, 0.0)] * 5 and len(sent) == 6
    assert naps == [0.02] * 4
    b.shutdown_zero(sleep=naps.append)                      # 冪等
    assert len(sent) == 6
    assert b.publish_command(0.2, 0.1) == (0.0, 0.0) and len(sent) == 6
    assert b.watchdog_tick() is None


def test_no_publish_never_publishes():
    b, sent, _, _ = make_bridge(no_publish=True)
    b.publish_command(0.2, 0.1)
    b.watchdog_tick()
    b.shutdown_zero(sleep=lambda s: None)
    assert sent == []
    assert b.stats.commands == 1


def test_watchdog_thread_runs_at_20_hz():
    sent = []
    b = CommandBridge(lambda l, a: sent.append((l, a)), max_linear=0.22, max_angular=1.2,
                      odom_is_stale=lambda: False)
    b.start_watchdog(20.0)
    time.sleep(0.33)
    b.stop_watchdog()
    assert 4 <= len(sent) <= 8 and set(sent) == {(0.0, 0.0)}


# --- runner main：假的 ROS link，各種結束方式 ----------------------------------------------
INTR = R.Intrinsics(width=1280, height=720, fx=900.0, fy=900.0, ppx=640.0, ppy=360.0)


class FreshOdometry(OdometryProvider):
    def get_pose(self, now):
        return RobotPose(0.0, 0.0, 0.0, now)

    def is_stale(self, now=None):
        return False


class FakeLink:
    instances = []
    guard = None                             # 測試可以塞 (status dict, 訊息年齡)

    def __init__(self, cmd_topic, odom_topic, odom_timeout_s=0.5, node_name="x", status_topic=None):
        self.cmd_topic, self.odom_topic = cmd_topic, odom_topic
        self.status_topic = status_topic
        self.status_msgs = 0
        self.odometry = FreshOdometry()
        self.sent = []
        self.odom_msgs = 0
        self.published = 0
        self.closed_after = None
        FakeLink.instances.append(self)

    odom_timeout_s = 0.5

    def publish(self, lin, ang):
        self.sent.append((lin, ang))
        self.published += 1

    def guard_status(self):
        return self.guard

    def close(self):
        if self.closed_after is None:
            self.closed_after = len(self.sent)


class Src:
    def __init__(self, fail_on=None, exc=KeyboardInterrupt):
        self.i = 0
        self.fail_on, self.exc = fail_on, exc

    intrinsics = INTR
    depth_scale = 0.001
    timestamp_domain = "fake"
    finished = False

    def read(self):
        self.i += 1
        if self.fail_on is not None and self.i == self.fail_on:
            raise self.exc("boom") if self.exc is not KeyboardInterrupt else KeyboardInterrupt
        return R.SourceFrame(now=(self.i - 1) / 30.0, color_bgr=np.zeros((720, 1280, 3), np.uint8),
                             depth_m=np.full((720, 1280), 2.0, np.float32), intrinsics=INTR,
                             frame_number=self.i)

    def close(self):
        pass


@pytest.fixture
def fake_ros(monkeypatch):
    FakeLink.instances.clear()
    mod = types.ModuleType("follow.ros2.runner_link")
    mod.RunnerRos2Link = FakeLink
    monkeypatch.setitem(sys.modules, "follow.ros2.runner_link", mod)

    class Scorer(FakeScorer):
        class encoder:
            providers = ["Fake"]

    class Perc:
        def process(self, img):
            return []

    monkeypatch.setattr(R, "resolve_reid_onnx", lambda explicit=None: Path("fake.onnx"))
    monkeypatch.setattr(R, "build_scorer", lambda path, config: Scorer())
    monkeypatch.setattr(R, "build_perception", lambda detector: Perc())

    def use(src):
        monkeypatch.setattr(R, "LiveRealSenseSource", lambda: src)
    return use


def _main(tmp_path, *extra):
    out = tmp_path / "o"
    code = R.main(["--live", "--ros2", "--out-dir", str(out), "--detector", "x", *extra])
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else None
    return code, out, meta


def _assert_zeros_before_close(link):
    assert link.closed_after is not None
    assert link.sent[link.closed_after - 5:link.closed_after] == [(0.0, 0.0)] * 5
    assert len(link.sent) == link.closed_after, "關閉之後不能再發布"


def test_normal_end_sends_zeros_and_writes(fake_ros, tmp_path):
    fake_ros(Src())
    code, out, meta = _main(tmp_path, "--max-seconds", "0.5")
    assert code == 0
    link = FakeLink.instances[0]
    _assert_zeros_before_close(link)
    assert (out / "per_frame.csv").exists()
    r = meta["ros2"]
    assert r["enabled"] and r["cmd_topic"] == "/follow/cmd_vel" and r["odom_topic"] == "/odom"
    assert r["stats"]["commands"] == meta["frames"] and r["stats"]["shutdown_zero"] == 5
    assert meta["config"]["control_mode"] == "direct"
    assert "camera_pitch_deg" in meta["config"]


def test_ctrl_c_sends_zeros_and_writes(fake_ros, tmp_path):
    fake_ros(Src(fail_on=10))
    code, out, meta = _main(tmp_path)
    assert code == 130
    _assert_zeros_before_close(FakeLink.instances[0])
    assert meta["interrupted"] is True and meta["frames"] == 9


def test_exception_sends_zeros_and_writes(fake_ros, tmp_path):
    fake_ros(Src(fail_on=7, exc=ValueError))
    code, out, meta = _main(tmp_path)
    assert code == 1
    _assert_zeros_before_close(FakeLink.instances[0])
    assert meta["frames"] == 6 and "ValueError" in meta["error"]


def test_runner_error_sends_zeros_and_writes(fake_ros, tmp_path):
    fake_ros(Src(fail_on=5, exc=R.RunnerError))
    code, out, meta = _main(tmp_path)
    assert code == 4
    _assert_zeros_before_close(FakeLink.instances[0])
    assert meta["frames"] == 4


@pytest.mark.parametrize("flag,value", [("--max-linear", "0.3"), ("--max-angular", "1.5"),
                                        ("--max-linear", "-0.1")])
def test_limits_cannot_be_raised(fake_ros, tmp_path, flag, value):
    fake_ros(Src())
    code, out, meta = _main(tmp_path, flag, value, "--max-seconds", "0.2")
    assert code == 2
    assert not FakeLink.instances, "檢查要在建立 ROS2 node 之前"


def test_lower_limits_apply(fake_ros, tmp_path):
    fake_ros(Src())
    code, out, meta = _main(tmp_path, "--max-linear", "0.1", "--max-angular", "0.5", "--max-seconds", "0.2")
    assert code == 0
    assert meta["ros2"]["max_linear"] == 0.1 and meta["ros2"]["max_angular"] == 0.5
    assert meta["config"]["max_linear_ms"] == 0.1


def test_no_publish_publishes_nothing(fake_ros, tmp_path):
    fake_ros(Src())
    code, out, meta = _main(tmp_path, "--no-publish", "--max-seconds", "0.3")
    assert code == 0
    assert FakeLink.instances[0].sent == []
    assert meta["ros2"]["no_publish"] is True and meta["ros2"]["stats"]["commands"] == meta["frames"]


def test_without_ros2_flag_no_ros_modules(tmp_path):
    code = ("import sys; before=set(sys.modules); import follow.runner; "
            "print(sorted(m for m in set(sys.modules)-before if m.startswith(('rclpy','geometry_msgs','nav_msgs','follow.ros2'))))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "[]", out.stdout + out.stderr


# --- 真的 rclpy：隔離的 DDS（domain 77、localhost only）------------------------------------
INTEGRATION = textwrap.dedent(r'''
    import json, os, sys, threading, time
    assert os.environ.get("ROS_DOMAIN_ID") == "77", "拒絕執行：ROS_DOMAIN_ID 必須是 77"
    assert os.environ.get("ROS_LOCALHOST_ONLY") == "1", "拒絕執行：ROS_LOCALHOST_ONLY 必須是 1"
    import numpy as np
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    sys.path.insert(0, sys.argv[2])
    from follow import runner as R

    rclpy.init()
    helper = rclpy.create_node("test_helper")
    cmds, odoms_seen = [], []
    helper.create_subscription(Twist, "/follow/cmd_vel", lambda m: cmds.append((m.linear.x, m.angular.z)), 50)
    helper.create_subscription(Odometry, "/odom", lambda m: odoms_seen.append(
        (list(m.pose.covariance), list(m.twist.covariance), type(m.pose.covariance).__name__)), 50)
    pub = helper.create_publisher(Odometry, "/odom", 10)
    cov = np.arange(36, dtype=np.float64) * 0.5
    def publish_odom():
        msg = Odometry()
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_footprint"
        msg.pose.pose.orientation.w = 1.0
        msg.pose.covariance = cov
        msg.twist.covariance = cov[::-1].copy()
        pub.publish(msg)
    helper.create_timer(0.02, publish_odom)
    ex = SingleThreadedExecutor()
    ex.add_node(helper)
    threading.Thread(target=ex.spin, daemon=True).start()
    time.sleep(1.0)                                  # 讓 discovery 完成、odom 開始流動

    class Src:
        intrinsics = R.Intrinsics(width=1280, height=720, fx=900.0, fy=900.0, ppx=640.0, ppy=360.0)
        depth_scale = 0.001; timestamp_domain = "fake"; finished = False
        def __init__(self): self.i = 0
        def read(self):
            time.sleep(1 / 30)
            self.i += 1
            return R.SourceFrame(now=(self.i - 1) / 30.0, color_bgr=np.zeros((720, 1280, 3), np.uint8),
                                 depth_m=np.full((720, 1280), 2.0, np.float32), intrinsics=self.intrinsics,
                                 frame_number=self.i)
        def close(self): pass
    class Enc: providers = ["Fake"]
    class Scorer:
        encoder = Enc(); sample_count = 0
        def reset(self): pass
        def enroll(self, *a, **k): return True
        def score(self, *a, **k): return None
    class Perc:
        def process(self, img): return []
    R.resolve_reid_onnx = lambda explicit=None: "fake.onnx"
    R.build_scorer = lambda p, c: Scorer()
    R.build_perception = lambda d: Perc()
    R.LiveRealSenseSource = lambda: Src()
    out = sys.argv[1]
    code = R.main(["--live", "--ros2", "--out-dir", out, "--detector", "x", "--max-seconds", "2"])
    time.sleep(0.5)
    ex.shutdown(); helper.destroy_node(); rclpy.shutdown()
    meta = json.load(open(os.path.join(out, "meta.json")))
    pc, tc, tname = odoms_seen[-1] if odoms_seen else (None, None, None)
    print("RESULT " + json.dumps({
        "exit": code, "numpy": np.__version__, "frames": meta["frames"],
        "cmds": len(cmds), "all_zero": all(c == (0.0, 0.0) for c in cmds),
        "last5_zero": cmds[-5:] == [(0.0, 0.0)] * 5,
        "runner_odom_msgs": meta["ros2"]["odom_msgs"], "runner_published": meta["ros2"]["published"],
        "stats": meta["ros2"]["stats"], "odom_seen": len(odoms_seen),
        "pose_cov_ok": pc == cov.tolist(), "twist_cov_ok": tc == cov[::-1].tolist(), "cov_type": tname,
        "domain": os.environ["ROS_DOMAIN_ID"]}))
''')


def test_integration_real_rclpy_isolated_domain(tmp_path):
    pytest.importorskip("rclpy")
    script = tmp_path / "integration.py"
    script.write_text(INTEGRATION)
    env = dict(os.environ, ROS_DOMAIN_ID="77", ROS_LOCALHOST_ONLY="1", FOLLOW_ASSETS="")
    p = subprocess.run([sys.executable, str(script), str(tmp_path / "out"), str(REPO)],
                       env=env, capture_output=True, text=True, timeout=60)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
    assert p.returncode == 0 and line, p.stdout[-2000:] + p.stderr[-4000:]
    res = json.loads(line[len("RESULT "):])
    print(res)
    assert res["exit"] == 0 and res["domain"] == "77"
    assert res["cmds"] >= 30 and res["all_zero"] and res["last5_zero"]
    assert res["runner_odom_msgs"] > 50
    assert res["odom_seen"] > 50 and res["pose_cov_ok"] and res["twist_cov_ok"]


# --- 收尾流程：發布失敗、訊號、步驟失敗 ---------------------------------------------------------
# 實車 dry run 的崩潰：rclpy 預設的 SIGINT handler 先 shutdown 了 context，結束時送零就丟
# RCLError("Failed to publish: publisher's context is invalid")，per_frame.csv、meta.json 與影片
# 都沒寫出來。這裡用假的 link 重現「發布失敗」，確認檔案照寫、node 照關。
def test_bridge_shutdown_zero_survives_publish_errors():
    calls = []

    def publish(lin, ang):
        calls.append((lin, ang))
        raise RuntimeError("context is invalid")

    b = CommandBridge(publish, max_linear=0.22, max_angular=1.2, odom_is_stale=lambda: False)
    errors = b.shutdown_zero(sleep=lambda s: None)
    assert len(calls) == 5 and len(errors) == 5, "每一次都要嘗試，失敗不能中斷後面幾次"
    assert all("context is invalid" in e for e in errors)
    assert b.stats.shutdown_zero == 0
    assert b.shutdown_zero(sleep=lambda s: None) == [] and len(calls) == 5   # 冪等
    assert b.publish_command(0.2, 0.1) == (0.0, 0.0)


def _rcl_error(msg):
    ext = pytest.importorskip("rclpy._rclpy_pybind11")
    return ext.RCLError(msg)


PUBLISH_ERRORS = {
    "RuntimeError": lambda: RuntimeError("publisher's context is invalid"),
    "RCLError": lambda: _rcl_error("Failed to publish: publisher's context is invalid"),
}


class BreakingLink(FakeLink):
    """broken 之後每次 publish 都丟例外（模擬 context 已被 shutdown）；close 時記下當下輸出了哪些檔案。"""

    out_dir = None
    make_error = None

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.broken = False
        self.attempts_after_break = 0
        self.files_at_close = None

    def publish(self, lin, ang):
        if self.broken:
            self.attempts_after_break += 1
            raise BreakingLink.make_error()
        super().publish(lin, ang)

    def close(self):
        super().close()
        self.files_at_close = sorted(os.listdir(BreakingLink.out_dir))


class BreakThenStop(Src):
    """第 n 次 read：先讓 link 壞掉，再丟 exc（預設 KeyboardInterrupt）。"""

    def __init__(self, n, exc=KeyboardInterrupt):
        super().__init__()
        self.n, self.stop_exc = n, exc

    def read(self):
        if self.i + 1 == self.n:
            BreakingLink.instances[0].broken = True
            self.i += 1
            raise self.stop_exc() if self.stop_exc is KeyboardInterrupt else self.stop_exc("boom")
        return super().read()


@pytest.fixture
def breaking_ros(fake_ros, monkeypatch, tmp_path):
    mod = sys.modules["follow.ros2.runner_link"]
    monkeypatch.setattr(mod, "RunnerRos2Link", BreakingLink)
    BreakingLink.out_dir = str(tmp_path / "o")
    return fake_ros


def _video_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"cv2 打不開 {path}"
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def _csv_rows(path):
    import csv
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("err", sorted(PUBLISH_ERRORS))
def test_publish_error_at_shutdown_still_writes_everything(breaking_ros, tmp_path, err):
    BreakingLink.make_error = PUBLISH_ERRORS[err]
    breaking_ros(BreakThenStop(10))
    code, out, meta = _main(tmp_path, "--save-video")
    link = BreakingLink.instances[0]
    assert code == 130
    assert link.attempts_after_break == 5, "5 次零都要嘗試"
    assert link.closed_after is not None, "node 仍然要關閉（destroy node、rclpy shutdown）"
    # 順序：關閉 node 的時候，檔案已經寫好了
    assert {"per_frame.csv", "meta.json", "camera.mp4", "camera_frames.csv"} <= set(link.files_at_close)
    assert len(_csv_rows(out / "per_frame.csv")) == meta["frames"] == 9
    assert meta["interrupted"] is True and meta["stop_signal"] == "SIGINT"
    errs = meta["shutdown_errors"]
    assert len(errs) == 5 and all(err in e and "context is invalid" in e for e in errs)
    assert _video_frames(out / "camera.mp4") == len(_csv_rows(out / "camera_frames.csv")) >= 1


def test_exception_with_publish_error_keeps_exit_code(breaking_ros, tmp_path):
    BreakingLink.make_error = PUBLISH_ERRORS["RuntimeError"]
    breaking_ros(BreakThenStop(7, exc=ValueError))
    code, out, meta = _main(tmp_path)
    assert code == 1, "主迴圈的例外決定 exit code，收尾失敗不能蓋掉它"
    assert BreakingLink.instances[0].closed_after is not None
    assert meta["frames"] == 6 and "ValueError" in meta["error"] and meta["stop_signal"] is None
    assert len(meta["shutdown_errors"]) == 5
    assert (out / "per_frame.csv").exists()


def test_failing_step_does_not_block_later_steps(fake_ros, tmp_path):
    class BadClose(Src):
        def close(self):
            raise OSError("device gone")

    fake_ros(BadClose(fail_on=8))
    code, out, meta = _main(tmp_path)
    assert code == 130
    _assert_zeros_before_close(FakeLink.instances[0])
    assert len(_csv_rows(out / "per_frame.csv")) == 7
    assert meta["shutdown_errors"] == ["source_close: OSError('device gone')"]


def test_meta_records_close_errors(fake_ros, tmp_path):
    class BadLink(FakeLink):
        def close(self):
            super().close()
            raise RuntimeError("rclpy shutdown failed")

    sys.modules["follow.ros2.runner_link"].RunnerRos2Link = BadLink
    fake_ros(Src())
    code, out, meta = _main(tmp_path, "--max-seconds", "0.2")
    assert code == 7, "主迴圈正常結束、但收尾有步驟失敗：非零"
    assert meta["shutdown_errors"] == ["ros2_close: RuntimeError('rclpy shutdown failed')"]


@pytest.mark.parametrize("sig,code", [("SIGINT", 130), ("SIGTERM", 143)])
def test_signal_in_process_takes_the_same_shutdown_path(fake_ros, tmp_path, sig, code):
    import signal as S

    before = {s: S.getsignal(s) for s in (S.SIGINT, S.SIGTERM)}

    class Signalling(Src):
        def read(self):
            if self.i == 12:
                os.kill(os.getpid(), getattr(S, sig))
            return super().read()

    fake_ros(Signalling())
    rc, out, meta = _main(tmp_path)
    assert rc == code
    _assert_zeros_before_close(FakeLink.instances[0])
    assert meta["interrupted"] is True and meta["stop_signal"] == sig and meta["shutdown_errors"] == []
    assert (out / "per_frame.csv").exists()
    assert {s: S.getsignal(s) for s in before} == before, "結束後要還原原本的 signal handler"


def test_without_ros2_sigterm_handler_untouched(fake_ros, tmp_path):
    import signal as S

    seen = []

    class Peek(Src):
        def read(self):
            seen.append(S.getsignal(S.SIGTERM))
            return super().read()

    fake_ros(Peek())
    out = tmp_path / "o"
    assert R.main(["--live", "--out-dir", str(out), "--detector", "x", "--max-seconds", "0.1"]) == 0
    assert set(seen) == {S.SIG_DFL}
    meta = json.loads((out / "meta.json").read_text())
    assert "stop_signal" not in meta and "shutdown_errors" not in meta


# --- 真的 rclpy + 真的訊號：runner 與訂閱端是兩個獨立的子行程（domain 77、localhost only）------------
# 訂閱端另起一個行程，訊號才只打到 runner。runner 端把 FollowPipeline 的指令換成固定的非零值，
# 「最後收到的是 (0,0)」才代表收尾真的送了零，而不是本來就一直是零。
LISTENER = textwrap.dedent(r'''
    import json, os, sys, threading, time
    assert os.environ.get("ROS_DOMAIN_ID") == "77", "拒絕執行：ROS_DOMAIN_ID 必須是 77"
    assert os.environ.get("ROS_LOCALHOST_ONLY") == "1", "拒絕執行：ROS_LOCALHOST_ONLY 必須是 1"
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    ready, stop, result = sys.argv[1:4]
    rclpy.init()
    node = rclpy.create_node("test_listener")
    cmds = []
    node.create_subscription(Twist, "/follow/cmd_vel", lambda m: cmds.append((m.linear.x, m.angular.z)), 100)
    pub = node.create_publisher(Odometry, "/odom", 10)
    def odom():
        m = Odometry(); m.pose.pose.orientation.w = 1.0; pub.publish(m)
    node.create_timer(0.02, odom)
    ex = SingleThreadedExecutor(); ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    open(ready, "w").close()
    deadline = time.time() + 60
    while not os.path.exists(stop) and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.5)
    json.dump({"cmds": cmds, "domain": rclpy.get_default_context().get_domain_id()}, open(result, "w"))
    ex.shutdown(); node.destroy_node(); rclpy.shutdown()
''')

RUNNER_UNDER_SIGNAL = textwrap.dedent(r'''
    import os, sys, time
    from dataclasses import replace
    assert os.environ.get("ROS_DOMAIN_ID") == "77", "拒絕執行：ROS_DOMAIN_ID 必須是 77"
    assert os.environ.get("ROS_LOCALHOST_ONLY") == "1", "拒絕執行：ROS_LOCALHOST_ONLY 必須是 1"
    import numpy as np
    out, repo, started = sys.argv[1:4]
    sys.path.insert(0, repo)
    from follow import runner as R
    from follow.types import Command

    class Src:
        """測試替身：取代 LiveRealSenseSource（只在這個子行程裡替換，正式路徑不變）。"""
        intrinsics = R.Intrinsics(width=1280, height=720, fx=900.0, fy=900.0, ppx=640.0, ppy=360.0)
        depth_scale = 0.001; timestamp_domain = "fake"; finished = False
        def __init__(self): self.i = 0
        def read(self):
            time.sleep(1 / 30)
            self.i += 1
            if self.i == 45:
                open(started, "w").close()
            img = np.full((720, 1280, 3), (self.i * 7) % 255, np.uint8)
            return R.SourceFrame(now=(self.i - 1) / 30.0, color_bgr=img,
                                 depth_m=np.full((720, 1280), 2.0, np.float32),
                                 intrinsics=self.intrinsics, frame_number=self.i)
        def close(self): pass

    class Pipeline(R.FollowPipeline):
        def step(self, inp):
            return replace(super().step(inp), command=Command(linear_x=0.05, angular_z=0.2))

    class Enc: providers = ["Fake"]
    class Scorer:
        encoder = Enc(); sample_count = 0
        def reset(self): pass
        def enroll(self, *a, **k): return True
        def score(self, *a, **k): return None
    class Perc:
        def process(self, img): return []
    R.resolve_reid_onnx = lambda explicit=None: "fake.onnx"
    R.build_scorer = lambda p, c: Scorer()
    R.build_perception = lambda d: Perc()
    R.LiveRealSenseSource = lambda: Src()
    R.FollowPipeline = Pipeline
    sys.exit(R.main(["--live", "--ros2", "--save-video", "--out-dir", out, "--detector", "x"]))
''')


@pytest.mark.parametrize("sig,expected_code", [("SIGINT", 130), ("SIGTERM", 143)])
def test_integration_signal_sends_zero_and_writes(tmp_path, sig, expected_code):
    import signal as S

    pytest.importorskip("rclpy")
    env = dict(os.environ, ROS_DOMAIN_ID="77", ROS_LOCALHOST_ONLY="1", FOLLOW_ASSETS="")
    (tmp_path / "listener.py").write_text(LISTENER)
    (tmp_path / "runner.py").write_text(RUNNER_UNDER_SIGNAL)
    ready, stop, result = tmp_path / "ready", tmp_path / "stop", tmp_path / "result.json"
    started, out = tmp_path / "started", tmp_path / "out"

    def wait_for(path, timeout):
        deadline = time.time() + timeout
        while not path.exists() and time.time() < deadline:
            time.sleep(0.05)
        return path.exists()

    listener = subprocess.Popen([sys.executable, str(tmp_path / "listener.py"), str(ready), str(stop), str(result)],
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    runner = None
    try:
        assert wait_for(ready, 20), listener.stderr.read() if listener.poll() is not None else "listener 沒有就緒"
        runner = subprocess.Popen([sys.executable, str(tmp_path / "runner.py"), str(out), str(REPO), str(started)],
                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert wait_for(started, 30), "runner 沒有開始處理幀"
        time.sleep(0.5)
        runner.send_signal(getattr(S, sig))
        r_out, r_err = runner.communicate(timeout=30)
        stop.touch()
        listener.communicate(timeout=30)
    finally:
        for p in (runner, listener):
            if p is not None and p.poll() is None:
                p.kill()
    assert runner.returncode == expected_code, r_out[-2000:] + r_err[-4000:]
    assert "context is invalid" not in r_err, r_err[-4000:]
    res = json.loads(result.read_text())
    cmds = [tuple(c) for c in res["cmds"]]
    assert res["domain"] == 77
    assert (0.05, 0.2) in cmds, "收尾之前應該收到過非零指令，否則這個測試沒有意義"
    assert cmds[-1] == (0.0, 0.0), f"最後一則不是零：{cmds[-8:]}"
    assert cmds[-5:] == [(0.0, 0.0)] * 5
    meta = json.loads((out / "meta.json").read_text())
    assert meta["interrupted"] is True and meta["stop_signal"] == sig
    assert meta["shutdown_errors"] == []
    assert meta["ros2"]["ros_domain_id"] == "77"
    rows = _csv_rows(out / "per_frame.csv")
    assert len(rows) == meta["frames"] >= 45
    idx = _csv_rows(out / "camera_frames.csv")
    assert _video_frames(out / "camera.mp4") == len(idx) == meta["save_video"]["saved"] >= 1


# --- --dry-cmd：速度指令改發到 /follow/dry_cmd_vel，車上的 guard 不訂閱它 --------------------------
def test_dry_cmd_argument_defaults_off():
    args = R.parse_args(["--live", "--out-dir", "o", "--detector", "x"])
    assert args.dry_cmd is False and args.cmd_topic == "/follow/cmd_vel"
    assert R.parse_args(["--live", "--out-dir", "o", "--detector", "x", "--dry-cmd"]).dry_cmd is True


def test_dry_cmd_topic_and_meta(fake_ros, tmp_path, capsys):
    fake_ros(Src())
    code, _, meta = _main(tmp_path, "--dry-cmd", "--max-seconds", "0.2")
    assert code == 0
    link = FakeLink.instances[-1]
    assert link.cmd_topic == "/follow/dry_cmd_vel"
    assert meta["dry_cmd"] is True and meta["ros2"]["cmd_topic"] == "/follow/dry_cmd_vel"
    assert "乾跑模式：指令不會送到底盤" in capsys.readouterr().out
    # 其他行為不變：照常發布、結束照常送零
    assert meta["ros2"]["no_publish"] is False and meta["ros2"]["published"] == len(link.sent) > 0
    _assert_zeros_before_close(link)


def test_without_dry_cmd_meta_and_output_unchanged(fake_ros, tmp_path, capsys):
    fake_ros(Src())
    code, _, meta = _main(tmp_path, "--max-seconds", "0.2")
    assert code == 0
    assert FakeLink.instances[-1].cmd_topic == "/follow/cmd_vel"
    assert "dry_cmd" not in meta
    assert "乾跑" not in capsys.readouterr().out


def test_dry_cmd_refuses_other_cmd_topic(fake_ros, tmp_path, capsys):
    """明確指向別的 topic 就拒絕，不能讓乾跑悄悄送到底盤。"""
    fake_ros(Src())
    code, _, _ = _main(tmp_path, "--dry-cmd", "--cmd-topic", "/cmd_vel")
    assert code == 2 and "--dry-cmd" in capsys.readouterr().err
    assert FakeLink.instances == []


def test_dry_cmd_requires_ros2(tmp_path, capsys):
    code = R.main(["--live", "--out-dir", str(tmp_path / "o"), "--detector", "x", "--dry-cmd"])
    assert code == 2 and "--ros2" in capsys.readouterr().err


def test_dry_cmd_keeps_cmd_log(fake_ros, tmp_path):
    fake_ros(Src())
    code, out, meta = _main(tmp_path, "--dry-cmd", "--cmd-log", "--max-seconds", "0.2")
    assert code == 0 and meta["dry_cmd"] is True and meta["cmd_log"]["written"] > 0
    assert "main" in (out / "cmd_log.csv").read_text()


DRY_INTEGRATION = textwrap.dedent(r'''
    import json, os, sys, threading, time
    assert os.environ.get("ROS_DOMAIN_ID") == "77", "拒絕執行：ROS_DOMAIN_ID 必須是 77"
    assert os.environ.get("ROS_LOCALHOST_ONLY") == "1", "拒絕執行：ROS_LOCALHOST_ONLY 必須是 1"
    import numpy as np
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    sys.path.insert(0, sys.argv[2])
    from follow import runner as R

    rclpy.init()
    helper = rclpy.create_node("test_helper")
    guard_side, dry_side = [], []
    helper.create_subscription(Twist, "/follow/cmd_vel", lambda m: guard_side.append(m.linear.x), 50)
    helper.create_subscription(Twist, "/follow/dry_cmd_vel", lambda m: dry_side.append(m.linear.x), 50)
    pub = helper.create_publisher(Odometry, "/odom", 10)
    def publish_odom():
        msg = Odometry(); msg.pose.pose.orientation.w = 1.0; pub.publish(msg)
    helper.create_timer(0.02, publish_odom)
    ex = SingleThreadedExecutor(); ex.add_node(helper)
    threading.Thread(target=ex.spin, daemon=True).start()
    time.sleep(1.0)

    counts = []
    class Src:
        intrinsics = R.Intrinsics(width=1280, height=720, fx=900.0, fy=900.0, ppx=640.0, ppy=360.0)
        depth_scale = 0.001; timestamp_domain = "fake"; finished = False
        def __init__(self): self.i = 0
        def read(self):
            time.sleep(1 / 30)
            self.i += 1
            if self.i == 30:   # runner 正在跑的時候數發布者
                counts.append((helper.count_publishers("/follow/cmd_vel"),
                               helper.count_publishers("/follow/dry_cmd_vel")))
            return R.SourceFrame(now=(self.i - 1) / 30.0, color_bgr=np.zeros((720, 1280, 3), np.uint8),
                                 depth_m=np.full((720, 1280), 2.0, np.float32), intrinsics=self.intrinsics,
                                 frame_number=self.i)
        def close(self): pass
    class Enc: providers = ["Fake"]
    class Scorer:
        encoder = Enc(); sample_count = 0
        def reset(self): pass
        def enroll(self, *a, **k): return True
        def score(self, *a, **k): return None
    class Perc:
        def process(self, img): return []
    R.resolve_reid_onnx = lambda explicit=None: "fake.onnx"
    R.build_scorer = lambda p, c: Scorer()
    R.build_perception = lambda d: Perc()
    R.LiveRealSenseSource = lambda: Src()
    out = sys.argv[1]
    code = R.main(["--live", "--ros2", "--dry-cmd", "--out-dir", out, "--detector", "x", "--max-seconds", "2"])
    time.sleep(0.5)
    ex.shutdown(); helper.destroy_node(); rclpy.shutdown()
    meta = json.load(open(os.path.join(out, "meta.json")))
    print("RESULT " + json.dumps({"exit": code, "counts": counts, "guard_side": len(guard_side),
                                  "dry_side": len(dry_side), "dry_cmd": meta.get("dry_cmd"),
                                  "topic": meta["ros2"]["cmd_topic"], "domain": os.environ["ROS_DOMAIN_ID"]}))
''')


def test_integration_dry_cmd_no_publisher_on_guard_topic(tmp_path):
    """真的 rclpy（domain 77、localhost only）：開 --dry-cmd 時 /follow/cmd_vel 沒有發布者。"""
    pytest.importorskip("rclpy")
    script = tmp_path / "dry_integration.py"
    script.write_text(DRY_INTEGRATION)
    env = dict(os.environ, ROS_DOMAIN_ID="77", ROS_LOCALHOST_ONLY="1", FOLLOW_ASSETS="")
    p = subprocess.run([sys.executable, str(script), str(tmp_path / "out"), str(REPO)],
                       env=env, capture_output=True, text=True, timeout=60)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
    assert p.returncode == 0 and line, p.stdout[-2000:] + p.stderr[-4000:]
    res = json.loads(line[len("RESULT "):])
    print(res)
    assert res["exit"] == 0 and res["domain"] == "77"
    assert res["counts"] == [[0, 1]]            # /follow/cmd_vel 0 個、/follow/dry_cmd_vel 1 個
    assert res["guard_side"] == 0 and res["dry_side"] > 10
    assert res["dry_cmd"] is True and res["topic"] == "/follow/dry_cmd_vel"
