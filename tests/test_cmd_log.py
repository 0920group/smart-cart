"""runner --cmd-log（O2）：bridge 逐筆記錄實際送出的指令、odom 狀態、publish 耗時與停頓。

假的 publisher 與時鐘，不 import rclpy。旗標關閉（沒給 logger）時 bridge 的行為與記錄
加入之前相同，由 tests/test_runner_ros2.py 既有的測試涵蓋；這裡另外確認不建立執行緒、
不產生檔案。
"""
import csv
import threading
import types

import pytest

from follow import runner as R
from follow.ros2.bridge import CommandBridge
from follow.ros2.cmd_log import FIELDS, CmdLogger
from follow.ros2.provider import Ros2OdometryProvider


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class ListLogger:
    def __init__(self):
        self.rows = []

    def log(self, row):
        self.rows.append(row)
        return True


def make(stale=False, publish_cost=0.0, snapshot=None):
    clock = Clock()
    sent = []
    state = {"stale": stale}

    def publish(lin, ang):
        clock.t += publish_cost          # 模擬 publish() 被 DDS 卡住
        sent.append((lin, ang))

    log = ListLogger()
    b = CommandBridge(publish, max_linear=0.22, max_angular=1.2,
                      odom_is_stale=lambda: state["stale"], clock=clock, logger=log,
                      odom_snapshot=snapshot or (lambda: (0.05, 1.0, 2.0, 0.3, 0.1, -0.2)))
    return b, sent, clock, state, log


def test_main_row_records_request_sent_and_odom():
    b, sent, clock, _, log = make()
    b.publish_command(0.5, -3.0, frame_number=42)
    (row,) = log.rows
    assert row["source"] == "main" and row["frame_number"] == 42
    assert (row["req_linear"], row["req_angular"]) == (0.5, -3.0)
    assert (row["sent_linear"], row["sent_angular"]) == (0.22, -1.2)
    assert row["odom_gated"] is False and row["zero_reason"] is None
    assert (row["odom_age_s"], row["odom_x"], row["odom_y"], row["odom_yaw"],
            row["odom_linear"], row["odom_angular"]) == (0.05, 1.0, 2.0, 0.3, 0.1, -0.2)
    assert sent == [(0.22, -1.2)]


def test_odom_stale_row_is_gated_and_sent_zero():
    b, sent, _, state, log = make(stale=True)
    b.publish_command(0.2, 0.4)
    row = log.rows[-1]
    assert row["odom_gated"] is True
    assert row["zero_reason"] == "odom_stale"
    assert (row["sent_linear"], row["sent_angular"]) == (0.0, 0.0)
    assert sent[-1] == (0.0, 0.0)


def test_blocked_publish_duration_is_recorded():
    b, _, _, _, log = make(publish_cost=0.8)
    b.publish_command(0.1, 0.1)
    assert log.rows[-1]["publish_s"] == pytest.approx(0.8)
    b.watchdog_tick()                               # 0.8 s 沒有新指令 → 看門狗也記到耗時
    wd = log.rows[-1]
    assert wd["source"] == "watchdog" and wd["zero_reason"] == "command_timeout"
    assert wd["publish_s"] == pytest.approx(0.8)


def test_stall_event_between_main_commands():
    b, _, clock, _, log = make()
    b.publish_command(0.1, 0.0, frame_number=1)
    clock.t += 0.4
    b.publish_command(0.1, 0.0, frame_number=2)
    assert [r["source"] for r in log.rows] == ["main", "main"]   # 0.4 s 不算停頓
    clock.t += 0.9
    b.publish_command(0.1, 0.0, frame_number=3)
    stall = [r for r in log.rows if r["source"] == "stall"]
    assert len(stall) == 1
    assert stall[0]["stall_s"] == pytest.approx(0.9) and stall[0]["frame_number"] == 3


def test_row_counts_match_bridge_stats():
    b, _, clock, state, log = make()
    seq = [(0.1, 0.0, False), (0.0, 0.0, False), (0.2, 0.3, True), (0.0, 0.5, False),
           (0.1, 0.1, True), (0.0, 0.0, True), (0.05, 0.0, False)]
    for lin, ang, stale in seq:
        state["stale"] = stale
        b.publish_command(lin, ang)
        clock.t += 0.05
        b.watchdog_tick()                           # 里程計過期時看門狗也會送零
    main = [r for r in log.rows if r["source"] == "main"]
    nonzero = [r for r in main if r["sent_linear"] != 0.0 or r["sent_angular"] != 0.0]
    assert len(main) == b.stats.commands == len(seq)
    assert len(nonzero) == b.stats.nonzero
    assert sum(r["odom_gated"] for r in main) == b.stats.odom_gated == 3
    assert len([r for r in log.rows if r["source"] == "watchdog"]) == b.stats.watchdog_zero


def test_shutdown_zeros_are_logged():
    b, _, _, _, log = make()
    b.shutdown_zero(sleep=lambda s: None)
    assert [r["source"] for r in log.rows] == ["shutdown"] * 5


def test_no_logger_means_no_extra_clock_calls():
    """旗標關閉：publish_command 只讀一次時鐘（與加入記錄之前相同）。"""
    calls = []

    def clock():
        calls.append(1)
        return 1.0

    b = CommandBridge(lambda *a: None, max_linear=0.22, max_angular=1.2,
                      odom_is_stale=lambda: False, clock=clock)
    b.publish_command(0.1, 0.1)
    assert len(calls) == 1


def test_cmd_logger_writes_csv_in_background(tmp_path):
    lg = CmdLogger(str(tmp_path))
    lg.log({"source": "main", "t_mono": 1.5, "frame_number": 7, "req_linear": 0.1,
            "sent_linear": 0.1, "odom_gated": False})
    lg.close()
    with open(tmp_path / "cmd_log.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == FIELDS
    assert rows[0]["source"] == "main" and rows[0]["frame_number"] == "7"
    assert rows[0]["odom_gated"] == "0" and rows[0]["odom_age_s"] == ""
    assert lg.stats()["written"] == 1 and lg.stats()["dropped_queue_full"] == 0


def test_cmd_logger_drops_when_queue_full(tmp_path):
    gate = threading.Event()

    class Blocked(CmdLogger):            # 背景執行緒先不消化佇列，確定會滿
        def _work(self):
            gate.wait(5.0)
            super()._work()

    lg = Blocked(str(tmp_path), queue_max=2)
    results = [lg.log({"source": "main"}) for _ in range(6)]
    assert results == [True, True, False, False, False, False]
    assert lg.stats()["dropped_queue_full"] == 4
    gate.set()
    lg.close()
    assert lg.stats()["written"] == 2


def test_provider_snapshot_has_twist():
    p = Ros2OdometryProvider(timeout_s=0.5)
    assert p.snapshot(now=1.0)[0] is None                    # 從未收到
    v3 = lambda **k: types.SimpleNamespace(**{"x": 0.0, "y": 0.0, "z": 0.0, **k})
    msg = types.SimpleNamespace(
        pose=types.SimpleNamespace(pose=types.SimpleNamespace(
            position=v3(x=1.0, y=2.0), orientation=types.SimpleNamespace(x=0, y=0, z=0, w=1))),
        twist=types.SimpleNamespace(twist=types.SimpleNamespace(linear=v3(x=0.2),
                                                                angular=v3(z=-0.4))))
    p.update_from_msg(msg, now=10.0)
    age, x, y, yaw, lin, ang = p.snapshot(now=10.25)
    assert (age, x, y, yaw, lin, ang) == (pytest.approx(0.25), 1.0, 2.0, 0.0, 0.2, -0.4)


def test_flag_off_creates_no_thread_and_no_file(tmp_path, monkeypatch):
    """--cmd-log 沒給：parse 為 False；沒有 --ros2 時給了就拒絕（exit 2），不建檔、不開執行緒。"""
    args = R.parse_args(["--bag", "x.db3", "--out-dir", str(tmp_path), "--detector", "d"])
    assert args.cmd_log is False
    before = {t.name for t in threading.enumerate()}
    rc = R.main(["--bag", "x.db3", "--out-dir", str(tmp_path / "o"), "--detector", "d", "--cmd-log"])
    assert rc == 2
    assert not (tmp_path / "o").exists()
    assert "follow-cmd-log" not in {t.name for t in threading.enumerate()} - before


# --- runner 端到端（沿用 test_runner_ros2 的假 ROS 連結，不 import rclpy）-------------------
from test_runner_ros2 import FakeLink, Src, _main, fake_ros  # noqa: E402,F401


def test_runner_ros2_without_flag_writes_no_cmd_log(fake_ros, tmp_path):
    fake_ros(Src())
    code, out, meta = _main(tmp_path, "--max-seconds", "0.3")
    assert code == 0
    assert not (out / "cmd_log.csv").exists()
    assert "cmd_log" not in meta
    assert "follow-cmd-log" not in {t.name for t in threading.enumerate()}


def test_runner_ros2_with_flag_logs_every_send(fake_ros, tmp_path):
    fake_ros(Src())
    code, out, meta = _main(tmp_path, "--max-seconds", "0.3", "--cmd-log")
    assert code == 0
    with open(out / "cmd_log.csv") as fh:
        rows = list(csv.DictReader(fh))
    stats = meta["ros2"]["stats"]
    main = [r for r in rows if r["source"] == "main"]
    assert len(main) == stats["commands"] == meta["frames"]
    assert sum(1 for r in main if float(r["sent_linear"]) != 0 or float(r["sent_angular"]) != 0) \
        == stats["nonzero"]
    assert sum(int(r["odom_gated"]) for r in main) == stats["odom_gated"]
    assert len([r for r in rows if r["source"] == "shutdown"]) == stats["shutdown_zero"] == 5
    assert [r["frame_number"] for r in main] == [str(i) for i in range(1, len(main) + 1)]
    assert meta["cmd_log"]["enabled"] is True and meta["cmd_log"]["dropped_queue_full"] == 0


# --- obstacle_r1 項目 F：車上 guard 狀態 ----------------------------------------------------
GUARD = {"obstacle_guard_enabled": True, "scan_age_s": 0.12, "nearest_front_m": 0.55, "action": "slow"}


def test_guard_columns_present_in_header():
    assert FIELDS[-5:] == ["guard_msg_age_s", "guard_enabled", "guard_scan_age_s",
                           "guard_nearest_front_m", "guard_action"]


def test_bridge_logs_guard_snapshot():
    clock = Clock()
    log = ListLogger()
    b = CommandBridge(lambda a, c: None, max_linear=0.22, max_angular=1.2, odom_is_stale=lambda: False,
                      clock=clock, logger=log, guard_snapshot=lambda: (GUARD, 0.08))
    b.publish_command(0.1, 0.0)
    row = log.rows[0]
    assert (row["guard_msg_age_s"], row["guard_enabled"], row["guard_scan_age_s"],
            row["guard_nearest_front_m"], row["guard_action"]) == (0.08, True, 0.12, 0.55, "slow")


@pytest.mark.parametrize("snap", [None, lambda: None, lambda: 1 / 0])
def test_bridge_guard_snapshot_missing_or_broken_leaves_blank(snap):
    log = ListLogger()
    sent = []
    b = CommandBridge(lambda a, c: sent.append((a, c)), max_linear=0.22, max_angular=1.2,
                      odom_is_stale=lambda: False, clock=Clock(), logger=log, guard_snapshot=snap)
    b.publish_command(0.1, 0.2)
    assert sent == [(0.1, 0.2)]
    row = log.rows[0]
    assert all(row[k] is None for k in FIELDS[-5:])


def test_runner_without_cmd_log_does_not_subscribe_guard(fake_ros, tmp_path):
    fake_ros(Src())
    code, out, meta = _main(tmp_path, "--max-seconds", "0.3")
    assert code == 0 and FakeLink.instances[-1].status_topic is None
    assert meta["ros2"]["guard_status_topic"] is None


def test_runner_cmd_log_subscribes_guard_and_writes_columns(fake_ros, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeLink, "guard", (GUARD, 0.05))
    fake_ros(Src())
    code, out, meta = _main(tmp_path, "--max-seconds", "0.3", "--cmd-log")
    assert code == 0 and FakeLink.instances[-1].status_topic == "/cmd_vel_guard/status"
    with open(out / "cmd_log.csv") as fh:
        rows = list(csv.DictReader(fh))
    main = [r for r in rows if r["source"] == "main"]
    assert main and all(r["guard_action"] == "slow" and r["guard_enabled"] == "1" for r in main)
    assert all(float(r["guard_nearest_front_m"]) == 0.55 for r in main)
