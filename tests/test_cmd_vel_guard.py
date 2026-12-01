"""tools/robot/cmd_vel_guard.py 的判斷邏輯（GuardLogic），假時鐘，不需要 rclpy。"""
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cmd_vel_guard", REPO / "tools/robot/cmd_vel_guard.py")
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)

DT = 1.0 / guard.RATE_HZ


def run_ticks(logic, t0, t1):
    out = []
    k = 0
    while True:
        t = t0 + k * DT
        if t > t1 + 1e-9:
            return out
        out.append((round(t, 4), logic.tick(t)))
        k += 1


def test_never_received_publishes_nothing():
    logic = guard.GuardLogic()
    assert all(o is None for _, o in run_ticks(logic, 0.0, 3.0))


def test_forwards_and_clamps():
    logic = guard.GuardLogic()
    logic.on_command(0.5, -2.0, 10.0)
    assert logic.tick(10.05) == (0.22, -1.2)
    logic.on_command(0.1, 0.3, 10.1)
    assert logic.tick(10.15) == (0.1, 0.3)


def test_timeout_zero_for_one_second_then_release():
    logic = guard.GuardLogic()
    logic.on_command(0.2, 0.4, 0.0)
    ticks = dict(run_ticks(logic, 0.0, 2.5))
    assert ticks[0.5] == (0.2, 0.4)                       # 剛好 0.5 s 還在轉發
    assert ticks[0.55] == (0.0, 0.0)                      # 超過 0.5 s → 送零
    assert ticks[1.5] == (0.0, 0.0)                       # 送滿 1 s
    assert ticks[1.55] is None and ticks[2.5] is None     # 放手，讓 teleop 可以用
    zeros = [t for t, o in ticks.items() if o == (0.0, 0.0)]
    assert len(zeros) == 20


def test_new_command_after_release_resumes():
    logic = guard.GuardLogic()
    logic.on_command(0.2, 0.0, 0.0)
    assert logic.tick(3.0) is None
    logic.on_command(0.1, 0.1, 3.0)
    assert logic.tick(3.05) == (0.1, 0.1)


def test_stop_within_budget_when_upstream_dies():
    """runner 被 kill -9：最後一道指令之後 0.55 s 內一定已經送零。"""
    logic = guard.GuardLogic()
    for k in range(20):
        logic.on_command(0.2, 0.0, k * 0.1)
    first_zero = next(t for t, o in run_ticks(logic, 1.9, 4.0) if o == (0.0, 0.0))
    assert first_zero - 1.9 <= 0.55 + 1e-9


def test_guard_has_no_repo_dependencies():
    """要複製到樹莓派單獨執行：只能 import 標準函式庫、rclpy、geometry_msgs。"""
    src = (REPO / "tools/robot/cmd_vel_guard.py").read_text()
    imports = [l.strip() for l in src.splitlines() if l.strip().startswith(("import ", "from "))]
    allowed = ("from __future__", "import argparse", "import json", "import math", "import signal",
               "import sys", "import time",
               "import rclpy", "from rclpy.signals import SignalHandlerOptions",
               "from rclpy.qos import qos_profile_sensor_data",
               "from geometry_msgs.msg import Twist", "from sensor_msgs.msg import LaserScan",
               "from nav_msgs.msg import Odometry",
               "from std_msgs.msg import String")
    assert all(l.startswith(allowed) for l in imports), imports


# 啟動腳本的測試一律用 tmp_path 裡的設定檔、一律設 FOLLOW_CAR_DRY_RUN=1：工作區的 car.env
# 可能已經填好實車數值，直接拿它跑會真的啟動 runner --live --ros2。
ENV_TEMPLATE = """# 相機外參四個值都要量過再填；任何一個還是 {comment_word}，啟動腳本會拒絕執行
export CAMERA_PITCH_DEG={pitch}
export CAMERA_HEIGHT_M=0.26
export CAMERA_FORWARD_M=-0.045
export CAMERA_LATERAL_M=0
export CONTROL_MODE=direct
export ROS_DOMAIN_ID=30
"""


def _run_script(tmp_path, env_text, *args):
    env_file = tmp_path / "car.env"
    env_file.write_text(env_text)
    return subprocess.run(["bash", str(REPO / "tools/robot/run_follow_car.sh"), *args],
                          capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "CAR_ENV": str(env_file),
                               "FOLLOW_CAR_DRY_RUN": "1", "B0_REC": str(tmp_path)})


def test_run_script_syntax_and_refusal(tmp_path):
    script = REPO / "tools/robot/run_follow_car.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    p = _run_script(tmp_path, ENV_TEMPLATE.format(comment_word="佔位值", pitch="REPLACE_ME"))
    assert p.returncode == 2 and "REPLACE_ME" in p.stderr
    assert "car.env:2: export CAMERA_PITCH_DEG=REPLACE_ME" in p.stderr
    assert "follow.runner" not in p.stdout


@pytest.mark.parametrize("comment_word,pitch,ok", [
    ("REPLACE_ME", "30", True),            # 只有註解提到 REPLACE_ME：通過
    ("佔位值", "REPLACE_ME", False),         # 設定行還是 REPLACE_ME：拒絕
    ("REPLACE_ME", "REPLACE_ME", False),    # 兩者都有：拒絕，而且只列設定行
    ("佔位值", "30", True),                  # 正常數值：通過
])
def test_run_script_replace_me_ignores_comment_lines(tmp_path, comment_word, pitch, ok):
    text = ENV_TEMPLATE.format(comment_word=comment_word, pitch=pitch) + "  # 縮排的註解 REPLACE_ME 也不算\n"
    p = _run_script(tmp_path, text, "--max-linear", "0.1")
    if ok:
        assert p.returncode == 0, p.stderr
        assert "python3 -m follow.runner --live --ros2" in p.stdout and "CAMERA_PITCH_DEG=30" in p.stdout
    else:
        assert p.returncode == 2
        listed = [l for l in p.stderr.splitlines() if ": " in l and "REPLACE_ME" in l and "錯誤" not in l]
        assert listed == [f"{tmp_path / 'car.env'}:2: export CAMERA_PITCH_DEG=REPLACE_ME"]
        assert "follow.runner" not in p.stdout


def test_run_script_dry_run_with_filled_env(tmp_path):
    p = _run_script(tmp_path, ENV_TEMPLATE.format(comment_word="佔位值", pitch="0.1"), "--max-linear", "0.1")
    assert p.returncode == 0, p.stderr
    assert "python3 -m follow.runner --live --ros2" in p.stdout
    assert "--max-linear 0.1" in p.stdout
    assert "ROS_DOMAIN_ID=30" in p.stdout and "CAMERA_PITCH_DEG=0.1" in p.stdout


def test_run_script_yaw_defaults_to_zero(tmp_path):
    """car.env 沒有 CAMERA_YAW_DEG：視為 0，不報錯；有的話照用。"""
    p = _run_script(tmp_path, ENV_TEMPLATE.format(comment_word="佔位值", pitch="30"))
    assert p.returncode == 0, p.stderr
    assert "CAMERA_YAW_DEG=0" in p.stdout
    p = _run_script(tmp_path, ENV_TEMPLATE.format(comment_word="佔位值", pitch="30")
                    + "export CAMERA_YAW_DEG=-2.5\n")
    assert p.returncode == 0, p.stderr
    assert "CAMERA_YAW_DEG=-2.5" in p.stdout


def test_preflight_syntax_and_unknown_arg():
    """preflight.sh 的結果取決於這台機器當下的狀態，這裡只測語法與參數檢查。"""
    script = REPO / "tools/robot/preflight.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    p = subprocess.run(["bash", str(script), "--bogus"], capture_output=True, text=True)
    assert p.returncode == 2 and "--skip-ros" in p.stderr


# --- 參數化與記錄（O4 方案 B）：預設值不變、記錄內容 ------------------------------------
def test_defaults_unchanged():
    assert (guard.MAX_LINEAR, guard.MAX_ANGULAR, guard.TIMEOUT_S, guard.ZERO_HOLD_S) == (0.22, 1.2, 0.5, 1.0)
    logic = guard.GuardLogic()
    assert (logic.max_linear, logic.max_angular, logic.timeout_s) == (0.22, 1.2, 0.5)


def test_custom_limits_and_timeout():
    logic = guard.GuardLogic(max_linear=0.10, max_angular=0.5, timeout_s=0.3)
    logic.on_command(0.5, -2.0, 0.0)
    assert logic.tick(0.05) == (0.10, -0.5)
    assert logic.tick(0.30) == (0.10, -0.5)
    assert logic.tick(0.35) == (0.0, 0.0)


def test_received_and_clamped_counters():
    logic = guard.GuardLogic()
    logic.on_command(0.1, 0.2, 0.0)
    logic.on_command(0.5, 0.2, 0.1)          # 線速度被夾
    logic.on_command(0.1, -3.0, 0.2)         # 角速度被夾
    assert (logic.received, logic.clamped) == (3, 2)


def test_recorder_transitions_and_stats():
    logic = guard.GuardLogic()
    rec = guard.GuardRecorder(logic)
    lines = []
    lines += rec.tick(0.0)                   # 第一拍：idle，開始計時統計
    for k in range(1, 61):                   # 0.05–3.0 s
        t = k * DT
        if t <= 1.0 + 1e-9:
            logic.on_command(0.5, 0.0, t)    # 1 s 的指令，每一筆都被夾限
        logic.tick(t)
        lines += rec.tick(t)
    trans = [l for l in lines if l.startswith("T ")]
    assert [l.split(" ", 3)[3].split(" gap=")[0] for l in trans] == [
        "idle -> forward", "forward -> zeroing", "zeroing -> idle"]
    gaps = [float(l.split("gap=")[1]) for l in trans]
    assert gaps[0] == pytest.approx(0.0)
    assert gaps[1] == pytest.approx(0.55, abs=1e-6)      # 超過 0.5 s 的第一拍
    assert gaps[2] == pytest.approx(1.55, abs=1e-6)
    stats = [l for l in lines if l.startswith("S ")]
    assert len(stats) == 3
    first = dict(kv.split("=") for kv in stats[0].split()[2:] if "=" in kv)
    assert first == {"rx": "20", "fwd": "20", "clamped": "20", "zeros": "0"}
    # 1.05–1.5 s 仍在逾時內 → 轉發 10 拍；1.55–2.0 s 送零 10 拍；2.05–2.5 s 再送零 10 拍後放手
    assert stats[1].endswith("rx=0 fwd=10 clamped=0 zeros=10")
    assert stats[2].endswith("rx=0 fwd=0 clamped=0 zeros=10")


def test_cli_rejects_bad_values_before_rclpy():
    p = subprocess.run([sys.executable, str(REPO / "tools/robot/cmd_vel_guard.py"), "--timeout-s", "0"],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "--timeout-s" in p.stderr
    h = subprocess.run([sys.executable, str(REPO / "tools/robot/cmd_vel_guard.py"), "--help"],
                       capture_output=True, text=True)
    assert h.returncode == 0
    for opt in ("--max-linear", "--max-angular", "--timeout-s", "--log-file"):
        assert opt in h.stdout


# --- 項目 A：SIGINT 收尾（obstacle_r1）-----------------------------------------------------
class _FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_shutdown_zeros_all_sent():
    clk = _FakeClock()
    sent = []
    n, errors = guard.send_shutdown_zeros(lambda a, b: sent.append((a, b)), clock=clk, sleep=clk.sleep)
    assert n == 5 and errors == [] and sent == [(0.0, 0.0)] * 5
    assert clk.t == pytest.approx(4 * guard.SHUTDOWN_ZERO_INTERVAL_S)


def test_shutdown_zeros_failure_is_recorded_and_others_still_sent():
    clk = _FakeClock()
    calls = []

    def send(a, b):
        calls.append((a, b))
        if len(calls) == 2:
            raise RuntimeError("publisher's context is invalid")

    n, errors = guard.send_shutdown_zeros(send, clock=clk, sleep=clk.sleep)
    assert len(calls) == 5 and n == 4
    assert len(errors) == 1 and "context is invalid" in errors[0]


def test_shutdown_zeros_respects_deadline():
    clk = _FakeClock()

    def slow_send(a, b):
        clk.t += 0.6                       # 每次發布卡 0.6 s

    n, errors = guard.send_shutdown_zeros(slow_send, deadline_s=1.0, clock=clk, sleep=clk.sleep)
    assert n == 2 and errors and "deadline" in errors[-1]
    assert clk.t < 1.0 + 0.6 + guard.SHUTDOWN_ZERO_INTERVAL_S + 1e-9


def test_main_disables_rclpy_signal_handlers():
    """rclpy 預設的 SIGINT handler 會先關 context；guard 必須自己處理訊號。"""
    src = (REPO / "tools/robot/cmd_vel_guard.py").read_text()
    assert "rclpy.init(signal_handler_options=SignalHandlerOptions.NO)" in src
    assert "signal.signal(signal.SIGINT, on_signal)" in src
    assert "rclpy.spin(node)" not in src


# --- 項目 B：光達近距離安全層（obstacle_r1）----------------------------------------------
_mspec = importlib.util.spec_from_file_location("scan_mask_tool", REPO / "tools/robot/scan_mask_tool.py")
mask_tool = importlib.util.module_from_spec(_mspec)
_mspec.loader.exec_module(mask_tool)

N_BEAMS = 360
INC = 2 * math.pi / N_BEAMS


def _scan(points_polar=(), n=N_BEAMS, fill=float("inf")):
    """光達座標的 (角度度數, 距離) → 360 束的 ranges。"""
    ranges = [fill] * n
    for deg, r in points_polar:
        ranges[int(round(deg)) % n] = r
    return ranges


def _ahead(d_front_m, geom=None, deg=0.0, extra=0):
    """光達正前方（或 deg 方向）一個點，使其離車體前緣 d_front_m；extra 個相鄰光束也放同距離。"""
    geom = geom or guard.ObstacleGeometry()
    r = d_front_m + geom.front - geom.lidar_x
    return [(deg + k, r) for k in range(extra + 1)]


def _og(**kw):
    return guard.ObstacleGuard(**kw)


def test_obstacle_defaults():
    g = guard.ObstacleGeometry()
    assert (g.front, g.rear, g.half_width, g.margin) == (0.10, 0.22, 0.17, 0.05)
    assert (g.lidar_x, g.lidar_y, g.lidar_yaw) == (-0.064, 0.0, 0.0)
    o = _og()
    assert (o.stop_m, o.slow_m, o.min_points, o.scan_timeout_s) == (0.30, 0.80, 2, 0.5)


def test_obstacle_point_in_stop_zone_stops():
    o = _og()
    o.on_scan(_scan(_ahead(0.2, extra=1)), 0.0, INC, 0.12, 8.0, now=0.0)
    assert o.apply(0.2, 0.5, 0.1) == (0.0, 0.5)          # 線速度歸零、角速度不動
    assert o.last_action == "stop" and o.last_nearest == pytest.approx(0.2, abs=1e-6)


def test_obstacle_slow_zone_scales_linearly():
    o = _og()
    o.on_scan(_scan(_ahead(0.55, extra=1)), 0.0, INC, 0.12, 8.0, now=0.0)
    lin, ang = o.apply(0.2, 0.0, 0.1)
    assert lin == pytest.approx(0.2 * (0.55 - 0.30) / (0.80 - 0.30), abs=1e-3)
    assert o.last_action == "slow"
    for d, scale in ((0.30, 0.0), (0.80, 1.0), (2.0, 1.0)):
        assert guard.obstacle_scale(d)[0] == pytest.approx(scale)


def test_obstacle_far_or_empty_passes_through():
    o = _og()
    o.on_scan(_scan(_ahead(2.0, extra=1)), 0.0, INC, 0.12, 8.0, now=0.0)
    assert o.apply(0.2, -0.3, 0.1) == (0.2, -0.3) and o.last_action == "none"
    o.on_scan(_scan(), 0.0, INC, 0.12, 8.0, now=0.2)
    assert o.apply(0.2, -0.3, 0.3) == (0.2, -0.3)


def test_obstacle_single_point_is_noise():
    o = _og()
    o.on_scan(_scan(_ahead(0.2)), 0.0, INC, 0.12, 8.0, now=0.0)
    assert o.apply(0.2, 0.0, 0.1) == (0.2, 0.0)
    o1 = _og(min_points=1)
    o1.on_scan(_scan(_ahead(0.2)), 0.0, INC, 0.12, 8.0, now=0.0)
    assert o1.apply(0.2, 0.0, 0.1)[0] == 0.0


def test_obstacle_invalid_ranges_ignored():
    o = _og(min_points=1)
    bad = [(0, 0.0), (1, float("nan")), (2, float("inf")), (359, 0.05), (358, -1.0)]
    o.on_scan(_scan(bad), 0.0, INC, 0.12, 8.0, now=0.0)
    assert o.apply(0.2, 0.0, 0.1) == (0.2, 0.0)


def test_obstacle_mask_ignores_points():
    mask = guard.parse_scan_mask("355:5")
    o = _og(mask=mask)
    o.on_scan(_scan(_ahead(0.2, deg=-1, extra=2)), 0.0, INC, 0.12, 8.0, now=0.0)
    assert o.apply(0.2, 0.0, 0.1) == (0.2, 0.0)
    assert guard.angle_masked(math.radians(359.5), mask) and guard.angle_masked(math.radians(4), mask)
    assert not guard.angle_masked(math.radians(6), mask)
    assert guard.parse_scan_mask("") == [] and guard.parse_scan_mask("-10:10") == [(350.0, 10.0)]
    with pytest.raises(ValueError):
        guard.parse_scan_mask("abc")


def test_obstacle_scan_stale_zeroes_linear():
    o = _og()
    assert o.apply(0.2, 0.4, 0.0) == (0.0, 0.4) and o.last_action == "scan_stale"   # 從未收到
    o.on_scan(_scan(), 0.0, INC, 0.12, 8.0, now=1.0)
    assert o.apply(0.2, 0.4, 1.4) == (0.2, 0.4)
    assert o.apply(0.2, 0.4, 1.51) == (0.0, 0.4) and o.last_action == "scan_stale"


def test_obstacle_never_touches_reverse_or_angular():
    o = _og()
    o.on_scan(_scan(_ahead(0.1, extra=1)), 0.0, INC, 0.12, 8.0, now=0.0)
    assert o.apply(-0.05, 1.0, 0.1) == (-0.05, 1.0)


def test_obstacle_corridor_lateral_extent_and_turn_widening():
    g = guard.ObstacleGeometry()
    pts = [(0.5, 0.25), (0.52, 0.25)]                    # 走廊外（半寬 0.17 + 0.05 = 0.22）
    assert guard.nearest_front(pts, g, 0.0) is None
    assert guard.nearest_front(pts, g, -1.2) is None      # 右轉不加寬左側
    assert guard.nearest_front(pts, g, 1.2) == pytest.approx(0.42)   # 左轉加寬左側
    assert guard.turn_widening(1.2, g) <= guard.TURN_WIDEN_MAX_M
    inside = [(0.5, -0.2), (0.6, 0.21)]
    assert guard.nearest_front(inside, g, 0.0) == pytest.approx(0.5)


def test_obstacle_lidar_offset_and_yaw():
    # 光達裝反（yaw 180°）：光達的 180° 是車頭
    g = guard.ObstacleGeometry(lidar_yaw_deg=180.0)
    r = 0.2 + g.front - g.lidar_x
    pts = guard.scan_to_points(_scan([(180, r), (181, r)]), 0.0, INC, 0.12, 8.0, g)
    assert pts[0][0] == pytest.approx(g.front + 0.2, abs=1e-6)
    # 打到自己（footprint 內）的點丟掉
    assert guard.scan_to_points(_scan([(0, 0.13)]), 0.0, INC, 0.12, 8.0, guard.ObstacleGeometry()) == []


def test_obstacle_status_and_recorder():
    o = _og()
    st = o.status(0.0)
    assert {k: st[k] for k in ("obstacle_guard_enabled", "scan_age_s", "nearest_front_m", "action")} == {
        "obstacle_guard_enabled": True, "scan_age_s": None, "nearest_front_m": None, "action": "scan_stale"}
    o.on_scan(_scan(_ahead(0.5, extra=1)), 0.0, INC, 0.12, 8.0, now=1.0)
    st = o.status(1.1)
    assert st["action"] == "slow" and st["nearest_front_m"] == pytest.approx(0.5, abs=1e-3)
    assert st["scan_age_s"] == pytest.approx(0.1)
    rec = guard.ObstacleRecorder(o)
    lines = rec.tick(1.1, "slow", 0.5)
    assert lines[0].startswith("O 1.100  start -> slow nearest=0.500")
    o.apply(0.2, 0.0, 1.15)
    lines = rec.tick(2.1, "slow", 0.5)
    assert lines == ["OS 2.100  scans=0 none=0 slow=1 stop=0 scan_stale=0"]


def test_obstacle_rejects_bad_params():
    with pytest.raises(ValueError):
        guard.ObstacleGuard(stop_m=0.8, slow_m=0.3)
    with pytest.raises(ValueError):
        guard.ObstacleGeometry(front=0.0)
    p = subprocess.run([sys.executable, str(REPO / "tools/robot/cmd_vel_guard.py"), "--obstacle-guard",
                        "--obstacle-stop-m", "0.9"], capture_output=True, text=True)
    assert p.returncode == 2 and "--obstacle-stop-m" in p.stderr


def test_scan_mask_tool_finds_persistent_self_hits():
    # 每個 scan：140–150° 一直在 0.3 m 有讀值（籃子），20° 偶爾有（雜訊）
    scans = []
    for k in range(10):
        s = _scan([(d, 0.3) for d in range(140, 151)])
        if k % 3 == 0:
            s[20] = 0.4
        scans.append(s)
    iv = mask_tool.persistent_intervals(scans, 0.0, INC, near_m=0.6, min_frac=0.8, pad_deg=2.0)
    assert iv == [(138.0, 152.0)]
    assert mask_tool.format_mask(iv) == "138.0:152.0"
    # 跨 0° 合併
    scans = [_scan([(d, 0.3) for d in list(range(355, 360)) + list(range(0, 4))]) for _ in range(5)]
    assert mask_tool.persistent_intervals(scans, 0.0, INC, pad_deg=0.0) == [(355.0, 3.0)]
    assert mask_tool.persistent_intervals([_scan()], 0.0, INC) == []


# --- run_follow_car.sh --dry-cmd（FOLLOW_CAR_DRY_RUN=1 只印指令，不會真的跑）---------------------
def test_run_script_passes_dry_cmd_and_prints_banner(tmp_path):
    p = _run_script(tmp_path, ENV_TEMPLATE.format(comment_word="佔位值", pitch="30"), "--dry-cmd", "--max-linear", "0.1")
    assert p.returncode == 0, p.stderr
    assert "乾跑模式：指令不會送到底盤" in p.stdout
    command = next(l for l in p.stdout.splitlines() if "follow.runner" in l)
    assert "--dry-cmd" in command and "--live --ros2" in command


def test_run_script_without_dry_cmd_has_no_banner(tmp_path):
    p = _run_script(tmp_path, ENV_TEMPLATE.format(comment_word="佔位值", pitch="30"), "--max-linear", "0.1")
    assert p.returncode == 0, p.stderr
    assert "乾跑" not in p.stdout and "--dry-cmd" not in p.stdout
    # 輸出就是原本那三行，順序不變
    lines = p.stdout.splitlines()
    assert len(lines) == 3 and lines[0].startswith("ROS_DOMAIN_ID=") and lines[1].startswith("CAMERA_PITCH_DEG=")


def test_preflight_accepts_dry_cmd_flag():
    """只測參數：真的跑 ROS 項目取決於機器當下狀態，靜態確認乾跑分支存在。"""
    script = REPO / "tools/robot/preflight.sh"
    text = script.read_text(encoding="utf-8")
    assert "--dry-cmd) DRY_CMD=1" in text
    assert 'report FAIL "guard 訂閱"' in text and 'report WARN "guard 訂閱"' in text
    p = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert p.returncode == 0 and "--dry-cmd" in p.stdout


# --- 項目 B：status 新欄位、--stop-below-mps、--front-invalid-slow-ratio ------------------------
def _flag_geom():
    return guard.ObstacleGeometry(front=0.09, rear=0.275, half_width=0.16, lidar_x=-0.025, lidar_y=0.0,
                                  lidar_yaw_deg=0.0, margin=0.05)


def _ranges_at(dist, n=360, width_deg=4):
    """正前方 ±width_deg 內距離 dist，其他 inf。"""
    return [dist if (i <= width_deg or i >= n - width_deg) else float("inf") for i in range(n)]


def _feed(ob, ranges, now=0.0):
    ob.on_scan(ranges, 0.0, math.radians(1.0), 0.1, 8.0, now)


def test_status_adds_fields_without_changing_old_ones():
    ob = guard.ObstacleGuard(_flag_geom())
    assert ob.status(0.0)["scale"] is None and ob.status(0.0)["applied_action"] is None
    _feed(ob, _ranges_at(0.5))
    lin, _ = ob.apply(0.15, 0.0, 0.0)
    st = ob.status(0.0)
    assert st["action"] == "slow" and st["nearest_front_m"] == pytest.approx(0.5 - 0.025 - 0.09, abs=0.005)
    assert st["applied_action"] == "slow" and abs(st["sent_linear"] - round(lin, 4)) < 1e-9
    assert 0.0 < st["scale"] < 1.0
    assert 0.0 <= st["front_invalid_ratio"] <= 1.0


def test_status_reports_applied_action_with_turn_widening():
    """轉向時實際走廊比 ω=0 寬：舊 action 維持 ω=0 的結果，applied_action 回報實際用的。"""
    g = _flag_geom()
    ob = guard.ObstacleGuard(g)
    n = 360
    ranges = [float("inf")] * n
    for a in range(35, 45):            # 左前方：ω=0 走廊外、左轉加寬後在走廊內
        ranges[a] = 0.45
    _feed(ob, ranges)
    ob.apply(0.15, 1.0, 0.0)
    st = ob.status(0.0)
    assert st["action"] == "none" and st["applied_action"] in ("slow", "stop")


def test_stop_below_off_by_default_keeps_tiny_speed():
    ob = guard.ObstacleGuard(_flag_geom())
    _feed(ob, _ranges_at(0.31 + 0.09 + 0.025))        # 距前緣約 0.31
    lin, _ = ob.apply(0.15, 0.0, 0.0)
    assert 0.0 < lin < 0.02 and ob.last_action == "slow"


def test_stop_below_turns_tiny_speed_into_stop():
    ob = guard.ObstacleGuard(_flag_geom(), stop_below_mps=0.02)
    _feed(ob, _ranges_at(0.31 + 0.09 + 0.025))
    lin, ang = ob.apply(0.15, 0.3, 0.0)
    assert lin == 0.0 and ang == 0.3 and ob.last_action == "stop" and ob.counts["stop"] == 1
    st = ob.status(0.1)
    assert st["action"] == "stop" and st["sent_linear"] == 0.0 and st["applied_action"] == "stop"
    # 超過 0.5 s 沒再轉發，舊欄位回到 ω=0 的判斷
    _feed(ob, _ranges_at(0.31 + 0.09 + 0.025), now=0.75)
    assert ob.status(0.8)["action"] == "slow"


def test_stop_below_does_not_touch_normal_speed_or_zero():
    ob = guard.ObstacleGuard(_flag_geom(), stop_below_mps=0.02)
    _feed(ob, _ranges_at(1.5))
    assert ob.apply(0.15, 0.0, 0.0)[0] == 0.15 and ob.last_action == "none"
    _feed(ob, _ranges_at(0.31 + 0.09 + 0.025))
    assert ob.apply(0.0, 0.0, 0.0)[0] == 0.0 and ob.last_action == "slow"


def test_front_invalid_ratio_counts_only_front_wedge():
    g = _flag_geom()
    r = [float("inf")] * 360
    assert guard.front_invalid_ratio(r, 0.0, math.radians(1.0), 0.1, 8.0, g) == 1.0
    r = [1.0] * 360
    assert guard.front_invalid_ratio(r, 0.0, math.radians(1.0), 0.1, 8.0, g) == 0.0
    r = [1.0 if (i <= 20 or i >= 340) else 0.0 for i in range(360)]       # 只有後方無效
    assert guard.front_invalid_ratio(r, 0.0, math.radians(1.0), 0.1, 8.0, g) == 0.0
    assert guard.front_invalid_ratio([], 0.0, 0.1, 0.1, 8.0, g) is None


def test_front_invalid_limits_scale_only_when_enabled():
    r = [float("inf")] * 360
    off = guard.ObstacleGuard(_flag_geom())
    _feed(off, r)
    assert off.apply(0.15, 0.0, 0.0)[0] == 0.15 and off.last_action == "none"
    on = guard.ObstacleGuard(_flag_geom(), front_invalid_slow_ratio=0.5, front_invalid_scale=0.5)
    _feed(on, r)
    assert abs(on.apply(0.15, 0.0, 0.0)[0] - 0.075) < 1e-9 and on.last_action == "slow"
    assert on.invalid_limited_count == 1


def test_new_flag_validation():
    with pytest.raises(ValueError):
        guard.ObstacleGuard(_flag_geom(), stop_below_mps=-0.1)
    with pytest.raises(ValueError):
        guard.ObstacleGuard(_flag_geom(), front_invalid_slow_ratio=1.5)


def test_guard_source_stays_python310_stdlib():
    import ast
    src = (REPO / "tools/robot/cmd_vel_guard.py").read_text()
    tree = ast.parse(src, feature_version=(3, 10))
    allowed = {"argparse", "json", "math", "signal", "sys", "time", "rclpy", "geometry_msgs", "nav_msgs", "sensor_msgs", "std_msgs", "__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert {a.name.split(".")[0] for a in node.names} <= allowed
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed


# --- 項目 1：--swept-path、--side-margin-m -----------------------------------------------------
def _swept_guard(**kw):
    return guard.ObstacleGuard(_flag_geom(), swept_path=True, **kw)


def _pts_guard(ob, pts, now=0.0, n=720):
    """車體座標的點 → LaserScan（光達在 x=−0.025），每 0.5° 一條。"""
    ranges = [float("inf")] * n
    for x, y in pts:
        lx = x + 0.025
        i = int(round(math.degrees(math.atan2(y, lx)) * 2)) % n
        ranges[i] = min(ranges[i], math.hypot(lx, y))
    ob.on_scan(ranges, 0.0, math.radians(0.5), 0.05, 8.0, now)


def _wall_x(x, y0=-0.3, y1=0.3, step=0.02):
    n = int((y1 - y0) / step) + 1
    return [(x, y0 + i * step) for i in range(n)]


def test_swept_off_by_default_same_status_keys():
    ob = guard.ObstacleGuard(_flag_geom())
    _pts_guard(ob, _wall_x(1.0))
    ob.apply(0.15, 0.0, 0.0)
    assert "swept_distance_m" not in ob.status(0.0) and "side_nearest_left_m" not in ob.status(0.0)
    assert ob.swept_path is False and ob.side_margin_m == 0.0


def test_swept_straight_distance_along_path():
    g = _flag_geom()
    pts = _wall_x(0.8)
    d = guard.swept_distance(pts, g, 0.15, 0.0, 0.05)
    assert d == pytest.approx(0.8 - 0.09 - 0.05, abs=0.02)
    # 走廊外的點碰不到
    assert guard.swept_distance([(0.8, 0.5), (0.8, 0.52)], g, 0.15, 0.0, 0.05) is None
    assert guard.swept_distance(pts, g, 0.0, 0.0, 0.05) is None


def test_swept_left_turn_hits_left_not_right():
    g = _flag_geom()
    left, right = [(0.6, 0.45), (0.6, 0.47)], [(0.6, -0.45), (0.6, -0.47)]
    r = 0.15 / 0.75                       # ω 大、半徑小：往左前方掃
    assert guard.swept_distance(left, g, 0.15, 0.75, 0.05) is not None or guard.swept_distance(left, g, 0.15, 0.5, 0.05) is not None
    assert guard.swept_distance(right, g, 0.15, 0.5, 0.05) is None
    assert r > 0
    # 右轉是鏡像
    assert guard.swept_distance(right, g, 0.15, -0.5, 0.05) == pytest.approx(guard.swept_distance(left, g, 0.15, 0.5, 0.05), abs=1e-9)


def test_swept_turning_away_frees_blocked_corridor():
    """正前方靠右有點：走廊會擋，往左轉的路徑走得開，不該被卡住。"""
    g = _flag_geom()
    pts = [(0.45, -0.18), (0.45, -0.16)]
    straight = guard.swept_distance(pts, g, 0.15, 0.0, 0.05)
    turning = guard.swept_distance(pts, g, 0.15, 0.8, 0.05)
    assert straight is not None and (turning is None or turning > straight)


def test_swept_scale_uses_same_stop_slow_rule():
    ob = _swept_guard()
    _pts_guard(ob, _wall_x(0.45))             # 沿路徑約 0.31：接近 stop
    lin, _ = ob.apply(0.15, 0.0, 0.0)
    assert lin < 0.15 * 0.1
    ob2 = _swept_guard()
    _pts_guard(ob2, _wall_x(3.0))
    assert ob2.apply(0.15, 0.0, 0.0)[0] == 0.15 and ob2.status(0.0)["limit_reason"] is None


def test_point_already_beside_car_does_not_lock_forward_motion():
    """車身旁已經在 margin 內的點，沿車身走開不會更近，不算碰撞。"""
    g = _flag_geom()
    pts = [(0.0, 0.19), (0.02, 0.19)]
    assert guard.swept_distance(pts, g, 0.15, 0.0, 0.05) is None
    # 但往那邊轉就會更近
    assert guard.swept_distance(pts, g, 0.15, 1.0, 0.05) is not None


def test_rotation_clearance_and_omega_reduced():
    g = _flag_geom()
    # 右前角前方的點：左轉時右前角往前掃到它
    pt = [(0.14, -0.11), (0.13, -0.12)]
    assert guard.rotation_clearance(pt, g, 0.5, 0.0) is not None
    ob = _swept_guard()
    ob.geom.margin = 0.0
    _pts_guard(ob, pt)
    _, ang = ob.apply(0.0, 0.5, 0.0)
    st = ob.status(0.0)
    assert ang < 0.5 and st["omega_scale"] < 1.0 and st["limit_reason"] == "turn"
    # 沒有東西時原地轉不受限
    ob2 = _swept_guard()
    _pts_guard(ob2, _wall_x(3.0))
    assert ob2.apply(0.0, 0.5, 0.0)[1] == 0.5


def test_side_margin_slows_stops_and_blocks_turn_toward_side():
    g = _flag_geom()
    assert guard.side_nearest([(0.0, 0.25), (0.05, 0.22), (0.0, -0.28), (0.5, 0.2)], g, 0.15) == (pytest.approx(0.06), pytest.approx(0.12))
    ob = guard.ObstacleGuard(g, side_margin_m=0.15)
    _pts_guard(ob, [(0.05, 0.26), (0.03, 0.26)])
    lin, _ = ob.apply(0.15, 0.0, 0.0)
    assert 0.0 < lin < 0.15
    st = ob.status(0.0)
    assert st["side_nearest_left_m"] == pytest.approx(0.1, abs=0.01) and st["side_nearest_right_m"] is None
    ob = guard.ObstacleGuard(g, side_margin_m=0.15)
    _pts_guard(ob, [(0.05, 0.195), (0.03, 0.195)])
    lin, ang = ob.apply(0.15, 0.4, 0.0)
    assert lin == 0.0 and ang == 0.0 and ob.last_action == "stop"
    # 往另一側轉可以（才離得開）
    ob = guard.ObstacleGuard(g, side_margin_m=0.15)
    _pts_guard(ob, [(0.05, 0.195), (0.03, 0.195)])
    assert ob.apply(0.15, -0.4, 0.0) == (0.0, -0.4)


def test_blind_rear_zone_is_not_seen():
    """光達後方遮擋：車身後段旁的物體掃描裡沒有點，側向距離回報 None（已知盲區，不是誤判）。"""
    g = _flag_geom()
    ob = guard.ObstacleGuard(g, side_margin_m=0.15)
    n = 720
    ranges = [float("inf") if 93.0 <= i / 2.0 <= 253.0 else 1.5 for i in range(n)]
    ob.on_scan(ranges, 0.0, math.radians(0.5), 0.05, 8.0, 0.0)
    ob.apply(0.15, 0.0, 0.0)
    assert ob.status(0.0)["side_nearest_left_m"] is None and ob.status(0.0)["side_nearest_right_m"] is None


def test_swept_scan_stale_still_zero():
    ob = _swept_guard(side_margin_m=0.15)
    assert ob.apply(0.15, 0.3, 0.0) == (0.0, 0.3) and ob.last_action == "scan_stale"


def test_new_motion_flag_validation():
    with pytest.raises(ValueError):
        guard.ObstacleGuard(_flag_geom(), side_margin_m=0.03, side_stop_m=0.05)
    with pytest.raises(ValueError):
        guard.ObstacleGuard(_flag_geom(), swept_horizon_s=0.0)


def test_keep_band_slows_without_adding_stop_distance():
    """外圈 0.15：車頭斜著要擦過去的路徑，沒有外圈時暢通；有外圈時只有快進入才減速，不會在 0.30 m 外就停。"""
    g = _flag_geom()
    # 車左前方 0.5 m、離中線 0.30 的點：側向距車體 0.14，核心範圍碰不到、外圈碰得到
    pts = [(0.6, 0.30), (0.62, 0.30)]
    core = guard.ObstacleGuard(g, swept_path=True)
    _pts_guard(core, pts)
    assert core.apply(0.15, 0.0, 0.0)[0] == 0.15
    ob = guard.ObstacleGuard(g, swept_path=True, swept_margin_m=0.15)
    _pts_guard(ob, pts)
    assert ob.apply(0.15, 0.0, 0.0)[0] == 0.15       # 還遠：不提早限速
    assert ob.status(0.0)["swept_keep_m"] is None
    near = [(0.15, 0.30), (0.17, 0.30)]              # 再走不到 0.1 m 就進外圈
    ob = guard.ObstacleGuard(g, swept_path=True, swept_margin_m=0.15)
    _pts_guard(ob, near)
    lin, _ = ob.apply(0.15, 0.0, 0.0)
    assert lin < 0.15 and ob.status(0.0)["limit_reason"] == "keep"


# --- 第三輪項目 1：--scan-memory-s --------------------------------------------------------------
def _mem_guard(**kw):
    return guard.ObstacleGuard(_flag_geom(), scan_memory_s=5.0, memory_static_s=1.0, **kw)


def _scan_rays(ob, pts, now, pose=(0.0, 0.0, 0.0)):
    """世界座標的點、車在 pose：算成 LaserScan 餵進去（光達看不到的角度沒有讀值）。"""
    ob.on_odom(pose[0], pose[1], pose[2], now)
    g = ob.geom
    n = 720
    ranges = [float("inf")] * n
    c, s = math.cos(pose[2]), math.sin(pose[2])
    for wx, wy in pts:
        dx, dy = wx - pose[0], wy - pose[1]
        bx, by = c * dx + s * dy, -s * dx + c * dy
        lx, ly = bx - g.lidar_x, by - g.lidar_y
        a = math.degrees(math.atan2(ly, lx))
        if 93.0 <= a % 360.0 <= 253.0:
            continue
        i = int(round((a % 360.0) * 2)) % n
        ranges[i] = min(ranges[i], math.hypot(lx, ly))
    ob.on_scan(ranges, 0.0, math.radians(0.5), 0.05, 8.0, now)


def test_memory_off_by_default_no_fields():
    ob = guard.ObstacleGuard(_flag_geom(), swept_path=True)
    assert ob.memory is None
    ob.on_odom(0.0, 0.0, 0.0, 0.0)
    _pts_guard(ob, _wall_x(3.0))
    ob.apply(0.15, 0.0, 0.0)
    assert "memory_points" not in ob.status(0.0)


def test_memory_requires_static_duration():
    """只掃到 0.5 s 的點（走路的腳）不算靜態；連續 1 s 才進記憶。"""
    ob = _mem_guard()
    for k in range(6):
        _scan_rays(ob, [(0.6, 0.4)], k * 0.1)
    assert ob.memory.points == []
    for k in range(6, 12):
        _scan_rays(ob, [(0.6, 0.4)], k * 0.1)
    assert len(ob.memory.points) == 1


def _keep_box_then_pass(ob, wx=0.05, wy=0.26):
    """車不動看箱子 1.2 s，再往前走，箱子進後方盲區。回傳走完的時間與姿態。"""
    for k in range(13):
        _scan_rays(ob, [(wx, wy), (wx + 0.02, wy)], k * 0.1)
    t, x = 1.3, 0.0
    while x < 0.2:
        x += 0.02
        _scan_rays(ob, [(wx, wy), (wx + 0.02, wy)], t, pose=(x, 0.0, 0.0))
        t += 0.1
    return t, (x, 0.0, 0.0)


def test_memory_keeps_box_in_blind_zone_and_limits_side_and_turn():
    ob = _mem_guard(swept_path=True, side_margin_m=0.15)
    t, pose = _keep_box_then_pass(ob)
    pts = ob.memory.blind_points(t)
    assert pts and all(p[0] < 0.0 for p in pts)
    # 箱子在車的左後方：原地右轉時車尾往左甩，才會掃到它；左轉車尾是遠離
    lin, ang = ob.apply(0.0, -0.5, t)
    st = ob.status(t)
    assert ang > -0.5 and st["limit_reason"] == "memory" and st["memory_points"] >= 1
    assert st["memory_age_max_s"] is not None
    # 沒開記憶的同一情況不受限
    off = guard.ObstacleGuard(_flag_geom(), swept_path=True, side_margin_m=0.15)
    _pts_guard(off, [])
    assert off.apply(0.0, -0.5, t)[1] == -0.5
    assert ob.apply(0.0, 0.5, t)[1] == 0.5


def test_memory_does_not_affect_front_scale():
    """記憶點不影響前方 slow／stop：前方沒東西時，要求前進的線速度不變。"""
    ob = _mem_guard(swept_path=True)
    t, pose = _keep_box_then_pass(ob, wx=-0.1, wy=0.5)
    assert ob.apply(0.15, 0.0, t)[0] == 0.15


def test_memory_expires():
    ob = _mem_guard(swept_path=True)
    t, pose = _keep_box_then_pass(ob)
    assert ob.memory.points
    _scan_rays(ob, [], t + 4.0, pose=pose)
    assert ob.memory.points
    _scan_rays(ob, [], t + 5.6, pose=pose)
    assert ob.memory.points == [] and ob.memory.expired >= 1


def test_memory_cleared_when_odom_stale():
    ob = _mem_guard(swept_path=True)
    t, pose = _keep_box_then_pass(ob)
    assert ob.memory.blind_points(t)
    assert ob.memory.blind_points(t + 1.0) == []              # odom 過期就不用
    ob.on_scan([float("inf")] * 720, 0.0, math.radians(0.5), 0.05, 8.0, t + 1.0)
    assert ob.memory.points == [] and ob.memory.cleared_odom == 1


def test_memory_deleted_when_live_reading_sees_through():
    """人走開：記憶點回到看得到的地方，那個方向讀到更遠的牆，立刻刪除。"""
    ob = _mem_guard()
    for k in range(13):
        _scan_rays(ob, [(1.0, 0.0)], k * 0.1)
    assert ob.memory.points
    _scan_rays(ob, [(3.0, 0.0)], 1.4)                         # 人走開，同方向看到 3 m 外的牆
    assert all(math.hypot(p[0] - 1.0, p[1]) > 0.05 for p in ob.memory.points)
    assert ob.memory.contradicted >= 1


def test_memory_visible_points_not_used():
    """看得到的範圍內，只用即時讀值：blind_points 不回傳前方的點。"""
    ob = _mem_guard()
    for k in range(13):
        _scan_rays(ob, [(1.0, 0.2)], k * 0.1)
    assert ob.memory.points and ob.memory.blind_points(1.2) == []


def test_memory_flag_validation():
    with pytest.raises(ValueError):
        guard.ObstacleGuard(_flag_geom(), scan_memory_s=-1.0)
