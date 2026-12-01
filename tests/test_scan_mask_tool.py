"""tools/robot/scan_mask_tool.py：持續無效區間與前方警告（不需要 rclpy）。"""
import ast
import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools/robot/scan_mask_tool.py"
_spec = importlib.util.spec_from_file_location("scan_mask_tool", TOOL)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

INC = math.radians(1.0)
FAR = 2.0


def scans_with(invalid=(), near=(), n_scans=20, angle_min=-math.pi, bad=float("inf")):
    """360 束，angle_min 起每束 1°。invalid／near 是光達角度（度）的區間。"""
    base = [FAR] * 360
    for lo, hi in invalid:
        for deg in range(lo, hi + 1):
            base[round((math.radians(deg) - angle_min) / INC) % 360] = bad
    for lo, hi in near:
        for deg in range(lo, hi + 1):
            base[round((math.radians(deg) - angle_min) / INC) % 360] = 0.3
    return [list(base) for _ in range(n_scans)]


def warnings_for(scans, angle_min=-math.pi, front=35.0):
    near = T.persistent_intervals(scans, angle_min, INC)
    inv = T.persistent_invalid_intervals(scans, angle_min, INC, 0.12)
    return T.front_warnings(near, inv, front), near, inv


@pytest.mark.parametrize("bad", [0.0, float("inf"), float("nan"), 0.05])
def test_each_invalid_kind_counts(bad):
    assert T.is_invalid_reading(bad, 0.12)
    scans = scans_with(invalid=[(85, 95)], bad=bad)
    assert T.persistent_invalid_intervals(scans, -math.pi, INC, 0.12) == [(85.0, 95.0)]


def test_valid_reading_not_invalid():
    assert not T.is_invalid_reading(0.12, 0.12)
    assert not T.is_invalid_reading(3.0, 0.12)
    assert not T.is_invalid_reading(0.05)        # 沒給 range_min 時只看 0／inf／nan


def test_threshold_is_80_percent():
    scans = scans_with()
    for s in scans[:16]:
        s[10] = float("inf")
    assert T.persistent_invalid_beams(scans, 0.12) == {10}
    scans = scans_with()
    for s in scans[:15]:
        s[10] = float("inf")
    assert T.persistent_invalid_beams(scans, 0.12) == set()


def test_interval_crossing_180_merged():
    """-π 起算的光達：+170°～−170° 跨陣列首尾，要合併成一段。"""
    scans = scans_with(invalid=[(170, 179), (-180, -170)])
    assert T.persistent_invalid_intervals(scans, -math.pi, INC, 0.12) == [(170.0, 190.0)]
    w, _, inv = warnings_for(scans)
    assert w == []                               # 正後方，不警告


def test_near_interval_crossing_180_still_merged_after_refactor():
    scans = scans_with(near=[(170, 179), (-180, -170)])
    assert T.persistent_intervals(scans, -math.pi, INC, pad_deg=2.0) == [(168.0, 192.0)]


def test_interval_crossing_zero_with_zero_based_scan():
    """0 起算的光達（LDS 常見）：跨 0° 也是陣列首尾，而且就在正前方。"""
    scans = scans_with(invalid=[(350, 359), (0, 10)], angle_min=0.0)
    assert T.persistent_invalid_intervals(scans, 0.0, INC, 0.12) == [(350.0, 10.0)]
    w, _, _ = warnings_for(scans, angle_min=0.0)
    assert "前方一直量不到 -10°～+10°" in w[0]


def test_invalid_near_plus_90_no_warning():
    w, near, inv = warnings_for(scans_with(invalid=[(83, 97)]))
    assert inv == [(83.0, 97.0)] and near == [] and w == []


def test_invalid_near_plus_20_warns():
    w, _, inv = warnings_for(scans_with(invalid=[(15, 25)]))
    assert inv == [(15.0, 25.0)]
    assert "前方一直量不到 +15°～+25°" in w[0] and "支架可能離光達太近" in w[0]
    assert any("放一面牆" in x for x in w)


def test_near_interval_in_front_warns():
    w, near, inv = warnings_for(scans_with(near=[(-10, 5)]))
    assert inv == [] and near == [(348.0, 7.0)]
    assert w == ["警告：遮罩落在前方 -12°～+7°，前方會變成盲區，請先排除遮擋原因（相機或支架擋到光達、或前方沒清空）"]


def test_near_interval_behind_no_warning():
    assert warnings_for(scans_with(near=[(140, 179), (-180, -140)]))[0] == []


def test_partial_overlap_is_clipped_to_front_window():
    w, _, _ = warnings_for(scans_with(invalid=[(30, 60)]))
    assert "+30°～+35°" in w[0]


def test_front_warn_deg_changes_window():
    scans = scans_with(invalid=[(40, 50)])
    assert warnings_for(scans, front=35.0)[0] == []
    assert "+40°～+50°" in warnings_for(scans, front=60.0)[0][0]


@pytest.mark.parametrize("iv,expect", [
    ((10.0, 20.0), [(10.0, 20.0)]),
    ((350.0, 10.0), [(-10.0, 10.0)]),
    ((90.0, 100.0), []),
    ((35.0, 40.0), [(35.0, 35.0)]),
    ((30.0, 330.0), [(-35.0, -30.0), (30.0, 35.0)]),      # 從後面繞過來，兩側都蓋到
    ((300.0, 60.0), [(-35.0, 35.0)]),
])
def test_front_overlap(iv, expect):
    assert T.front_overlap(iv, 35.0) == expect


def _fake_rclpy(monkeypatch, scans, range_min=0.12, angle_min=-math.pi):
    msgs = [types.SimpleNamespace(ranges=s, angle_min=angle_min, angle_increment=INC, range_min=range_min,
                                  range_max=3.5) for s in scans]
    state = {"cb": None}

    class Node:
        def create_subscription(self, _t, _topic, cb, _q):
            state["cb"] = cb

        def destroy_node(self):
            pass

    def spin_once(_node, timeout_sec=0.0):
        if msgs:
            state["cb"](msgs.pop(0))
    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda: None
    rclpy.create_node = lambda name: Node()
    rclpy.spin_once = spin_once
    rclpy.ok = lambda: True
    rclpy.shutdown = lambda: None
    qos = types.ModuleType("rclpy.qos")
    qos.qos_profile_sensor_data = None
    sensor = types.ModuleType("sensor_msgs")
    sensor_msg = types.ModuleType("sensor_msgs.msg")
    sensor_msg.LaserScan = object
    for name, mod in (("rclpy", rclpy), ("rclpy.qos", qos), ("sensor_msgs", sensor), ("sensor_msgs.msg", sensor_msg)):
        monkeypatch.setitem(sys.modules, name, mod)


def test_main_warns_exit_zero_and_last_line_is_mask(monkeypatch, capsys):
    _fake_rclpy(monkeypatch, scans_with(invalid=[(15, 25)], near=[(140, 150)]))
    assert T.main(["--seconds", "0.05"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == "--scan-mask '138.0:152.0'"      # 無效區間不併入
    text = "\n".join(lines)
    assert "光達量不到，可能是支架離光達太近" in text and "15.0 ~ 25.0" in text
    assert "前方一直量不到 +15°～+25°" in text


def test_main_clean_scan_no_warning(monkeypatch, capsys):
    _fake_rclpy(monkeypatch, scans_with())
    assert T.main(["--seconds", "0.05"]) == 0
    out = capsys.readouterr().out
    assert "警告" not in out and out.strip().splitlines()[-1] == "--scan-mask ''"


def test_runs_on_pi_stdlib_only():
    """樹莓派：Python 3.10、只能用標準函式庫加 rclpy／sensor_msgs。"""
    src = TOOL.read_text(encoding="utf-8")
    ast.parse(src, feature_version=(3, 10))
    allowed = {"__future__", "argparse", "math", "sys", "time", "rclpy", "sensor_msgs"}
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods <= allowed, mods
