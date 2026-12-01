"""follow/los.py：擋線判斷、方位換算、遲滯、/scan 過期退回、預設關閉時不改行為。"""
import math
from dataclasses import replace

from follow.config import Config
from follow.control import FollowController
from follow.geometry import RobotPose, TargetObservation
from follow.los import (LOS_FIELDS, MODE_CRUMB, MODE_DIRECT, LosSelector, ScanSnapshot, line_blocked, los_row,
                        person_in_lidar)
from follow.pipeline import FollowPipeline


def _scan(points, age=0.05, n=360):
    """光達座標的點 → 每 1° 一條射線，其餘無效。"""
    ranges = [float("inf")] * n
    for x, y in points:
        i = int(round(math.degrees(math.atan2(y, x)))) % n
        ranges[i] = min(ranges[i], math.hypot(x, y))
    return ScanSnapshot(0.0, math.radians(1.0), ranges, age)


def _box(x0, x1, y0, y1, step=0.02):
    pts, y = [], y0
    while y <= y1:
        pts.append((x0, y))
        y += step
    return pts


def _cfg(**kw):
    return replace(Config(), control_mode="breadcrumb", breadcrumb_los=True, **kw)


def test_person_in_lidar_applies_offset():
    r, b = person_in_lidar(2.0, 0.0, -0.025)
    assert abs(r - 2.025) < 1e-9 and b == 0.0
    r, b = person_in_lidar(1.0, math.pi / 2, -0.025)     # 正左方：光達在車中心後方，方位會比 90° 小
    assert abs(b - math.atan2(1.0, 0.025)) < 1e-9 and abs(r - math.hypot(1.0, 0.025)) < 1e-9


def test_line_blocked_only_when_closer_than_person_by_margin():
    box = _scan(_box(1.0, 1.2, -0.2, 0.2))
    kw = dict(margin_m=0.3, half_width_m=0.21, min_points=2, skip_near_m=0.15)
    blocked, at = line_blocked(box, 2.5, 0.0, **kw)
    assert blocked and abs(at - 1.0) < 0.02
    # 箱子就在人身邊（差不到 0.3 m）不算擋
    assert line_blocked(box, 1.25, 0.0, **kw)[0] is False
    # 人的方向偏開，箱子不在走廊內
    assert line_blocked(box, 2.5, math.radians(60.0), **kw)[0] is False


def test_line_blocked_ignores_invalid_and_self_hits():
    kw = dict(margin_m=0.3, half_width_m=0.21, min_points=2, skip_near_m=0.15)
    empty = ScanSnapshot(0.0, math.radians(1.0), [0.0, float("nan"), float("inf")] * 120, 0.0)
    assert line_blocked(empty, 3.0, 0.0, **kw)[0] is False
    assert line_blocked(_scan([(0.1, 0.0), (0.12, 0.01)]), 3.0, 0.0, **kw)[0] is False


def test_line_blocked_offset_box_counts_with_width():
    """箱子中心離線 0.15 m：只看單一射線會漏掉，走廊判斷要算擋。"""
    s = _scan(_box(1.0, 1.0, 0.1, 0.3))
    assert line_blocked(s, 2.5, 0.0, margin_m=0.3, half_width_m=0.21, min_points=2, skip_near_m=0.15)[0] is True


def test_hysteresis_block_then_clear():
    sel = LosSelector(_cfg(los_block_hold_s=0.2, los_clear_hold_s=1.0))
    box = _scan(_box(1.0, 1.2, -0.2, 0.2))
    clear = _scan([])
    sel.scan_provider = lambda: clear
    assert sel.select(0.0, 2.5, 0.0).mode == MODE_DIRECT
    sel.scan_provider = lambda: box
    assert sel.select(0.1, 2.5, 0.0).mode == MODE_DIRECT       # 還沒滿 0.2 s
    assert sel.select(0.25, 2.5, 0.0).mode == MODE_DIRECT
    assert sel.select(0.31, 2.5, 0.0).mode == MODE_CRUMB
    sel.scan_provider = lambda: clear
    assert sel.select(0.5, 2.5, 0.0).mode == MODE_CRUMB        # 暢通未滿 1 s，不切回
    sel.scan_provider = lambda: box
    assert sel.select(0.6, 2.5, 0.0).mode == MODE_CRUMB        # 中間又被擋，計時重來
    sel.scan_provider = lambda: clear
    assert sel.select(0.7, 2.5, 0.0).mode == MODE_CRUMB
    assert sel.select(1.5, 2.5, 0.0).mode == MODE_CRUMB
    assert sel.select(1.8, 2.5, 0.0).mode == MODE_DIRECT


def test_fov_guard_with_release():
    sel = LosSelector(_cfg(), lambda: _scan([]))
    b = math.radians(-26.0)
    d = sel.select(0.0, 2.5, b)
    assert d.mode == MODE_DIRECT and d.reason == "fov_guard"
    # 退到 −22° 仍在解除門檻（25−5=20）之外
    assert sel.select(0.1, 2.5, math.radians(-22.0)).reason == "fov_guard"
    assert sel.select(0.2, 2.5, math.radians(-19.0)).reason != "fov_guard"


def test_fov_limits_are_asymmetric():
    sel = LosSelector(_cfg(), lambda: _scan([]))
    assert sel.select(0.0, 2.0, math.radians(19.0)).reason == "fov_guard"       # 左 18°
    sel2 = LosSelector(_cfg(), lambda: _scan([]))
    assert sel2.select(0.0, 2.0, math.radians(-19.0)).reason != "fov_guard"     # 右 25°


def test_stale_or_missing_scan_falls_back_with_reason():
    sel = LosSelector(_cfg())
    d = sel.select(0.0, 2.0, 0.0)
    assert (d.mode, d.reason) == (MODE_CRUMB, "scan_missing")
    sel = LosSelector(_cfg(), lambda: _scan([], age=0.8))
    d = sel.select(0.0, 2.0, math.radians(-40.0))
    assert (d.mode, d.reason) == (MODE_CRUMB, "scan_stale") and abs(d.scan_age_s - 0.8) < 1e-9


def test_los_row_fields_and_empty():
    assert set(los_row(None)) == set(LOS_FIELDS) and all(v == "" for v in los_row(None).values())
    row = los_row(LosSelector(_cfg(), lambda: _scan([])).select(0.0, 2.0, 0.0))
    assert row["los_mode"] == MODE_DIRECT and row["los_blocked"] == 0


def test_controller_steer_to_person_keeps_crumb_bookkeeping():
    cfg = replace(Config(), control_mode="breadcrumb")
    pose = RobotPose(0.0, 0.0, 0.0, 0.0)
    a, b = FollowController(cfg), FollowController(cfg)
    obs0 = TargetObservation(x=1.0, y=0.5, distance=math.hypot(1.0, 0.5), bearing=math.atan2(0.5, 1.0), timestamp=0.0)
    obs1 = TargetObservation(x=1.2, y=-0.8, distance=math.hypot(1.2, 0.8), bearing=math.atan2(-0.8, 1.2), timestamp=0.1)
    for c in (a, b):
        c.update(0.0, True, True, robot_pose=pose, target_obs=obs0)
    a.update(0.1, True, True, robot_pose=pose, target_obs=obs1)
    b.update(0.1, True, True, robot_pose=pose, target_obs=obs1, steer_to_person=True)
    assert a.last_diagnostics.heading_error_rad > 0                     # 追舊點（左邊）
    assert abs(b.last_diagnostics.heading_error_rad - obs1.bearing) < 1e-9
    assert a.trail.points == b.trail.points


def test_pipeline_off_by_default():
    p = FollowPipeline(config=replace(Config(), control_mode="breadcrumb"))
    assert p.los is None and p.los_decision is None
    assert FollowPipeline(config=_cfg().__class__(control_mode="direct", breadcrumb_los=True)).los is None


def test_default_config_flag_off(monkeypatch):
    monkeypatch.delenv("BREADCRUMB_LOS", raising=False)
    assert Config().breadcrumb_los is False


def test_write_rows_default_fields_unchanged(tmp_path):
    from follow.runner import CSV_FIELDS, write_rows
    path = write_rows(str(tmp_path), [])
    assert open(path).readline().strip().split(",") == list(CSV_FIELDS)
    path = write_rows(str(tmp_path), [], LOS_FIELDS)
    assert open(path).readline().strip().split(",") == list(CSV_FIELDS) + LOS_FIELDS


def test_fov_guard_relaxed_when_blocked():
    """被擋時門檻放寬 8°：右 25° → 33°。"""
    box = _scan([(1.0 * math.cos(math.radians(a)), 1.0 * math.sin(math.radians(a))) for a in range(-50, 0)])
    sel = LosSelector(_cfg(los_block_hold_s=0.0), lambda: box)
    assert sel.select(0.0, 2.5, math.radians(-28.0)).reason != "fov_guard"
    d = LosSelector(_cfg(los_block_hold_s=0.0), lambda: box).select(0.0, 2.5, math.radians(-34.0))
    assert d.reason == "fov_guard" and d.blocked is True
