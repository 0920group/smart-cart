"""項目 2：死結偵測與解除、舊點清除、第二版擋線走廊寬度、繞過障礙物前不切回、預設關閉。"""
import math
from dataclasses import replace

from follow.config import Config
from follow.geometry import RobotPose
from follow.los import MODE_CRUMB, MODE_DIRECT, LosSelector, ScanSnapshot
from follow.pipeline import FollowPipeline
from follow.unstick import UnstickMonitor, stale_crumb


def _cfg(**kw):
    return replace(Config(), control_mode="breadcrumb", **kw)


def _scan_world(points_body, n=360, lidar_x=-0.025, age=0.05):
    ranges = [float("inf")] * n
    for x, y in points_body:
        lx = x - lidar_x
        i = int(round(math.degrees(math.atan2(y, lx)))) % n
        ranges[i] = min(ranges[i], math.hypot(lx, y))
    return ScanSnapshot(0.0, math.radians(1.0), ranges, age)


def _box_body(pose, wx0, wx1, wy0, wy1, step=0.02):
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    out = []
    y = wy0
    while y <= wy1:
        dx, dy = wx0 - pose.x, y - pose.y
        out.append((c * dx + s * dy, -s * dx + c * dy))
        y += step
    return out


def test_unstick_enters_after_hold_only_when_off_axis():
    m = UnstickMonitor(_cfg())
    b = math.radians(-42.0)
    assert m.update(0.0, 0.0, 0.0, b) is False
    assert m.update(0.5, 0.01, 0.01, b) is False
    assert m.update(1.0, 0.0, 0.0, b) is True and m.enters == 1


def test_unstick_needs_continuous_stillness_and_angle():
    m = UnstickMonitor(_cfg())
    b = math.radians(-42.0)
    m.update(0.0, 0.0, 0.0, b)
    m.update(0.8, 0.10, 0.0, b)                  # 動了，重新計時
    assert m.update(1.2, 0.0, 0.0, b) is False
    assert m.update(2.1, 0.0, 0.0, b) is False
    assert m.update(2.2, 0.0, 0.0, b) is True
    m2 = UnstickMonitor(_cfg())
    m2.update(0.0, 0.0, 0.0, math.radians(10.0))
    assert m2.update(5.0, 0.0, 0.0, math.radians(10.0)) is False   # 人在 15° 內，不是死結


def test_unstick_hysteresis_exit_at_8_deg():
    m = UnstickMonitor(_cfg())
    m.update(0.0, 0.0, 0.0, math.radians(30.0))
    m.update(1.0, 0.0, 0.0, math.radians(30.0))
    assert m.active
    assert m.update(1.1, 0.0, 0.5, math.radians(12.0)) is True      # 12° 還沒解除
    assert m.update(1.2, 0.0, 0.5, math.radians(7.0)) is False


def test_stale_crumb_rules():
    b = math.radians(-42.0)
    d = 1.2
    assert stale_crumb((0.74, 0.0), d, b, 30.0) is True              # 舊點：方位差 42°
    assert stale_crumb((2.0 * math.cos(b), 2.0 * math.sin(b)), d, b, 30.0) is True     # 比人遠
    assert stale_crumb((0.6 * math.cos(b), 0.6 * math.sin(b)), d, b, 30.0) is False    # 往人的方向、比人近


def test_pipeline_defaults_off_and_no_fields():
    p = FollowPipeline(config=_cfg())
    assert p.unstick is None and p.los is None and p.unstick_active is False
    assert FollowPipeline(config=replace(Config(), control_mode="direct", breadcrumb_unstick=True)).unstick is None
    assert Config().breadcrumb_unstick is False and Config().breadcrumb_los_v2 is False


def _sel(scan_box, **kw):
    return LosSelector(_cfg(breadcrumb_los=True, breadcrumb_los_v2=True, los_block_hold_s=0.0, **kw), lambda: scan_box["s"])


def test_v2_corridor_is_body_plus_safety():
    """中心線旁 0.25 m 的點：第一版（0.21）不算擋，第二版（0.16＋0.15＝0.31）算。"""
    pose = RobotPose(0.0, 0.0, 0.0, 0.0)
    pts = [(1.0, 0.25), (1.0, 0.27)]
    box = {"s": _scan_world(pts)}
    v1 = LosSelector(_cfg(breadcrumb_los=True, los_block_hold_s=0.0), lambda: box["s"])
    assert v1.select(0.0, 2.5, 0.0, pose=pose).blocked is False
    assert _sel(box).select(0.0, 2.5, 0.0, pose=pose).blocked is True
    # 比 0.31 遠的不算
    box2 = {"s": _scan_world([(1.0, 0.36), (1.0, 0.38)])}
    assert _sel(box2).select(0.0, 2.5, 0.0, pose=pose).blocked is False


def test_v2_latches_until_blocker_behind_axle():
    box = {"s": None}
    sel = _sel(box)
    pose0 = RobotPose(0.0, 0.0, 0.0, 0.0)
    box["s"] = _scan_world(_box_body(pose0, 1.0, 1.0, -0.1, 0.1))
    d = sel.select(0.0, 2.5, 0.0, pose=pose0)
    assert d.mode == MODE_CRUMB and d.reason == "blocked"
    # 暢通了但還沒走過：第一版會在 1 s 後切回，第二版要鎖住
    box["s"] = _scan_world([])
    pose1 = RobotPose(0.3, 0.2, 0.0, 0.0)
    for k in range(1, 20):
        d = sel.select(k * 0.2, 2.5, 0.0, pose=pose1)
        assert d.mode == MODE_CRUMB and d.reason == "v2_latched"
    # 障礙物點到了後輪軸線之後
    pose2 = RobotPose(1.2, 0.2, 0.0, 0.0)
    d = sel.select(5.0, 2.5, 0.0, pose=pose2)
    assert d.mode == MODE_DIRECT


def test_v2_release_by_travel_and_clear_time():
    box = {"s": None}
    sel = _sel(box)
    p0 = RobotPose(0.0, 0.0, 0.0, 0.0)
    box["s"] = _scan_world(_box_body(p0, 2.0, 2.0, -0.1, 0.1))
    assert sel.select(0.0, 3.0, 0.0, pose=p0).mode == MODE_CRUMB
    box["s"] = _scan_world([])
    p1 = RobotPose(0.6, 0.3, 0.0, 0.0)              # 點還在前方，但已走 ≥0.5 m
    assert sel.select(0.5, 3.0, 0.0, pose=p1).mode == MODE_CRUMB      # 暢通剛開始
    assert sel.select(1.2, 3.0, 0.0, pose=p1).mode == MODE_CRUMB
    assert sel.select(1.6, 3.0, 0.0, pose=p1).mode == MODE_DIRECT


def test_v2_fov_guard_does_not_turn_toward_obstacle_side():
    box = {"s": None}
    sel = _sel(box)
    p0 = RobotPose(0.0, 0.0, 0.0, 0.0)
    # 障礙物在車左前方（y>0），人更左偏 40°：朝人就是朝障礙物
    b = math.radians(40.0)
    pts = [(0.8 * math.cos(b) + d, 0.8 * math.sin(b) + e) for d, e in ((0.0, 0.0), (0.02, 0.01), (0.04, 0.0))]
    box["s"] = _scan_world(pts)
    d = sel.select(0.0, 2.5, b, pose=p0)
    assert d.mode == MODE_CRUMB and d.reason == "v2_fov_held_obstacle_side"


def test_v2_fov_guard_turns_when_obstacle_on_other_side():
    box = {"s": None}
    sel = _sel(box)
    p0 = RobotPose(0.0, 0.0, 0.0, 0.0)
    # 先在正前方偏右的障礙物鎖住，人跑到右邊 −5° 外的左側 +40°
    box["s"] = _scan_world([(1.0, -0.2), (1.0, -0.22), (1.0, -0.18)])
    assert sel.select(0.0, 2.5, math.radians(-5.0), pose=p0).mode == MODE_CRUMB
    box["s"] = _scan_world([])
    d = sel.select(0.2, 2.5, math.radians(40.0), pose=p0)
    assert d.mode == MODE_DIRECT and d.reason == "fov_guard"


def test_v1_behaviour_ignores_pose_argument():
    box = {"s": _scan_world([(1.0, 0.1), (1.0, 0.12)])}
    a = LosSelector(_cfg(breadcrumb_los=True, los_block_hold_s=0.0), lambda: box["s"])
    b = LosSelector(_cfg(breadcrumb_los=True, los_block_hold_s=0.0), lambda: box["s"])
    assert a.select(0.0, 2.5, 0.0) == b.select(0.0, 2.5, 0.0, pose=RobotPose(1.0, 2.0, 0.3, 0.0))
