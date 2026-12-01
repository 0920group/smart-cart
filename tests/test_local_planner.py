"""follow/swept_geom.py（護欄弧線判斷移植）與 follow/local_planner.py（FOLLOW_AVOID）。

全部用假資料：光達掃描由矩形障礙物光線投射產生，不碰 ROS。
"""
import importlib.util
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from follow import swept_geom as sg
from follow.config import Config
from follow.local_planner import (
    AVOID_FIELDS,
    LocalPlanner,
    PlannerParams,
    avoid_row,
    camera_bearing,
    mask_target,
    plan,
)
from follow.pipeline import FollowPipeline, build_demo
from follow.types import Command
from follow.geometry import TargetObservation

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cmd_vel_guard_for_avoid", REPO / "tools/robot/cmd_vel_guard.py")
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)

N_RAYS = 360
A_MIN = -math.pi
A_INC = 2 * math.pi / N_RAYS
R_MIN, R_MAX = 0.12, 3.5
GEOM = sg.Footprint()


def raycast(boxes, lidar_x=sg.DEPLOYED_LIDAR_X_M, background=math.inf):
    """車體座標的矩形 (x0, x1, y0, y1) → 光達在 (lidar_x, 0) 的 360 條讀值。"""
    ranges = []
    for i in range(N_RAYS):
        a = A_MIN + i * A_INC
        dx, dy = math.cos(a), math.sin(a)
        best = background
        for x0, x1, y0, y1 in boxes:
            tmin, tmax = 0.0, math.inf
            ok = True
            for o, d, lo, hi in ((lidar_x, dx, x0, x1), (0.0, dy, y0, y1)):
                if abs(d) < 1e-12:
                    if not lo <= o <= hi:
                        ok = False
                    continue
                t1, t2 = (lo - o) / d, (hi - o) / d
                tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
            if ok and tmin <= tmax and tmin > 0:
                best = min(best, tmin)
        ranges.append(best)
    return ranges


def pts_of(ranges):
    return sg.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, GEOM)


def deployed_guard():
    g = guard.ObstacleGeometry(front=sg.DEPLOYED_FRONT_M, rear=sg.DEPLOYED_REAR_M,
                               half_width=sg.DEPLOYED_HALF_WIDTH_M, lidar_x=sg.DEPLOYED_LIDAR_X_M,
                               lidar_y=sg.DEPLOYED_LIDAR_Y_M, lidar_yaw_deg=sg.DEPLOYED_LIDAR_YAW_DEG)
    return guard.ObstacleGuard(geom=g, mask=list(sg.DEPLOYED_SCAN_MASK),          # 和護欄同一份 self_mask.conf
                               swept_path=True, swept_margin_m=sg.DEPLOYED_SWEPT_MARGIN_M,
                               side_margin_m=sg.DEPLOYED_SIDE_MARGIN_M, side_stop_m=sg.DEPLOYED_SIDE_STOP_M,
                               stop_below_mps=sg.DEPLOYED_STOP_BELOW_MPS)


def guard_apply(ranges, v, w):
    og = deployed_guard()
    og.on_scan(ranges, A_MIN, A_INC, R_MIN, R_MAX, 0.0)
    return og.apply(v, w, 0.0)


CAM = dict(camera_yaw_deg=5.5, camera_lateral_m=-0.11, camera_forward_m=-0.025)   # 實車的相機外參
BOX_CENTER = [(1.2, 1.5, -0.2, 0.2)]          # 正前方 1.2 m、寬 0.4 m（外圈 0.15 後 1.0 m 已來不及，見 test_box_center_at_1m_now_no_admissible）
TARGET_BEHIND = (3.0, 0.0)                    # 箱子正後方 2 m


# --- 1. 共用弧線判斷與護欄一致 -------------------------------------------------------------------

def test_constants_match_guard():
    for name in ("OBSTACLE_MARGIN_M", "OBSTACLE_STOP_M", "OBSTACLE_SLOW_M", "SWEPT_HORIZON_S", "SWEPT_DT_S",
                 "SWEPT_KEEP_SLOW_M", "SWEPT_KEEP_STOP_M", "SWEPT_MIN_LINEAR", "SWEPT_EXT_STEP_M",
                 "GAP_DECREASE_EPS_M"):
        assert getattr(sg, name) == getattr(guard, name), name


def test_deployed_params_match_deploy_guard_sh():
    text = (REPO / "tools/robot/deploy_guard.sh").read_text()
    base = re.search(r"^BASE=\((.*?)\)", text, re.M | re.S).group(1)
    new = re.search(r"^NEW=\((.*?)\)", text, re.M).group(1)

    def arg(src, flag):
        return float(re.search(re.escape(flag) + r"\s+(-?[0-9.]+)", src).group(1))
    assert arg(base, "--footprint-front-m") == sg.DEPLOYED_FRONT_M
    assert arg(base, "--footprint-rear-m") == sg.DEPLOYED_REAR_M
    assert arg(base, "--footprint-half-width-m") == sg.DEPLOYED_HALF_WIDTH_M
    assert arg(base, "--lidar-offset-x-m") == sg.DEPLOYED_LIDAR_X_M
    assert arg(base, "--lidar-offset-y-m") == sg.DEPLOYED_LIDAR_Y_M
    assert arg(base, "--lidar-yaw-deg") == sg.DEPLOYED_LIDAR_YAW_DEG
    assert arg(new, "--swept-margin-m") == sg.DEPLOYED_SWEPT_MARGIN_M
    assert arg(new, "--side-margin-m") == sg.DEPLOYED_SIDE_MARGIN_M
    assert arg(new, "--side-stop-m") == sg.DEPLOYED_SIDE_STOP_M
    assert arg(new, "--stop-below-mps") == sg.DEPLOYED_STOP_BELOW_MPS
    assert "--obstacle-margin-m" not in base + new          # 用護欄預設 OBSTACLE_MARGIN_M


def _random_scan(rng):
    ranges = np.full(N_RAYS, math.inf)
    for _ in range(rng.integers(1, 5)):
        c = rng.integers(0, N_RAYS)
        width = rng.integers(3, 40)
        r0 = rng.uniform(0.15, 1.8)
        for k in range(c - width // 2, c + width // 2):
            ranges[k % N_RAYS] = r0 + rng.uniform(-0.02, 0.02)
    ranges[rng.integers(0, N_RAYS, 5)] = rng.choice([0.0, np.nan, 0.05, 9.0])     # 無效讀值
    return list(ranges)


def test_scan_to_points_matches_guard():
    rng = np.random.default_rng(0)
    gg = deployed_guard().geom
    for _ in range(50):
        ranges = _random_scan(rng)
        mine = pts_of(ranges)
        ref = np.array(guard.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, gg,
                                            sg.DEPLOYED_SCAN_MASK)).reshape(-1, 2)
        assert mine.shape == ref.shape
        assert np.allclose(mine, ref, atol=1e-12)


def test_swept_distance_and_side_match_guard_random():
    rng = np.random.default_rng(1)
    gg = deployed_guard().geom
    n_hit = 0
    for _ in range(300):
        ranges = _random_scan(rng)
        pts = pts_of(ranges)
        ref_pts = guard.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, gg, sg.DEPLOYED_SCAN_MASK)
        v, w = rng.uniform(0.02, 0.22), rng.uniform(-1.2, 1.2)
        for margin, horizon, reach in ((0.05, 1.0, 0.8), (0.15, 1.0, 0.15), (0.05, 1.5, 2.0)):
            a = sg.swept_distance(pts, GEOM, v, w, margin, horizon, 0.1, reach)
            b = guard.swept_distance(ref_pts, gg, v, w, margin, horizon, 0.1, reach)
            assert (a is None) == (b is None)
            if a is not None:
                n_hit += 1
                assert a == pytest.approx(b, abs=1e-9)
        assert sg.side_nearest(pts, GEOM, 0.15) == pytest.approx(guard.side_nearest(ref_pts, gg, 0.15))
    assert n_hit > 100                         # 隨機場景真的有碰撞，不是全部空的


def test_guard_motion_matches_guard_apply_random():
    """同一筆 /scan、同一道前進指令：移植版的 linear 與『是否被改』和部署參數的 ObstacleGuard.apply 逐筆相同。"""
    rng = np.random.default_rng(2)
    changed = unchanged = 0
    for _ in range(300):
        ranges = _random_scan(rng)
        v, w = rng.uniform(0.02, 0.22), rng.uniform(-1.2, 1.2)
        lin, ang, reason = sg.guard_motion(pts_of(ranges), GEOM, sg.GuardParams(), v, w)
        g_lin, g_ang = guard_apply(ranges, v, w)
        assert lin == pytest.approx(g_lin, abs=1e-9)
        assert (reason is None) == (g_lin == v and g_ang == w)
        if reason is None:
            unchanged += 1
        else:
            changed += 1
            if g_lin >= sg.SWEPT_MIN_LINEAR:   # 護欄只在 lin 很小時另外限制原地轉角
                assert ang == pytest.approx(g_ang, abs=1e-9)
    assert changed > 30 and unchanged > 30


# --- 2. 規劃器情境 --------------------------------------------------------------------------------

def test_open_space_passthrough():
    d = plan(pts_of(raycast([])), TARGET_BEHIND, 0.15, 0.07, PlannerParams(**CAM))
    assert not d.active and d.reason == "clear" and (d.v, d.w) == (0.15, 0.07)


def test_low_speed_passthrough():
    d = plan(pts_of(raycast(BOX_CENTER)), TARGET_BEHIND, 0.0, 0.3, PlannerParams(**CAM))
    assert not d.active and d.reason == "low_speed" and (d.v, d.w) == (0.0, 0.3)


def test_box_ahead_picks_side_arc_in_fov():
    ranges = raycast(BOX_CENTER)
    p = PlannerParams(**CAM)
    d = plan(pts_of(ranges), TARGET_BEHIND, 0.15, 0.0, p)
    assert d.active and d.reason == "avoid"
    assert d.req_clear_m < p.engage_clear_m
    assert abs(d.w) >= 0.2 and d.side != 0
    assert d.choice_clear_m > p.admissible_clear_m
    assert abs(d.pred_bearing_deg) <= p.hfov_deg / 2 - p.fov_margin_deg
    assert d.n_admissible > 0
    assert guard_apply(ranges, d.v, d.w) == (d.v, d.w)      # 真的護欄不會改這道指令


def test_box_center_at_1m_now_no_admissible():
    """外圈 0.15：正中 0.4 m 寬的箱子要讓開 0.51 m，到 1.0 m 才看到時，轉得開的弧線都會讓人出畫面 → 停車（交給護欄與第二層）。"""
    d = plan(pts_of(raycast([(1.0, 1.3, -0.2, 0.2)])), TARGET_BEHIND, 0.15, 0.0, PlannerParams(**CAM))
    assert d.reason == "no_admissible" and d.v == 0.0


def test_box_blocks_left_half_turns_right_small():
    ranges = raycast([(1.2, 1.5, 0.0, 0.4)])
    p = PlannerParams(**CAM)
    d = plan(pts_of(ranges), TARGET_BEHIND, 0.15, 0.0, p)
    assert d.active and d.reason == "avoid"
    assert d.w < 0 and abs(d.w) <= 0.3
    full = plan(pts_of(raycast(BOX_CENTER)), TARGET_BEHIND, 0.15, 0.0, p)
    assert abs(d.w) <= abs(full.w)                # 只擋一半比整個擋住偏得少
    assert guard_apply(ranges, d.v, d.w) == (d.v, d.w)


def test_target_beside_box_is_masked():
    tx, ty = 1.35, 0.55                           # 箱子左緣 y=0.2，人的邊緣在 0.2 m 外
    person = (tx - 0.1, tx + 0.1, ty - 0.1, ty + 0.1)
    ranges = raycast(BOX_CENTER + [person])
    target = (math.hypot(tx, ty), math.atan2(ty, tx))
    pts = pts_of(ranges)
    kept = mask_target(pts, (tx, ty), 0.35)
    assert np.all(np.hypot(kept[:, 0] - tx, kept[:, 1] - ty) > 0.35)
    assert len(kept) < len(pts)                   # 人的點確實被拿掉
    p = PlannerParams(**CAM)
    no_person = pts_of(raycast(BOX_CENTER))
    for w_req in (0.0, 0.5):
        # 遮罩後的決策與「場景裡沒有人」完全相同
        assert plan(pts, target, 0.15, w_req, p) == plan(no_person, target, 0.15, w_req, p)
    # 朝人走（ω=0.5）：遮罩後路徑淨空、不介入；不遮罩時會把人當障礙物而介入
    masked = plan(pts, target, 0.15, 0.5, p)
    unmasked = plan(pts, target, 0.15, 0.5, replace(p, target_mask_m=0.0))
    assert masked.reason == "clear" and not masked.active
    assert unmasked.reason == "avoid" and unmasked.active and unmasked.req_clear_m < masked.req_clear_m


def test_target_none_no_mask_no_fov():
    d = plan(pts_of(raycast(BOX_CENTER)), None, 0.15, 0.0, PlannerParams(**CAM))
    assert d.reason == "avoid" and d.pred_bearing_deg is None


def test_dead_end_no_admissible():
    walls = [(-0.4, 0.9, 0.30, 0.40), (-0.4, 0.9, -0.40, -0.30), (0.9, 1.0, -0.40, 0.40)]
    d = plan(pts_of(raycast(walls)), TARGET_BEHIND, 0.15, 0.1, PlannerParams(**CAM))
    assert d.reason == "no_admissible" and d.active
    assert d.v == 0.0 and d.w == 0.1 and d.n_admissible == 0


def test_hysteresis_prev_side_wins_when_symmetric():
    p = PlannerParams()                           # 相機在中線、不偏航：左右對稱
    pts = pts_of(raycast(BOX_CENTER))
    left = plan(pts, TARGET_BEHIND, 0.15, 0.0, p, prev_side=1)
    right = plan(pts, TARGET_BEHIND, 0.15, 0.0, p, prev_side=-1)
    assert left.side == 1 and right.side == -1


def test_hysteresis_no_flip_over_ticks():
    """左右分數接近、場景每拍有一點雜訊時，不會逐拍換邊。"""
    p = PlannerParams()
    planner = LocalPlanner(p)
    rng = np.random.default_rng(3)
    sides = []
    for k in range(12):
        dy = rng.uniform(-0.01, 0.01)
        pts = pts_of(raycast([(1.2, 1.5, -0.2 + dy, 0.2 + dy)]))
        d = planner.step(0.1 * k, pts, 0.05, TARGET_BEHIND, 0.15, 0.0)
        assert d.reason == "avoid"
        sides.append(d.side)
    assert len(set(sides)) == 1


def test_hysteresis_forgets_after_hold():
    p = PlannerParams()
    planner = LocalPlanner(p)
    pts = pts_of(raycast(BOX_CENTER))
    planner.prev_side, planner._side_t = 1, 0.0
    assert planner.step(0.5, pts, 0.05, TARGET_BEHIND, 0.15, 0.0).side == 1
    planner.prev_side, planner._side_t = 1, 0.0
    planner.step(5.0, pts, 0.05, TARGET_BEHIND, 0.15, 0.0)
    assert planner.prev_side in (-1, 1)          # 超過 side_hold_s 先清掉再重新選


def test_scan_stale_no_intervention():
    planner = LocalPlanner(PlannerParams(**CAM), scan_max_age_s=0.3)
    pts = pts_of(raycast(BOX_CENTER))
    d = planner.step(0.0, pts, 0.31, TARGET_BEHIND, 0.15, 0.0)
    assert not d.active and d.reason == "scan_stale" and (d.v, d.w) == (0.15, 0.0)
    d = planner.step(0.1, None, None, TARGET_BEHIND, 0.15, 0.0)
    assert not d.active and d.reason == "no_scan"
    assert planner.step(0.2, pts, 0.29, TARGET_BEHIND, 0.15, 0.0).reason == "avoid"


def test_camera_bearing_geometry():
    p = PlannerParams(**CAM)
    # 不動時：正前方 3 m 的目標在相機座標偏右（相機在右側 0.11 m、左偏 5.5°）
    b = math.degrees(camera_bearing((3.0, 0.0), (0.0, 0.0, 0.0), p))
    assert b == pytest.approx(math.degrees(math.atan2(0.11, 3.025)) - 5.5, abs=1e-9)


def test_avoid_row_fields():
    assert avoid_row(None, None) == {k: "" for k in AVOID_FIELDS}
    d = plan(pts_of(raycast(BOX_CENTER)), TARGET_BEHIND, 0.15, 0.0, PlannerParams(**CAM))
    row = avoid_row(d, 0.05)
    assert set(row) == set(AVOID_FIELDS) and row["avoid_reason"] == "avoid" and row["avoid_active"] == 1


# --- 3. pipeline 接線 ----------------------------------------------------------------------------

def test_flag_off_no_planner_and_provider_never_called():
    def boom():
        raise AssertionError("旗標關閉時不該讀 /scan")
    pipe = FollowPipeline(config=Config(), avoid_scan_provider=boom)
    assert Config().follow_avoid is False and pipe.avoid is None


DEMO = dict(bind_rule="r0", enroll_phase=False)      # 同 test_pipeline_sim：build_demo 綁定後直接跟隨


def _demo_commands(config, provider=None):
    pipe, inputs = build_demo(config)
    if provider is not None:
        pipe._avoid_scan_provider = provider
    out = []
    for inp in inputs:
        r = pipe.step(inp)
        out.append((r.state.value, r.command.linear_x, r.command.angular_z))
    return pipe, out


def test_flag_on_open_space_same_as_flag_off():
    empty = raycast([])
    _, off = _demo_commands(Config(**DEMO))
    pipe, on = _demo_commands(Config(follow_avoid=True, **DEMO),
                              lambda: (A_MIN, A_INC, empty, R_MIN, R_MAX, 0.05))
    assert on == off
    assert pipe.avoid.counts.get("clear", 0) + pipe.avoid.counts.get("low_speed", 0) > 0
    assert set(pipe.avoid.counts) <= {"clear", "low_speed"}


def test_flag_on_stale_scan_same_as_flag_off():
    box = raycast(BOX_CENTER)
    _, off = _demo_commands(Config(**DEMO))
    pipe, on = _demo_commands(Config(follow_avoid=True, **DEMO),
                              lambda: (A_MIN, A_INC, box, R_MIN, R_MAX, 0.5))
    assert on == off and set(pipe.avoid.counts) == {"scan_stale"}


def test_flag_on_box_intervenes_only_in_following():
    box = raycast(BOX_CENTER)
    _, off = _demo_commands(Config(**DEMO, **CAM))
    pipe, on = _demo_commands(Config(follow_avoid=True, **DEMO, **CAM),
                              lambda: (A_MIN, A_INC, box, R_MIN, R_MAX, 0.05))
    diff = [(a, b) for a, b in zip(off, on) if a != b]
    assert diff and all(a[0] == "FOLLOWING" for a, _ in diff)
    assert pipe.avoid.counts.get("avoid", 0) > 0


def test_avoid_command_overrides_controller_last():
    pipe = FollowPipeline(config=replace(Config(), follow_avoid=True, **CAM),
                          avoid_scan_provider=lambda: (A_MIN, A_INC, raycast(BOX_CENTER), R_MIN, R_MAX, 0.05))
    obs = TargetObservation(x=3.0, y=0.0, distance=3.0, bearing=0.0, timestamp=0.0)
    cmd = pipe._avoid_command(0.0, Command(0.15, 0.0), obs)
    assert pipe.avoid_decision.active and cmd == Command(pipe.avoid_decision.v, pipe.avoid_decision.w)
    assert pipe.controller._last == cmd


# --- 4. AVOID_V_CAP_RATIO／AVOID_CLEAR_MARGIN_M（預設＝之前的行為）-------------------------------

def test_new_params_defaults_keep_behaviour():
    c = Config()
    assert c.avoid_v_cap_ratio == 1.0 and c.avoid_clear_margin_m == 0.0
    p = PlannerParams.from_config(c)
    assert p.v_cap_ratio == 1.0 and p.clear_margin_m == 0.0
    pts = pts_of(raycast(BOX_CENTER))
    base = PlannerParams(**CAM)
    assert plan(pts, TARGET_BEHIND, 0.15, 0.0, base) == plan(
        pts, TARGET_BEHIND, 0.15, 0.0, replace(base, v_cap_ratio=1.0, clear_margin_m=0.0))


def test_v_cap_ratio_limits_speed_when_intervening():
    pts = pts_of(raycast(BOX_CENTER))
    d = plan(pts, TARGET_BEHIND, 0.15, 0.0, PlannerParams(v_cap_ratio=0.6, **CAM))
    assert d.reason == "avoid" and d.v <= 0.6 * 0.15 + 1e-12
    # 不介入（空曠）時不受影響
    assert plan(pts_of(raycast([])), TARGET_BEHIND, 0.15, 0.0, PlannerParams(v_cap_ratio=0.6)).v == 0.15


def test_clear_margin_reduces_admissible():
    pts = pts_of(raycast(BOX_CENTER))
    a = plan(pts, TARGET_BEHIND, 0.15, 0.0, PlannerParams(**CAM))
    b = plan(pts, TARGET_BEHIND, 0.15, 0.0, PlannerParams(clear_margin_m=1.3, **CAM))
    assert b.n_admissible < a.n_admissible
    if b.reason == "avoid":
        assert b.choice_clear_m > 0.80 + 1.3


def test_new_params_from_env(monkeypatch):
    monkeypatch.setenv("AVOID_V_CAP_RATIO", "0.6")
    monkeypatch.setenv("AVOID_CLEAR_MARGIN_M", "0.05")
    p = PlannerParams.from_config(Config())
    assert p.v_cap_ratio == 0.6 and p.clear_margin_m == 0.05


# --- 5. AVOID_PATH_MARGIN_M（規劃器路徑外圈 = 護欄 keep／側邊外圈）與護欄感知的介入 ------------------

def test_path_margin_default_matches_deploy_guard_sh():
    """部署參數改了，這個測試就會失敗：規劃器外圈要跟 --swept-margin-m／--side-margin-m 一起改。"""
    new = re.search(r"^NEW=\((.*?)\)", (REPO / "tools/robot/deploy_guard.sh").read_text(), re.M).group(1)
    swept = float(re.search(r"--swept-margin-m\s+([0-9.]+)", new).group(1))
    side = float(re.search(r"--side-margin-m\s+([0-9.]+)", new).group(1))
    assert Config().avoid_path_margin_m == swept == side
    assert PlannerParams().path_margin_m == swept
    assert PlannerParams.from_config(Config()).path_margin_m == swept


def test_engages_when_guard_keep_would_change_request():
    """箱子在路徑旁、側向距離 0.12 m：0.05 外圈下直走淨空 ≥ 介入距離，但護欄 keep（0.15）會壓速度 → 一定要介入（舊版死鎖）。"""
    beside = [(0.15, 1.0, 0.28, 0.40)]
    pts = pts_of(raycast(beside))
    g_lin, _, g_reason = sg.guard_motion(pts, GEOM, sg.GuardParams(), 0.15, 0.0)
    assert g_reason in ("keep", "side") and g_lin < 0.15
    old_clear = sg.swept_distance(pts, GEOM, 0.15, 0.0, GEOM.margin, 1.5, 0.1, reach_m=2.0)
    assert old_clear is None or old_clear >= 1.5           # 舊外圈下會判 clear
    d = plan(pts, TARGET_BEHIND, 0.15, 0.0, PlannerParams(**CAM))
    assert d.reason != "clear" and d.active
    if d.reason == "avoid":
        assert sg.guard_motion(pts, GEOM, sg.GuardParams(), d.v, d.w)[2] is None


def test_engages_when_guard_side_would_change_request():
    beside = [(-0.3, 0.09, 0.26, 0.40)]                    # 車身旁 0.10 m，前方空曠
    pts = pts_of(raycast(beside))
    assert sg.guard_motion(pts, GEOM, sg.GuardParams(), 0.15, 0.0)[2] == "side"
    d = plan(pts, TARGET_BEHIND, 0.15, 0.0, PlannerParams(**CAM))
    assert d.reason != "clear"


def _path_min_gap(pts, v, w, horizon, length, step=0.01):
    gmin = math.inf
    arc_len = v * horizon
    end = sg.arc_pose(v, w, horizon)
    s = 0.0
    while s <= length + 1e-9:
        if s <= arc_len:
            x, y, th = sg.arc_pose(v, w, s / v)
        else:
            x, y, th = end[0] + (s - arc_len) * math.cos(end[2]), end[1] + (s - arc_len) * math.sin(end[2]), end[2]
        c, sn = math.cos(th), math.sin(th)
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        g = sg.rect_gap(c * dx + sn * dy, -sn * dx + c * dy, GEOM.front, GEOM.rear, GEOM.half_width)
        gmin = min(gmin, float(g.min()))
        s += step
    return gmin


def test_s2_type_choice_keeps_015_lateral_clearance():
    """S2 型（箱子擋左半、人從右側過）：選出的弧線在它宣稱的淨空距離內，車體到箱子都 ≥ 0.15 m。"""
    pts = pts_of(raycast([(1.0, 1.3, 0.1, 0.5)]))
    p = PlannerParams(**CAM)
    d = plan(pts, (3.0, math.atan2(-0.15, 3.0)), 0.15, 0.0, p)
    assert d.reason == "avoid" and d.choice_clear_m > 0.80
    assert d.w <= 0.0                                      # 往右（人那側、箱子的另一側）
    gap = _path_min_gap(pts, d.v, d.w, p.horizon_s, d.choice_clear_m)
    assert gap >= 0.15 - 0.01                              # 二分 4 次的解析度
    assert sg.guard_motion(pts, GEOM, sg.GuardParams(), d.v, d.w)[2] is None


def test_path_margin_env(monkeypatch):
    monkeypatch.setenv("AVOID_PATH_MARGIN_M", "0.2")
    assert PlannerParams.from_config(Config()).path_margin_m == 0.2
