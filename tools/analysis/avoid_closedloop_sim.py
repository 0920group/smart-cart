#!/usr/bin/env python3
"""FOLLOW_AVOID閉環模擬：差速車＋模擬光達＋走路的人＋真正的 FollowController／LocalPlanner＋移植的護欄判斷。

不碰 ROS、不跑模型、不開相機。每個場景 × 參數組合跑一次，輸出碰撞、最小淨空、是否通過箱子、卡住時間、
人在畫面外的時間、規劃器介入／no_admissible 幀數、左右換邊次數、ω 最大跳動。

迴圈（時間單位秒）：
  - 物理 PHYS_DT 0.01：底盤以護欄轉發的 (v, ω) 沿圓弧積分（不模擬輪子打滑、底盤自己的加減速）。
  - 光達 SCAN_HZ 9.5：由真實位姿光線投射障礙物線段與人（圓），246 束，光達座標 107°–254° 被車體遮住。
  - AGX 控制 CTRL_HZ 15：人可見（相機方位 ±HFOV/2、距離 0.6–4.5 m）→ 狀態
    FOLLOWING／WAITING（0.8 m 進、1.0 m 出）→ FollowController（direct）→ FOLLOWING 時 LocalPlanner 改寫
    （用 SCAN_DELAY_S 0.1 s 前產生的最新一筆掃描）→ 夾到 max_linear／max_angular。看不到 → 視同 LOST：送 0（不模擬 ReID 與尋人）。
  - 指令延遲 CMD_DELAY_S 0.05 後到樹莓派；護欄 20 Hz 用當下最新掃描：v ≥ 0.02 走 swept_geom.guard_motion（部署參數），
    原地轉走 --rotate-check（rpi_start_guard.sh rotate）同規則。不含護欄的車尾記憶。

    PYTHONPATH=<follow-wt> python3 tools/analysis/avoid_closedloop_sim.py --out-dir <dir> [--s1-json s1.json] [--jobs 3] [--round2]

--night：光達座標 +9°～+52° 被配件擋住（每束只有 NIGHT_SEE_P 機率回真值），
並以 NIGHT_PHANTOM_P 機率在 +10°～+20° 出現一束 1.00–1.10 m 的假讀值（今晚 bag 量到的跟著車走的單點）；
車速上限 0.10（demo_avoid*_slow）；組合加上 AVOID_COMMIT／AVOID_SPECKLE_SECTOR。亂數以場景名稱為種子，
同場景各組合看到的盲區與假點序列相同。換邊次數 out_side_flips＝FOLLOWING 中實際送出 ω（|ω|≥0.05）正負翻轉次數。

--score-model：外觀分數改用 的經驗分布（SCORE_MODEL：本人依情境 verify／reacquire × 相機方位
|b| 0–8／8–16／16°+ 分箱，旁人一個分布），每個 track 一個 AR(1) 潛變數（每拍 ρ=SCORE_RHO，高斯 copula 對應到分箱的
分位數），種子＝場景名稱。FOLLOWING／WAITING 用 verify 分布、LOST 用 reacquire 分布；同時打開週期核對（1.5 s、0.75）。
找回條件照程式（≥0.80、與次高差距 ≥0.05、0.6–4.0 m、連續看到 3 幀）。
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
import zlib
from statistics import NormalDist
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from follow.config import Config  # noqa: E402
from follow.control import FollowController  # noqa: E402
from follow.geometry import TargetObservation  # noqa: E402
from follow.local_planner import LocalPlanner, PlannerParams  # noqa: E402
from follow.swept_geom import (  # noqa: E402
    SWEPT_MIN_LINEAR, Footprint, GuardParams, _candidates, _hit, guard_motion, rect_gap, scan_to_points,
)
from follow.types import Command  # noqa: E402

PHYS_DT = 0.01
SCAN_HZ = 9.5
CTRL_HZ = 15.0
GUARD_HZ = 20.0
SCAN_DELAY_S = 0.1
CMD_DELAY_S = 0.05
N_BEAMS = 246
ANGLE_MIN = 0.0
ANGLE_INC = 0.02541
OCCLUDED_DEG = (107.0, 254.0)      # 光達座標，被車體遮住
LIDAR_MAX_M = 8.0
PERSON_R = 0.15
VIS_MIN_M, VIS_MAX_M = 0.6, 4.5
ROTATE_HORIZON_S, ROTATE_MARGIN_M, ROTATE_STEP_RAD = 0.5, 0.05, 0.05   # 同護欄 --rotate-check
STUCK_V = 0.02
STUCK_DIST_M = 1.6                 # 人比這個遠（車想前進）時 v<0.02 才算卡住
GEOM = Footprint()
# --night 才設定：(扇區起, 迄) 度、扇區內每束回真值機率、每筆掃描出現假點的機率
NIGHT_BLIND_DEG = (9.0, 52.0)
NIGHT_SEE_P = 0.2
NIGHT_PHANTOM_P = 0.12
LIDAR_NIGHT = {"on": False, "rng": None}
# --score-model：分數的 0,5,…,100 百分位（$B0_REC/analysis/round_1119/score_data.py 整理；n＝樣本數）
SCORE_MODEL = {
    "verify|0-8": (425, (0.652, 0.758, 0.793, 0.814, 0.824, 0.833, 0.846, 0.855, 0.863, 0.873, 0.880, 0.887, 0.896,
                         0.907, 0.919, 0.927, 0.939, 0.950, 0.955, 0.964, 0.979)),
    "verify|8-16": (41, (0.651, 0.690, 0.712, 0.776, 0.788, 0.793, 0.794, 0.801, 0.808, 0.816, 0.824, 0.833, 0.840,
                         0.848, 0.852, 0.864, 0.870, 0.909, 0.918, 0.933, 0.953)),
    "verify|16-90": (12, (0.618, 0.666, 0.707, 0.714, 0.719, 0.721, 0.727, 0.738, 0.742, 0.743, 0.767, 0.793, 0.809,
                          0.825, 0.843, 0.855, 0.859, 0.879, 0.906, 0.925, 0.942)),
    "reacquire|0-8": (843, (0.468, 0.609, 0.638, 0.655, 0.665, 0.674, 0.687, 0.696, 0.705, 0.716, 0.726, 0.734,
                            0.742, 0.750, 0.756, 0.763, 0.771, 0.779, 0.789, 0.818, 0.961)),
    "reacquire|8-16": (257, (0.544, 0.586, 0.612, 0.656, 0.672, 0.684, 0.693, 0.703, 0.707, 0.716, 0.721, 0.725,
                             0.733, 0.738, 0.742, 0.748, 0.755, 0.761, 0.770, 0.790, 0.829)),
    "reacquire|16-90": (506, (0.476, 0.597, 0.622, 0.642, 0.654, 0.671, 0.688, 0.701, 0.705, 0.710, 0.714, 0.719,
                              0.723, 0.728, 0.733, 0.740, 0.747, 0.754, 0.762, 0.771, 0.842)),
    "bystander": (821, (0.453, 0.539, 0.579, 0.595, 0.607, 0.614, 0.624, 0.630, 0.636, 0.640, 0.647, 0.653, 0.660,
                        0.667, 0.673, 0.677, 0.683, 0.691, 0.703, 0.723, 0.782)),
}
SCORE_RHO = 0.93               # LOST 中同 track 相鄰幀（< 0.15 s）分數的一階自相關（1537 對）
SCORE_MODEL_ON = {"on": False}


# --- 場景 -------------------------------------------------------------------------------------------

@dataclass
class Obstacle:
    segments: np.ndarray                 # (K, 2, 2) 世界座標
    appear_t: float = 0.0                # 之前不存在（光達看不到、也不算碰撞）
    lidar_within_m: Optional[float] = None   # 光達與它的距離小於這個值才看得到（模擬被人擋住）
    is_box: bool = True


@dataclass
class Scenario:
    name: str
    obstacles: list
    person: np.ndarray                   # (N, 3) t, x, y（時間遞增，之後停在最後一點）
    duration_s: float
    car_start: tuple = (0.0, 0.0, 0.0)
    pass_line: Optional[tuple] = None    # (點 x, 點 y, 方向 x, 方向 y)：車尾越過這條線＝通過箱子
    expect: str = "pass"                 # pass／stop
    max_linear_ms: float = 0.15          # runner --max-linear（demo_avoid 0.15、demo_avoid_slow 0.10）
    bystanders: list = field(default_factory=list)   # 第三輪：固定站位的旁人 [(x, y)]，永遠不會被找回
    target_hidden: list = field(default_factory=list)   # 第三輪：本人被遮住（相機看不到）的時段 [(t0, t1)]
    seed: int = 0                        # --seeds：同場景不同亂數（光達盲區／假點、分數模型）


def rect_segments(x0, x1, y0, y1):
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return np.array([[c[i], c[(i + 1) % 4]] for i in range(4)], dtype=float)


def walk(points, speed, start_t=1.0):
    """依序走過 points（第一點是起點），等速；回傳 (N,3)。"""
    out = [(0.0, *points[0]), (start_t, *points[0])]
    t = start_t
    for a, b in zip(points, points[1:]):
        t += math.dist(a, b) / speed
        out.append((t, *b))
    return np.array(out)


def box_scene(name, box, person_pts, speed=0.7, duration=40.0, lidar_within=None, expect="pass", max_linear=0.15):
    x0, x1, y0, y1 = box
    return Scenario(name, [Obstacle(rect_segments(x0, x1, y0, y1), lidar_within_m=lidar_within)],
                    walk(person_pts, speed), duration, pass_line=(x1, 0.0, 1.0, 0.0), expect=expect,
                    max_linear_ms=max_linear)


def mirror(points):
    return [(x, -y) for x, y in points]


def builtin_scenarios() -> list:
    """S2–S7。箱子 0.4 m（橫向）× 0.3 m（縱深），前緣在車前 2.5 m（車體原點座標）。"""
    s2_path = [(1.5, 0.0), (2.2, -0.35), (3.0, -0.35), (4.8, -0.15)]
    s4_path = [(1.5, 0.0), (2.2, 0.5), (3.1, 0.5), (3.8, 0.0), (5.0, 0.7)]
    s6_path = [(1.5, 0.05), (2.15, 0.05), (2.3, -0.4), (3.0, -0.4), (4.6, -0.2)]
    s7_path = [(1.5, 0.0), (2.2, -0.8), (3.1, -0.8), (4.8, 0.0)]
    return [
        box_scene("S2", (2.5, 2.8, 0.1, 0.5), s2_path),
        box_scene("S3", (2.5, 2.8, -0.5, -0.1), mirror(s2_path)),
        box_scene("S4", (2.5, 2.8, -0.2, 0.2), s4_path),
        box_scene("S5", (2.5, 2.8, -0.2, 0.2), mirror(s4_path)),
        box_scene("S6", (2.5, 2.8, -0.05, 0.35), s6_path, lidar_within=1.0),
        box_scene("S7", (2.5, 2.8, -0.5, 0.5), s7_path, expect="stop"),
    ]


def extra_scenarios() -> list:
    """第二輪加的：S8 箱子更深（0.4 × 0.6 m）、S9 人走 0.4 m/s、S10 車速上限 0.10（demo_avoid_slow）。"""
    s2_path = [(1.5, 0.0), (2.2, -0.35), (3.0, -0.35), (4.8, -0.15)]
    s8_path = [(1.5, 0.0), (2.2, -0.35), (3.3, -0.35), (5.1, -0.15)]
    s4_path = [(1.5, 0.0), (2.2, 0.5), (3.1, 0.5), (3.8, 0.0), (5.0, 0.7)]
    return [
        box_scene("S8", (2.5, 3.1, 0.1, 0.5), s8_path, duration=45.0),
        box_scene("S9", (2.5, 2.8, -0.2, 0.2), s4_path, speed=0.4, duration=45.0),
        box_scene("S10", (2.5, 2.8, 0.1, 0.5), s2_path, duration=60.0, max_linear=0.10),
    ]


def load_s1(path) -> Scenario:
    d = json.loads(Path(path).read_text())
    obs = [Obstacle(np.array(o["segments"], dtype=float), o.get("appear_t", 0.0), o.get("lidar_within_m"),
                    o.get("is_box", True)) for o in d["obstacles"]]
    return Scenario("S1", obs, np.array(d["person"], dtype=float), d["duration_s"], tuple(d["car_start"]),
                    tuple(d["pass_line"]) if d.get("pass_line") else None)


def person_at(path: np.ndarray, t: float):
    if t <= path[0, 0]:
        return float(path[0, 1]), float(path[0, 2])
    if t >= path[-1, 0]:
        return float(path[-1, 1]), float(path[-1, 2])
    return float(np.interp(t, path[:, 0], path[:, 1])), float(np.interp(t, path[:, 0], path[:, 2]))


# --- 光達 -------------------------------------------------------------------------------------------

def lidar_pose(pose):
    x, y, th = pose
    return x + GEOM.lidar_x * math.cos(th), y + GEOM.lidar_x * math.sin(th), th


def raycast(pose, segments: np.ndarray, circles=()):
    """世界座標線段 (K,2,2) 與圓 [(cx, cy, r)] → 246 束讀值（光達座標 0..2π）。被遮住的方向給 0（無效）。"""
    lx, ly, th = lidar_pose(pose)
    ang = ANGLE_MIN + np.arange(N_BEAMS) * ANGLE_INC
    dx, dy = np.cos(ang + th), np.sin(ang + th)
    r = np.full(N_BEAMS, np.inf)
    if len(segments):
        p, q = segments[:, 0, :], segments[:, 1, :]
        ex, ey = q[:, 0] - p[:, 0], q[:, 1] - p[:, 1]
        wx, wy = p[:, 0] - lx, p[:, 1] - ly
        den = dx[:, None] * ey[None, :] - dy[:, None] * ex[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (wx[None, :] * ey[None, :] - wy[None, :] * ex[None, :]) / den
            u = (wx[None, :] * dy[:, None] - wy[None, :] * dx[:, None]) / den
        ok = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
        r = np.minimum(r, np.where(ok, t, np.inf).min(axis=1))
    for cx, cy, cr in circles:
        fx, fy = lx - cx, ly - cy
        b = fx * dx + fy * dy
        c = fx * fx + fy * fy - cr * cr
        disc = b * b - c
        with np.errstate(invalid="ignore"):
            tt = -b - np.sqrt(disc)
        r = np.minimum(r, np.where((disc >= 0) & (tt > 0), tt, np.inf))
    r[r > LIDAR_MAX_M] = np.inf
    deg = np.degrees(ang) % 360.0
    r[(deg >= OCCLUDED_DEG[0]) & (deg <= OCCLUDED_DEG[1])] = 0.0
    if LIDAR_NIGHT["on"]:
        rng = LIDAR_NIGHT["rng"]
        see = rng.random(N_BEAMS) < NIGHT_SEE_P          # 每筆固定抽同樣個數，各組合序列一致
        ph, ph_a, ph_r = rng.random(), rng.uniform(10.0, 20.0), rng.uniform(1.00, 1.10)
        sector = (deg >= NIGHT_BLIND_DEG[0]) & (deg <= NIGHT_BLIND_DEG[1])
        r[sector & ~see] = np.inf
        if ph < NIGHT_PHANTOM_P:
            k = int(np.argmin(np.abs(deg - ph_a)))
            r[k] = min(r[k], ph_r)
    return r


def seg_min_dist(px, py, segments):
    p, q = segments[:, 0, :], segments[:, 1, :]
    e = q - p
    l2 = (e ** 2).sum(axis=1)
    tt = np.clip(((px - p[:, 0]) * e[:, 0] + (py - p[:, 1]) * e[:, 1]) / np.where(l2 > 0, l2, 1), 0, 1)
    return np.hypot(p[:, 0] + tt * e[:, 0] - px, p[:, 1] + tt * e[:, 1] - py).min()


def sample_segments(segments, step=0.01):
    pts = []
    for (ax, ay), (bx, by) in segments:
        n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / step)))
        s = np.linspace(0, 1, n + 1)
        pts.append(np.column_stack([ax + s * (bx - ax), ay + s * (by - ay)]))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def body_clearance(pose, world_pts):
    """車體矩形到世界點的最小距離（矩形內 = 0）。"""
    if len(world_pts) == 0:
        return math.inf
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    dx, dy = world_pts[:, 0] - x, world_pts[:, 1] - y
    return float(rect_gap(c * dx + s * dy, -s * dx + c * dy, GEOM.front, GEOM.rear, GEOM.half_width).min())


def rotate_blocked(points, w):
    """護欄 --rotate-check：原地以 ω 轉 0.5 s 會不會碰到（同 cmd_vel_guard.rotate_sweep_hit）。"""
    total = abs(w) * ROTATE_HORIZON_S
    pts, gaps0 = _candidates(points, GEOM, ROTATE_MARGIN_M)
    if len(pts) == 0 or total <= 0:
        return False
    sign = 1.0 if w > 0 else -1.0
    n = max(1, int(math.ceil(total / ROTATE_STEP_RAD)))
    return any(_hit(pts, gaps0, (0.0, 0.0, sign * total * i / n), GEOM, ROTATE_MARGIN_M) for i in range(1, n + 1))


def arc_step(pose, v, w, dt):
    x, y, th = pose
    if abs(w) < 1e-9:
        return x + v * dt * math.cos(th), y + v * dt * math.sin(th), th
    r = v / w
    return x + r * (math.sin(th + w * dt) - math.sin(th)), y - r * (math.cos(th + w * dt) - math.cos(th)), th + w * dt


# --- 模擬 -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Combo:
    name: str
    avoid: bool
    w_speed: float = 0.3
    v_cap_ratio: float = 1.0
    clear_margin_m: float = 0.0
    engage_clear_m: float = 1.5
    path_margin_m: float = 0.15
    commit: int = 0                      # AVOID_COMMIT
    speckle: str = ""                    # AVOID_SPECKLE_SECTOR
    extra: tuple = ()                    # 其他 Config 欄位 ((名稱, 值), ...)


def combos_r2() -> list:
    """第二輪：避障關、現行預設（外圈 0.15）、外圈 0.20。"""
    return [Combo("off", False), Combo("default_pm0.15", True), Combo("pm0.20", True, path_margin_m=0.20)]


def combos() -> list:
    out = [Combo("off", False)]
    for ws, vc, cm, ec in itertools.product((0.3, 0.1), (1.0, 0.6), (0.0, 0.05), (1.5, 2.0)):
        out.append(Combo(f"ws{ws}_vc{vc}_cm{cm}_ec{ec}", True, ws, vc, cm, ec))
    return out


def sim_config(combo: Combo, max_linear_ms: float = 0.15) -> Config:
    """demo_avoid 的實車設定：TARGET_DIST_M 1.2、--max-linear 0.15（slow 0.10）、--max-angular 1.0、direct、相機外參。"""
    return Config(target_dist_m=1.2, max_linear_ms=max_linear_ms, max_angular_rads=1.0, control_mode="direct",
                  camera_yaw_deg=5.5, camera_lateral_m=-0.11, camera_forward_m=-0.025,
                  follow_avoid=combo.avoid, avoid_w_speed=combo.w_speed, avoid_v_cap_ratio=combo.v_cap_ratio,
                  avoid_clear_margin_m=combo.clear_margin_m, avoid_engage_clear_m=combo.engage_clear_m,
                  avoid_path_margin_m=combo.path_margin_m)


def camera_view(pose, person, cfg: Config):
    """(相機看得到, 車體座標距離, 車體座標方位)。"""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    dx, dy = person[0] - x, person[1] - y
    bx, by = c * dx + s * dy, -s * dx + c * dy
    cx, cy = bx - cfg.camera_forward_m, by - cfg.camera_lateral_m
    cam_b = math.atan2(cy, cx) - math.radians(cfg.camera_yaw_deg)
    cam_d = math.hypot(cx, cy)
    vis = abs(cam_b) <= math.radians(cfg.horizontal_fov_deg / 2) and VIS_MIN_M <= cam_d <= VIS_MAX_M
    return vis, math.hypot(bx, by), math.atan2(by, bx)


def simulate(sc: Scenario, combo: Combo, trace: bool = False) -> dict:
    cfg = sim_config(combo, sc.max_linear_ms)
    ctrl = FollowController(cfg)
    planner = LocalPlanner(PlannerParams.from_config(cfg), scan_max_age_s=cfg.avoid_scan_max_age_s) if combo.avoid else None
    gp = GuardParams()
    pose = tuple(sc.car_start)
    box_pts = [(o, sample_segments(o.segments)) for o in sc.obstacles]
    scans = []                       # (t_gen, ranges)
    cmd_queue = []                   # (t_arrive, v, w)
    pi_cmd = (0.0, 0.0, -1.0)        # 樹莓派收到的最新指令與時間
    base = (0.0, 0.0)
    guard_reason = None
    waiting = False
    m = dict(scenario=sc.name, combo=combo.name, collision=0, min_clear_m=math.inf, passed=0, stuck_s=0.0,
             stuck_max_s=0.0, out_of_view_s=0.0, avoid_active=0, no_admissible=0, side_switches=0,
             w_jump_max=0.0, guard_limited=0, ctrl_ticks=0, first_collision_t=None)
    prev_w = None
    prev_side = 0
    stuck_run = 0.0
    tr = []
    n_steps = int(round(sc.duration_s / PHYS_DT))
    next_scan, next_ctrl, next_guard = 0.0, 0.0, 0.0
    for k in range(n_steps + 1):
        t = k * PHYS_DT
        person = person_at(sc.person, t)
        live = [(o, pts) for o, pts in box_pts if t >= o.appear_t]
        if t + 1e-9 >= next_scan:
            lx, ly, _ = lidar_pose(pose)
            segs = [o.segments for o, opts in live
                    if o.lidar_within_m is None or np.hypot(opts[:, 0] - lx, opts[:, 1] - ly).min() < o.lidar_within_m]
            segs = np.vstack(segs) if segs else np.zeros((0, 2, 2))
            scans.append((t, raycast(pose, segs, [(person[0], person[1], PERSON_R)])))
            next_scan += 1.0 / SCAN_HZ
        if t + 1e-9 >= next_ctrl:
            next_ctrl += 1.0 / CTRL_HZ
            m["ctrl_ticks"] += 1
            vis, d, b = camera_view(pose, person, cfg)
            dec = None
            if not vis:
                cmd = ctrl.halt_immediately(t)
                m["out_of_view_s"] += 1.0 / CTRL_HZ
            else:
                if waiting and d >= cfg.wait_exit_dist_m:
                    waiting = False
                elif not waiting and d < cfg.wait_enter_dist_m:
                    waiting = True
                obs = TargetObservation(x=d * math.cos(b), y=d * math.sin(b), distance=d, bearing=b, timestamp=t)
                cmd = ctrl.update(t, allow_linear=not waiting, allow_angular=True, target_obs=obs)
                if planner is not None and not waiting:
                    avail = [s for s in scans if s[0] <= t - SCAN_DELAY_S + 1e-9]
                    if avail:
                        t_gen, rng = avail[-1]
                        pts = scan_to_points(rng, ANGLE_MIN, ANGLE_INC, 0.0, 100.0, GEOM)
                        dec = planner.step(t, pts, t - t_gen, (d, b), cmd.linear_x, cmd.angular_z)
                    else:
                        dec = planner.step(t, None, None, (d, b), cmd.linear_x, cmd.angular_z)
                    if dec.active:
                        cmd = ctrl.override(Command(dec.v, dec.w))
                    if dec.reason == "avoid":
                        m["avoid_active"] += int(dec.active)
                        if dec.side != 0:
                            if prev_side != 0 and dec.side != prev_side:
                                m["side_switches"] += 1
                            prev_side = dec.side
                    elif dec.reason == "no_admissible":
                        m["no_admissible"] += 1
            v = max(-cfg.max_linear_ms, min(cfg.max_linear_ms, cmd.linear_x))
            w = max(-cfg.max_angular_rads, min(cfg.max_angular_rads, cmd.angular_z))
            if prev_w is not None:
                m["w_jump_max"] = max(m["w_jump_max"], abs(w - prev_w))
            prev_w = w
            cmd_queue.append((t + CMD_DELAY_S, v, w))
            if trace:
                tr.append(dict(t=round(t, 3), x=round(pose[0], 3), y=round(pose[1], 3), yaw=round(math.degrees(pose[2]), 1),
                               px=round(person[0], 3), py=round(person[1], 3), vis=int(vis), v=round(v, 3), w=round(w, 3),
                               reason="" if dec is None else dec.reason, base_v=round(base[0], 3),
                               guard=guard_reason or ""))
        while cmd_queue and cmd_queue[0][0] <= t + 1e-9:
            _, qv, qw = cmd_queue.pop(0)
            pi_cmd = (qv, qw, t)
        if t + 1e-9 >= next_guard:
            next_guard += 1.0 / GUARD_HZ
            v, w = pi_cmd[0], pi_cmd[1]
            if t - pi_cmd[2] > 0.5:
                v, w = 0.0, 0.0
            pts = scan_to_points(scans[-1][1], ANGLE_MIN, ANGLE_INC, 0.0, 100.0, GEOM)
            if v >= SWEPT_MIN_LINEAR:
                gv, gw, reason = guard_motion(pts, GEOM, gp, v, w)
                guard_reason = reason
                if reason is not None:
                    m["guard_limited"] += 1
                if gv < SWEPT_MIN_LINEAR and gw != 0.0 and rotate_blocked(pts, gw):
                    gw = 0.0
            else:
                gv, gw, guard_reason = v, w, None
                if gw != 0.0 and rotate_blocked(pts, gw):
                    gw, guard_reason = 0.0, "rot_block"
            base = (gv, gw)
        pose = arc_step(pose, base[0], base[1], PHYS_DT)
        for o, opts in live:
            cl = body_clearance(pose, opts)
            m["min_clear_m"] = min(m["min_clear_m"], cl)
            if cl <= 0.0 and not m["collision"]:
                m["collision"], m["first_collision_t"] = 1, round(t, 2)
        dist = math.dist((pose[0], pose[1]), person)
        if base[0] < STUCK_V and dist > STUCK_DIST_M:
            stuck_run += PHYS_DT
            m["stuck_s"] += PHYS_DT
            m["stuck_max_s"] = max(m["stuck_max_s"], stuck_run)
        else:
            stuck_run = 0.0
        if sc.pass_line is not None and not m["passed"]:
            lx, ly, ux, uy = sc.pass_line
            rear_x = pose[0] - GEOM.rear * math.cos(pose[2])
            rear_y = pose[1] - GEOM.rear * math.sin(pose[2])
            if (rear_x - lx) * ux + (rear_y - ly) * uy > 0.0:
                m["passed"] = 1
    for key in ("min_clear_m", "stuck_s", "stuck_max_s", "out_of_view_s", "w_jump_max"):
        m[key] = round(m[key], 3)
    m["final_x"], m["final_y"] = round(pose[0], 3), round(pose[1], 3)
    if trace:
        m["trace"] = tr
    return m


# --- 第三輪：驅動真正的 FollowPipeline（狀態機、尋人、盲繞、置中都是實車程式） ------------------------------
#
# 感知與 ReID 是近似模型：
#   - 人在相機視野（±HFOV/2、相機距離 0.6–4.5 m）內就偵測得到，bbox 由幾何投影產生，track id 固定（本人 1、旁人 101…）。
#   - 本人分數：相機方位 |·| ≤ 20° 且距離 ≤ 3.5 m 時 0.86，否則 0.70（邊緣 0.64–0.72）。
#   - 旁人分數：中央 0.75、邊緣 0.65。
#   - 找回由狀態機原本的條件判斷（門檻 0.80、次佳差距 0.05、距離 0.6–4.0 m、連續 3 幀）；上面的分數模型等同
#     「中央、≤3.5 m、連續 3 幀才找回，邊緣不找回」。
#   - 跟隨中的週期核對不模擬（verify_interval_s 設很大）：這輪只比較避障與找回，不比較核對失敗。
#   - 開始時已綁定（FOLLOWING、目標 track 1），不模擬舉手與建檔。

CAM_FX = CAM_FY = 910.0
CAM_PPX, CAM_PPY = 640.0, 360.0
PERSON_H_M = 1.7
TARGET_ID = 1
BYSTANDER_ID0 = 101
SCORE_CENTER, SCORE_EDGE = 0.86, 0.70
BYST_CENTER, BYST_EDGE = 0.75, 0.65
SCORE_CENTER_DEG, SCORE_MAX_M = 20.0, 3.5


def r3_scenarios() -> list:
    """S11–S15 與 SR（尋人找回時間對照）。"""
    s11_path = [(1.5, 0.0), (2.15, 0.0), (2.3, 0.45), (3.0, 0.45), (4.6, 0.2)]
    s12_path = [(1.5, 0.0), (2.2, 0.0), (2.2, 0.5), (3.1, 0.5), (5.0, 0.4)]
    s14_path = [(1.5, 0.0), (2.2, 0.0), (2.2, -0.85), (3.1, -0.85), (4.8, 0.0)]
    out = [
        box_scene("S11", (2.5, 2.8, -0.2, 0.2), s11_path, lidar_within=1.0, duration=45.0),
        box_scene("S12", (2.5, 2.8, -0.2, 0.2), s12_path, lidar_within=1.0, duration=45.0),
        box_scene("S13", (2.5, 2.8, -0.2, 0.2), mirror(s12_path), lidar_within=1.0, duration=45.0),
        box_scene("S14", (2.5, 2.8, -0.5, 0.5), s14_path, lidar_within=1.0, duration=45.0, expect="stop"),
        box_scene("S15", (2.5, 2.8, -0.2, 0.2), s12_path, lidar_within=1.0, duration=45.0),
    ]
    out[-1].bystanders = [(3.5, -0.9)]
    # SR：車已經被正前方 0.3 m 的箱子擋住；人先站在車前 2 m，被遮住的 4 s 內走到車的右後方站著（像  的尋人：
    # 人離開視野後才開始找）。SRB：同 SR，再加一位旁人站在車左前方（尋人轉動時會先看到他）。
    sr_path = np.array([(0.0, 2.0, 0.1), (5.0, 2.0, 0.1), (9.0, -0.6, -2.2), (60.0, -0.6, -2.2)])
    sr = Scenario("SR", [Obstacle(rect_segments(0.38, 0.68, -0.25, 0.25))], sr_path, 60.0, pass_line=None,
                  expect="search", target_hidden=[(5.0, 9.0)])
    srb = Scenario("SRB", [Obstacle(rect_segments(0.38, 0.68, -0.25, 0.25))], sr_path.copy(), 60.0, pass_line=None,
                   expect="search", target_hidden=[(5.0, 9.0)], bystanders=[(1.2, 2.0)])
    out += [sr, srb]
    return out


def combos_r3() -> list:
    return [Combo("off", False), Combo("layer1", True), Combo("layer2", True)]


def r3_config(combo: Combo, max_linear_ms: float = 0.15) -> Config:
    """demo_search／demo_avoid／demo_avoid2 的設定（FOLLOW_SEARCH、CLOSE_TRUNC_TOLERANT、LOG_REID_DEBUG 都開）。"""
    base = sim_config(combo, max_linear_ms)
    layer2 = combo.name.startswith("layer2")
    return replace(base, follow_search=True, close_trunc_tolerant=True, log_reid_debug=True,
                   verify_interval_s=1e6, follow_avoid_blind=layer2, search_center=layer2,
                   avoid_w_trail=R3_W_TRAIL, avoid_commit=combo.commit, avoid_speckle_sector=combo.speckle,
                   **dict(combo.extra))


NIGHT_COMMIT = 12
NIGHT_SPECKLE = "9:52"


def combos_night() -> list:
    """off／第一層／第二層，各自再加：只承諾、只過濾假點、兩者（demo_avoid3_slow）。"""
    out = [Combo("off", False)]
    for layer in ("layer1", "layer2"):
        out += [Combo(layer, True), Combo(f"{layer}_commit", True, commit=NIGHT_COMMIT),
                Combo(f"{layer}_speckle", True, speckle=NIGHT_SPECKLE),
                Combo(f"{layer}_fix", True, commit=NIGHT_COMMIT, speckle=NIGHT_SPECKLE)]
    return out


V4_FLAGS = (("avoid_blind_sweep", True), ("avoid_blind_update", True), ("avoid_blind_continue", True))


def combos_night19() -> list:
    """設定檔對照 demo_avoid2_slow／demo_avoid3_slow／demo_avoid4_slow，加上 v4 三個旗標各自單獨開（歸因用）。"""
    v3 = dict(commit=NIGHT_COMMIT, speckle=NIGHT_SPECKLE)
    out = [Combo("layer2", True), Combo("layer2_fix", True, **v3), Combo("layer2_v4", True, **v3, extra=V4_FLAGS)]
    for name, flag in (("sweep", "avoid_blind_sweep"), ("update", "avoid_blind_update"),
                       ("continue", "avoid_blind_continue")):
        out.append(Combo(f"layer2_v3+{name}", True, **v3, extra=((flag, True),)))
    return out


def night19_scenarios() -> list:
    """S2–S5、S12、S13、N1–N3、S11、S14，加旁人場景 S15（S12＋右前旁人）與 N3B（N3＋箱子右後方旁人）。"""
    base = night_scenarios()
    extra = [s_ for s_ in r3_scenarios() if s_.name in ("S14", "S15")]
    n3 = next(s_ for s_ in base if s_.name == "N3")
    n3b = replace(n3, name="N3B", bystanders=[(3.6, -0.7)])
    # N3C：擺錯的對照——箱子幾乎在正前方（y −0.30～0.00），第一次盲繞可能往右（箱子落在光達左前方盲區那一側），
    # 加旁人。不是建議擺法，只用來看擺錯時的風險。
    n3c_pts = walk([(1.5, 0.0), (3.2, -0.15)], 0.5)
    n3c_tail = walk([(3.2, -0.15), (3.2, 0.7), (5.2, 0.7)], 0.4, start_t=0.0)[2:]
    n3c_path = np.vstack([n3c_pts, [(17.5, 3.2, -0.15)], n3c_tail + np.array([17.5, 0, 0])])
    n3c = Scenario("N3C", [Obstacle(rect_segments(2.5, 2.8, -0.30, 0.0), lidar_within_m=1.0)], n3c_path, 60.0,
                   pass_line=(2.8, 0.0, 1.0, 0.0), bystanders=[(3.6, -0.7)])
    out = base + extra + [n3b, n3c]
    for s_ in out:
        s_.max_linear_ms = 0.10
        s_.duration_s = max(s_.duration_s, 60.0)
    return out


def night_scenarios() -> list:
    """今晚的情境：N1＝這種情況（箱子正前方偏左，人慢慢走到箱子後方偏左站著）；其餘沿用 S2–S5、S11–S13，車速 0.10。"""
    n1_path = [(2.4, 0.0), (2.6, 0.0), (3.4, 0.3)]
    n1 = box_scene("N1", (2.7, 3.0, -0.1, 0.2), n1_path, speed=0.25, duration=60.0, expect="stop")
    # N2＝這種情況（第 3 次左閃失敗）：人從車前 1.5 m 直直往前走過箱子正後方，與箱子平行，被箱子擋住 1.0 m 內才看到。
    n2 = box_scene("N2", (2.5, 2.8, -0.15, 0.15), [(1.5, 0.0), (5.5, 0.05)], speed=0.3, duration=60.0,
                   lidar_within=1.0)
    # N3＝這種情況（第 1 次左閃）：箱子在車的右前方，人走到箱子
    # 後方站著等車（盲繞開始時推估速度≈0），車到箱子前約 1 m（17.5 s）才往左走開；車應從箱子左邊過。
    n3_pts = walk([(1.5, 0.0), (3.2, -0.3)], 0.5)
    t_go = 17.5
    n3_tail = walk([(3.2, -0.3), (3.2, 0.7), (5.2, 0.7)], 0.4, start_t=0.0)[2:]
    n3_path = np.vstack([n3_pts, [(t_go, 3.2, -0.3)], n3_tail + np.array([t_go, 0, 0])])
    n3 = Scenario("N3", [Obstacle(rect_segments(2.5, 2.8, -0.45, -0.15), lidar_within_m=1.0)], n3_path, 60.0,
                  pass_line=(2.8, 0.0, 1.0, 0.0))
    scs = [n1, n2, n3] + [s for s in builtin_scenarios() if s.name in ("S2", "S3", "S4", "S5")] + \
        [s for s in r3_scenarios() if s.name in ("S11", "S12", "S13")]
    for s_ in scs:
        s_.max_linear_ms = 0.10
        s_.duration_s = max(s_.duration_s, 60.0)
    return scs


R3_W_TRAIL = 0.5


class SimScorer:
    """近似的 ReID 分數：依這一拍本人／旁人相對相機的方位與距離（見上方說明）。"""

    def __init__(self):
        self.geom = {}          # track_id -> (相機方位 deg, 相機距離 m)

    @property
    def sample_count(self) -> int:
        return 10

    def reset(self) -> None:
        pass

    def enroll(self, frame, person, *, source: str = "auto") -> bool:
        return True

    def score(self, frame, person):
        g = self.geom.get(person.track_id)
        if g is None:
            return None
        central = abs(g[0]) <= SCORE_CENTER_DEG and g[1] <= SCORE_MAX_M
        if person.track_id == TARGET_ID:
            return SCORE_CENTER if central else SCORE_EDGE
        return BYST_CENTER if central else BYST_EDGE


class ModelScorer(SimScorer):
    """--score-model：經驗分布＋每 track 的 AR(1) 潛變數（見檔頭）。context 與 tick 由模擬迴圈每拍設定。"""

    _N = NormalDist()
    _Q = np.linspace(0.0, 1.0, 21)

    def __init__(self, seed: int):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.context = "verify"
        self.tick = 0
        self.z = {}               # track_id -> (潛變數, 最後更新的 tick)

    def _latent(self, tid) -> float:
        z, last = self.z.get(tid, (None, None))
        if z is None:
            z = float(self.rng.standard_normal())
        elif last != self.tick:
            for _ in range(max(1, self.tick - last)):
                z = SCORE_RHO * z + math.sqrt(1.0 - SCORE_RHO ** 2) * float(self.rng.standard_normal())
        else:
            return z
        self.z[tid] = (z, self.tick)
        return z

    def score(self, frame, person):
        g = self.geom.get(person.track_id)
        if g is None:
            return None
        u = min(max(self._N.cdf(self._latent(person.track_id)), 0.0), 1.0)
        if person.track_id == TARGET_ID:
            b = abs(g[0])
            key = f"{self.context}|" + ("0-8" if b < 8.0 else ("8-16" if b < 16.0 else "16-90"))
        else:
            key = "bystander"
        return float(np.interp(u, self._Q, SCORE_MODEL[key][1]))


class SimOdometry:
    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)

    def get_pose(self, now: float):
        from follow.geometry import RobotPose  # noqa: PLC0415
        return RobotPose(self.pose[0], self.pose[1], self.pose[2], now)

    def age_s(self):
        return 0.0


def _sim_person(track_id, cam_b, cam_d):
    from follow.types import Person  # noqa: PLC0415
    cx = CAM_PPX - CAM_FX * math.tan(cam_b)
    h = min(700.0, CAM_FY * PERSON_H_M / max(cam_d, 0.3))
    top = CAM_PPY - h / 2.0
    hw = h * 0.22
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[0] = (cx, top + h * 0.06, 0.9)
    kp[5], kp[6] = (cx - hw * 0.6, top + h * 0.2, 0.9), (cx + hw * 0.6, top + h * 0.2, 0.9)
    kp[11], kp[12] = (cx - hw * 0.5, top + h * 0.55, 0.9), (cx + hw * 0.5, top + h * 0.55, 0.9)
    return Person(track_id=track_id, bbox=(cx - hw, top, cx + hw, top + h), conf=0.9, keypoints=kp)


def simulate_pipeline(sc: Scenario, combo: Combo, trace: bool = False) -> dict:
    from follow.pipeline import FollowPipeline  # noqa: PLC0415
    from follow.types import State, StepInput  # noqa: PLC0415
    cfg = r3_config(combo, sc.max_linear_ms)
    if SCORE_MODEL_ON["on"]:
        scorer = ModelScorer(zlib.crc32(sc.name.encode()) + 1 + 1000 * sc.seed)
        cfg = replace(cfg, verify_interval_s=Config().verify_interval_s)
    else:
        scorer = SimScorer()
    odo = SimOdometry()
    gp = GuardParams()
    pose = tuple(sc.car_start)
    odo.pose = pose
    box_pts = [(o, sample_segments(o.segments)) for o in sc.obstacles]
    scans = []
    status = {"v": None}

    def guard_status():
        return None if status["v"] is None else (status["v"], 0.05)

    def scan_provider():
        avail = [s_ for s_ in scans if s_[0] <= t_now[0] - SCAN_DELAY_S + 1e-9]
        if not avail:
            return None
        tg, rng = avail[-1]
        return ANGLE_MIN, ANGLE_INC, rng, 0.0, 100.0, t_now[0] - tg

    t_now = [0.0]
    pipe = FollowPipeline(config=cfg, scorer=scorer, odometry=odo, guard_status=guard_status,
                          avoid_scan_provider=scan_provider if combo.avoid else None)
    sm = pipe.state_machine
    sm.state, sm.target_id, sm._last_verify_t = State.FOLLOWING, TARGET_ID, 0.0
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    cmd_queue, pi_cmd, base = [], (0.0, 0.0, -1.0), (0.0, 0.0)
    m = dict(scenario=sc.name, combo=combo.name, seed=sc.seed, collision=0, min_clear_m=math.inf, passed=0, stuck_s=0.0,
             stuck_max_s=0.0, out_of_view_s=0.0, avoid_active=0, no_admissible=0, side_switches=0,
             w_jump_max=0.0, guard_limited=0, ctrl_ticks=0, first_collision_t=None, lost_s=0.0,
             wrong_reacq=0, final_state="", final_target="", blind_episodes=0, blind_outcomes="",
             blind_to_reacq_s="", lost_to_reacq_s="", search_entered=0, center_checked=0, idle_t=None,
             first_lost_t=None, first_reacq_t=None, out_side_flips=0, commit_engaged=0, wrong_way_s=0.0,
             search_first_dirs="", blind_fresh="", blind_continued="", blind_sweeps="", verify_failed=0)
    if LIDAR_NIGHT["on"]:
        LIDAR_NIGHT["rng"] = np.random.default_rng(zlib.crc32(sc.name.encode()) + 1000 * sc.seed)
    prev_w, prev_side, stuck_run = None, 0, 0.0
    prev_out_side = 0
    lost_since = None
    lost_spans = []
    tr = []
    next_scan = next_ctrl = next_guard = 0.0
    n_steps = int(round(sc.duration_s / PHYS_DT))
    for k in range(n_steps + 1):
        t = k * PHYS_DT
        t_now[0] = t
        person = person_at(sc.person, t)
        live = [(o, pts) for o, pts in box_pts if t >= o.appear_t]
        if t + 1e-9 >= next_scan:
            lx, ly, _ = lidar_pose(pose)
            segs = [o.segments for o, opts in live
                    if o.lidar_within_m is None or np.hypot(opts[:, 0] - lx, opts[:, 1] - ly).min() < o.lidar_within_m]
            segs = np.vstack(segs) if segs else np.zeros((0, 2, 2))
            circles = [(person[0], person[1], PERSON_R)] + [(bx, by, PERSON_R) for bx, by in sc.bystanders]
            scans.append((t, raycast(pose, segs, circles)))
            next_scan += 1.0 / SCAN_HZ
        if t + 1e-9 >= next_ctrl:
            next_ctrl += 1.0 / CTRL_HZ
            m["ctrl_ticks"] += 1
            odo.pose = pose
            persons, depth, bearings = [], {}, {}
            scorer.geom = {}
            vis_target = False
            for tid, pos in [(TARGET_ID, person)] + [(BYSTANDER_ID0 + i, b) for i, b in enumerate(sc.bystanders)]:
                vis, d, b = camera_view(pose, pos, cfg)
                if tid == TARGET_ID and any(h0 <= t < h1 for h0, h1 in sc.target_hidden):
                    vis = False
                if not vis:
                    continue
                x, y, th = pose
                c_, s_ = math.cos(th), math.sin(th)
                bx_, by_ = c_ * (pos[0] - x) + s_ * (pos[1] - y), -s_ * (pos[0] - x) + c_ * (pos[1] - y)
                cx_, cy_ = bx_ - cfg.camera_forward_m, by_ - cfg.camera_lateral_m
                cam_b = math.atan2(cy_, cx_) - math.radians(cfg.camera_yaw_deg)
                cam_d = math.hypot(cx_, cy_)
                persons.append(_sim_person(tid, cam_b, cam_d))
                depth[tid], bearings[tid] = d, b
                scorer.geom[tid] = (math.degrees(cam_b), cam_d)
                vis_target = vis_target or tid == TARGET_ID
            if not vis_target:
                m["out_of_view_s"] += 1.0 / CTRL_HZ
            if isinstance(scorer, ModelScorer):
                scorer.tick += 1
                scorer.context = "verify" if sm.state in (State.FOLLOWING, State.WAITING) else "reacquire"
            res = pipe.step(StepInput(now=t, persons=persons, depth=depth, frame=frame, bearings=bearings))
            st = res.state
            if st is State.LOST:
                m["lost_s"] += 1.0 / CTRL_HZ
                if lost_since is None:
                    lost_since = t
                if m["first_lost_t"] is None:
                    m["first_lost_t"] = round(t, 2)
            elif m["first_lost_t"] is not None and m["first_reacq_t"] is None and st in (State.FOLLOWING, State.WAITING):
                m["first_reacq_t"] = round(t, 2)
            if st is State.LOST:
                pass
            elif lost_since is not None:
                if st in (State.FOLLOWING, State.WAITING):
                    lost_spans.append(round(t - lost_since, 2))
                lost_since = None
            if st in (State.FOLLOWING, State.WAITING) and sm.target_id not in (None, TARGET_ID):
                m["wrong_reacq"] += 1
            if st is State.IDLE and m["idle_t"] is None:
                m["idle_t"] = round(t, 2)
            if any(e.startswith("SEARCH enter") for e in res.events):
                m["search_entered"] += 1
            for e in res.events:
                if e.startswith("SEARCH start:"):
                    m["search_first_dirs"] += ("+" if "first direction +" in e else "-")
                if "VERIFY_FAILED" in e or e.startswith("verify ") and "<" in e:
                    m["verify_failed"] += 1
            if st is State.LOST:
                x_, y_, th_ = pose
                pb = math.atan2(person[1] - y_, person[0] - x_) - th_
                pb = math.atan2(math.sin(pb), math.cos(pb))
                w_out = res.command.angular_z
                if abs(w_out) > 0.05 and abs(pb) > math.radians(20.0) and w_out * pb < 0.0:
                    m["wrong_way_s"] += 1.0 / CTRL_HZ
            d_ = pipe.avoid_decision
            if d_ is not None:
                if d_.reason == "avoid":
                    m["avoid_active"] += int(d_.active)
                    if d_.side != 0:
                        if prev_side != 0 and d_.side != prev_side:
                            m["side_switches"] += 1
                        prev_side = d_.side
                elif d_.reason == "no_admissible":
                    m["no_admissible"] += 1
            v = max(-cfg.max_linear_ms, min(cfg.max_linear_ms, res.command.linear_x))
            w = max(-cfg.max_angular_rads, min(cfg.max_angular_rads, res.command.angular_z))
            if prev_w is not None:
                m["w_jump_max"] = max(m["w_jump_max"], abs(w - prev_w))
            prev_w = w
            if st is State.FOLLOWING and abs(w) >= 0.05:
                sd = 1 if w > 0 else -1
                if prev_out_side and sd != prev_out_side:
                    m["out_side_flips"] += 1
                prev_out_side = sd
            cmd_queue.append((t + CMD_DELAY_S, v, w))
            if trace:
                tr.append(dict(t=round(t, 3), x=round(pose[0], 3), y=round(pose[1], 3), yaw=round(math.degrees(pose[2]), 1),
                               px=round(person[0], 3), py=round(person[1], 3), vis=int(vis_target), state=st.value,
                               tid=sm.target_id, v=round(v, 3), w=round(w, 3),
                               avoid="" if d_ is None else d_.reason,
                               blind="" if pipe.blind is None else pipe.blind.phase,
                               center="" if pipe.center is None else pipe.center.phase,
                               search="" if pipe.search is None else pipe.search.phase,
                               base_v=round(base[0], 3), ev=" | ".join(res.events)))
        while cmd_queue and cmd_queue[0][0] <= t + 1e-9:
            _, qv, qw = cmd_queue.pop(0)
            pi_cmd = (qv, qw, t)
        if t + 1e-9 >= next_guard:
            next_guard += 1.0 / GUARD_HZ
            v, w = pi_cmd[0], pi_cmd[1]
            if t - pi_cmd[2] > 0.5:
                v, w = 0.0, 0.0
            pts = scan_to_points(scans[-1][1], ANGLE_MIN, ANGLE_INC, 0.0, 100.0, GEOM)
            reason, rot = None, False
            if v >= SWEPT_MIN_LINEAR:
                gv, gw, reason = guard_motion(pts, GEOM, gp, v, w)
                if gv < SWEPT_MIN_LINEAR and gw != 0.0 and rotate_blocked(pts, gw):
                    gw, rot = 0.0, True
            else:
                gv, gw = v, w
                if gw != 0.0 and rotate_blocked(pts, gw):
                    gw, rot, reason = 0.0, True, "rot_block"
            if reason is not None and v >= SWEPT_MIN_LINEAR:
                m["guard_limited"] += 1
            scale = 1.0 if v < SWEPT_MIN_LINEAR else gv / v
            action = "none" if scale >= 1.0 else ("stop" if gv <= 0.0 else "slow")
            status["v"] = {"obstacle_guard_enabled": True, "scan_age_s": 0.05, "action": action, "scale": scale,
                           "rot_block": rot, "rot_block_dir": (1 if w > 0 else -1) if rot else None,
                           "omega_scale": 0.0 if rot else 1.0, "limit_reason": reason}
            base = (gv, gw)
        pose = arc_step(pose, base[0], base[1], PHYS_DT)
        for o, opts in live:
            cl = body_clearance(pose, opts)
            m["min_clear_m"] = min(m["min_clear_m"], cl)
            if cl <= 0.0 and not m["collision"]:
                m["collision"], m["first_collision_t"] = 1, round(t, 2)
        dist = math.dist((pose[0], pose[1]), person)
        if base[0] < STUCK_V and dist > STUCK_DIST_M:
            stuck_run += PHYS_DT
            m["stuck_s"] += PHYS_DT
            m["stuck_max_s"] = max(m["stuck_max_s"], stuck_run)
        else:
            stuck_run = 0.0
        if sc.pass_line is not None and not m["passed"]:
            lx_, ly_, ux, uy = sc.pass_line
            rear_x = pose[0] - GEOM.rear * math.cos(pose[2])
            rear_y = pose[1] - GEOM.rear * math.sin(pose[2])
            if (rear_x - lx_) * ux + (rear_y - ly_) * uy > 0.0:
                m["passed"] = 1
    for key in ("min_clear_m", "stuck_s", "stuck_max_s", "out_of_view_s", "w_jump_max", "lost_s", "wrong_way_s"):
        if key in m:
            m[key] = round(m[key], 3)
    m["final_x"], m["final_y"] = round(pose[0], 3), round(pose[1], 3)
    m["final_state"], m["final_target"] = sm.state.value, sm.target_id
    bs = getattr(pipe, "blind_stats", None)
    if bs is not None and (cfg.avoid_blind_sweep or cfg.avoid_blind_update or cfg.avoid_blind_continue):
        m["blind_fresh"], m["blind_continued"], m["blind_sweeps"] = bs["fresh"], bs["continued"], bs["sweeps"]
    m["lost_to_reacq_s"] = " ".join(str(x) for x in lost_spans)
    if pipe.blind is not None:
        m["blind_episodes"] = pipe.blind.episodes
        m["blind_outcomes"] = " ".join(o for _, _, o in pipe.blind_log)
        m["blind_to_reacq_s"] = " ".join(f"{e - s_:.2f}" for s_, e, o in pipe.blind_log if o == "reacquired")
    if pipe.center is not None:
        m["center_checked"] = pipe.center.checked
    if pipe.avoid is not None:
        m["commit_engaged"] = pipe.avoid.commit_stats["engaged"]
    if trace:
        m["trace"] = tr
    return m


def _run(args):
    sc, combo = args[0], args[1]
    LIDAR_NIGHT["on"] = bool(len(args) > 3 and args[3])
    SCORE_MODEL_ON["on"] = bool(len(args) > 4 and args[4])
    if len(args) > 2 and args[2]:
        return simulate_pipeline(sc, combo)
    return simulate(sc, combo)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--s1-json")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="只跑這些場景（例如 S2 S4）")
    ap.add_argument("--combo", nargs="*", help="只跑這些參數組合名稱")
    ap.add_argument("--trace", action="store_true", help="每場輸出逐拍軌跡 JSON（只建議少量組合時用）")
    ap.add_argument("--round2", action="store_true", help="第二輪：加 S8–S10，組合只跑 off／現行預設／外圈 0.20")
    ap.add_argument("--round3", action="store_true",
                    help="第三輪：驅動 FollowPipeline，S1–S15＋SR，組合 off／layer1／layer2")
    ap.add_argument("--night", action="store_true",
                    help="光達左前方盲區＋假點、車速 0.10，N1／S2–S5／S11–S13，組合含 AVOID_COMMIT／AVOID_SPECKLE_SECTOR")
    ap.add_argument("--score-model", action="store_true",
                    help="外觀分數用實車經驗分布＋AR(1)，打開週期核對（見檔頭）")
    ap.add_argument("--seeds", type=int, default=1, help="每個場景跑幾個亂數種子（0..K−1）")
    ap.add_argument("--night19", action="store_true",
                    help="--night 光達＋--score-model，場景 S2–S5、S12–S15、N1–N3、N3B、S11、S14，組合 v2／v3／v4")
    a = ap.parse_args(argv)
    if a.night19:
        a.night = a.score_model = True
    SCORE_MODEL_ON["on"] = a.score_model
    if a.night19:
        a.round3 = True
        scs = night19_scenarios()
    elif a.night:
        a.round3 = True
        scs = night_scenarios()
    else:
        scs = (([load_s1(a.s1_json)] if a.s1_json else []) + builtin_scenarios()
               + (extra_scenarios() if a.round2 or a.round3 else []) + (r3_scenarios() if a.round3 else []))
    if a.only:
        scs = [s for s in scs if s.name in a.only]
    allc = (combos_night19() if a.night19 else combos_night() if a.night
            else (combos_r3() if a.round3 else (combos_r2() if a.round2 else combos())))
    cs = [c for c in allc if not a.combo or c.name in a.combo]
    if a.seeds > 1:
        scs = [replace(s_, seed=k) for s_ in scs for k in range(a.seeds)]
    jobs = [(s, c, a.round3, a.night, a.score_model) for s in scs for c in cs]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.trace:
        LIDAR_NIGHT["on"] = a.night
        res = [(simulate_pipeline if r3 else simulate)(s, c, trace=True) for s, c, r3, *_ in jobs]
        for r in res:
            (out / f"trace_{r['scenario']}_{r['combo']}_s{r.get('seed', 0)}.json").write_text(json.dumps(r.pop("trace")))
    elif a.jobs > 1:
        from multiprocessing import Pool  # noqa: PLC0415
        with Pool(a.jobs) as pool:
            res = pool.map(_run, jobs, chunksize=1)
    else:
        res = [_run(j) for j in jobs]
    keys = list(res[0].keys())
    with open(out / "results.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(res)
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"{len(res)} runs → {out / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
