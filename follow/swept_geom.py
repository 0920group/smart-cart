"""護欄（tools/robot/cmd_vel_guard.py）的車體輪廓與沿路徑碰撞判斷，移植到 follow/。

為什麼是移植不是 import：cmd_vel_guard.py 是單檔部署到樹莓派（deploy_guard.sh 只 scp 這一支），
不能改成 import 共用模組；護欄已部署的行為也不准動。所以這裡照抄判斷規則，並由
tests/test_swept_geom.py 對同一組輸入逐筆比對護欄的函式（常數、deploy_guard.sh 的參數也一起比對），
確保「規劃器判斷可以走的弧線，護欄不會擋」。

和護欄唯一的差別是實作：點的碰撞判斷用 numpy 一次算完（規劃器每拍要評估約 70 條弧線，
純 Python 逐點迴圈在 AGX 上太慢）；取樣站點、二分次數、「已在外圈內的點要真的變近才算」都相同。
不含護欄的車尾盲區記憶（--scan-memory-s）：那要護欄自己的 odom 歷史，AGX 這邊沒有（已知限制）。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

# --- 與 cmd_vel_guard.py 相同的常數（tests/test_swept_geom.py 逐一比對）---------------------------
OBSTACLE_MARGIN_M = 0.05
OBSTACLE_STOP_M = 0.30
OBSTACLE_SLOW_M = 0.80
SWEPT_HORIZON_S = 1.0
SWEPT_DT_S = 0.1
SWEPT_KEEP_SLOW_M = 0.15
SWEPT_KEEP_STOP_M = 0.03
SWEPT_MIN_LINEAR = 0.02
SWEPT_EXT_STEP_M = 0.1
GAP_DECREASE_EPS_M = 0.005

# --- deploy_guard.sh（rpi_start_guard.sh new）實際傳給護欄的參數（測試會解析腳本比對）-------------
DEPLOYED_FRONT_M = 0.09
DEPLOYED_REAR_M = 0.275
DEPLOYED_HALF_WIDTH_M = 0.16
DEPLOYED_LIDAR_X_M = -0.025
DEPLOYED_LIDAR_Y_M = 0.0
DEPLOYED_LIDAR_YAW_DEG = 0.0
DEPLOYED_SWEPT_MARGIN_M = 0.15
DEPLOYED_SIDE_MARGIN_M = 0.15
DEPLOYED_SIDE_STOP_M = 0.05
DEPLOYED_STOP_BELOW_MPS = 0.01

# --- 車身附屬物遮罩：唯一的數字在 tools/robot/self_mask.conf，deploy_guard.sh 也從那裡讀 ------
SELF_MASK_CONF = Path(__file__).resolve().parents[1] / "tools" / "robot" / "self_mask.conf"


def parse_scan_mask(spec):
    """同 cmd_vel_guard.parse_scan_mask：'a:b[@r],...' → [(a, b) 或 (a, b, r)]（度正規化到 [0, 360)、m）。"""
    out = []
    if spec is None or not str(spec).strip():
        return out
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        ang, at, rng = part.partition("@")
        try:
            a, b = (float(x) for x in ang.split(":"))
            r = float(rng) if at else None
        except ValueError:
            raise ValueError(f"--scan-mask 格式是 起:迄[@距離上限][,起:迄...]（度、m），看不懂 {part!r}") from None
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError(f"--scan-mask 角度必須是有限值：{part!r}")
        if r is None:
            out.append((a % 360.0, b % 360.0))
        else:
            if not (math.isfinite(r) and r > 0.0):
                raise ValueError(f"--scan-mask 距離上限必須是正的有限值：{part!r}")
            out.append((a % 360.0, b % 360.0, r))
    return out


def read_self_mask_spec(path=SELF_MASK_CONF) -> str:
    """self_mask.conf 的 SELF_MASK='...' 字串（bash 可 source 的格式）。檔案不存在或沒有這一行 → ''。"""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
    m = None
    for line in text.splitlines():
        hit = re.match(r"""^\s*SELF_MASK=(?:'([^']*)'|"([^"]*)"|(\S*))\s*(?:#.*)?$""", line)
        if hit:
            m = next(g for g in hit.groups() if g is not None)
    return m or ""


def load_self_mask(path=SELF_MASK_CONF) -> tuple:
    return tuple(parse_scan_mask(read_self_mask_spec(path)))


DEPLOYED_SCAN_MASK = load_self_mask()


@dataclass(frozen=True)
class Footprint:
    """車體矩形（base_footprint：x 前、y 左）與光達安裝位置，同護欄的 ObstacleGeometry。"""

    front: float = DEPLOYED_FRONT_M
    rear: float = DEPLOYED_REAR_M
    half_width: float = DEPLOYED_HALF_WIDTH_M
    lidar_x: float = DEPLOYED_LIDAR_X_M
    lidar_y: float = DEPLOYED_LIDAR_Y_M
    lidar_yaw_deg: float = DEPLOYED_LIDAR_YAW_DEG
    margin: float = OBSTACLE_MARGIN_M
    scan_mask: tuple = DEPLOYED_SCAN_MASK   # 同護欄 --scan-mask（rpi_start_guard.sh 由 self_mask.conf 產生）


@dataclass(frozen=True)
class GuardParams:
    """護欄 --swept-path 這條路上會用到的參數（預設＝deploy_guard.sh new）。"""

    stop_m: float = OBSTACLE_STOP_M
    slow_m: float = OBSTACLE_SLOW_M
    swept_horizon_s: float = SWEPT_HORIZON_S
    swept_margin_m: Optional[float] = DEPLOYED_SWEPT_MARGIN_M
    side_margin_m: float = DEPLOYED_SIDE_MARGIN_M
    side_stop_m: float = DEPLOYED_SIDE_STOP_M
    stop_below_mps: float = DEPLOYED_STOP_BELOW_MPS


def _mask_keep(a_rad, r, mask) -> np.ndarray:
    """True＝保留。規則同護欄 point_masked：整個角度忽略的區間，或帶距離上限且 r ≤ 上限的區間 → 丟掉。"""
    keep = np.ones(r.shape, dtype=bool)
    if not mask:
        return keep
    d = np.degrees(a_rad) % 360.0
    for m in mask:
        a, b = m[0], m[1]
        hit = ((d >= a) & (d <= b)) if a <= b else ((d >= a) | (d <= b))
        if len(m) > 2:
            hit &= r <= m[2]
        keep &= ~hit
    return keep


def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max, geom: Footprint,
                   mask=None) -> np.ndarray:
    """LaserScan → 車體座標的點 (N, 2)。丟點規則同護欄 scan_to_points，含 --scan-mask。

    mask=None 用 geom.scan_mask（預設＝self_mask.conf，也就是護欄部署的遮罩）；傳 () 表示不套遮罩。"""
    r = np.asarray(ranges, dtype=float)
    if r.size == 0:
        return np.zeros((0, 2))
    mask = geom.scan_mask if mask is None else mask
    rmin = range_min if (range_min is not None and math.isfinite(range_min)) else 0.0
    rmax = range_max if (range_max is not None and math.isfinite(range_max) and range_max > 0) else math.inf
    a = angle_min + np.arange(r.size) * angle_increment
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(r) & (r > 0.0) & (r >= rmin) & (r <= rmax)
    r, a = r[ok], a[ok]
    if mask:
        keep = _mask_keep(a, r, mask)
        r, a = r[keep], a[keep]
    yaw = math.radians(geom.lidar_yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = r * np.cos(a), r * np.sin(a)
    x = geom.lidar_x + c * lx - s * ly
    y = geom.lidar_y + s * lx + c * ly
    inside = (x >= -geom.rear) & (x <= geom.front) & (np.abs(y) <= geom.half_width)
    return np.column_stack([x[~inside], y[~inside]])


def as_points(points) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    return p.reshape(-1, 2) if p.size else np.zeros((0, 2))


def rect_gap(x, y, front, rear, half):
    """點到車體矩形的距離（向量版，同護欄 rect_gap）。"""
    dx = np.maximum(np.maximum(-rear - x, 0.0), x - front)
    dy = np.maximum(np.abs(y) - half, 0.0)
    return np.where((dx > 0.0) & (dy > 0.0), np.hypot(dx, dy), dx + dy)


def arc_pose(v, w, t):
    """以固定 v、ω 走 t 秒後的 (x, y, θ)，同護欄。"""
    th = w * t
    if abs(w) < 1e-6:
        return v * t, 0.0, 0.0
    r = v / w
    return r * math.sin(th), r * (1.0 - math.cos(th)), th


def _hit(pts, gaps0, pose, geom: Footprint, margin: float) -> bool:
    px, py, th = pose
    c, sn = math.cos(th), math.sin(th)
    dx, dy = pts[:, 0] - px, pts[:, 1] - py
    g = rect_gap(c * dx + sn * dy, -sn * dx + c * dy, geom.front, geom.rear, geom.half_width)
    return bool(np.any((g <= margin) & ((gaps0 > margin) | (g < gaps0 - GAP_DECREASE_EPS_M))))


def _candidates(points: np.ndarray, geom: Footprint, reach: float):
    limit = reach + math.hypot(max(geom.front, geom.rear), geom.half_width)
    pts = points[(points[:, 0] ** 2 + points[:, 1] ** 2) <= limit * limit]
    return pts, rect_gap(pts[:, 0], pts[:, 1], geom.front, geom.rear, geom.half_width)


def swept_distance(points, geom: Footprint, v, w, margin, horizon_s=SWEPT_HORIZON_S, dt=SWEPT_DT_S,
                   reach_m=OBSTACLE_SLOW_M) -> Optional[float]:
    """沿路徑到碰撞的距離（m）；reach_m 內碰不到回傳 None。規則同護欄 swept_distance：
    horizon_s 內沿圓弧每 dt 一站，之後沿當時朝向直線延伸（每 0.1 m 一站）到 reach_m，碰到後二分 4 次。"""
    v = abs(float(v))
    if v <= 0.0:
        return None
    pts = as_points(points)
    arc_len = v * horizon_s
    pts, gaps0 = _candidates(pts, geom, max(reach_m, arc_len) + margin)
    if pts.shape[0] == 0:
        return None
    end = arc_pose(v, w, horizon_s)

    def pose_at(path_s):
        if path_s <= arc_len:
            return arc_pose(v, w, path_s / v)
        x, y, th = end
        rest = path_s - arc_len
        return x + rest * math.cos(th), y + rest * math.sin(th), th

    stations = [0.0]
    n_arc = max(1, int(round(horizon_s / dt)))
    stations += [arc_len * (i + 1) / n_arc for i in range(n_arc)]
    st = arc_len + SWEPT_EXT_STEP_M
    while st < reach_m:
        stations.append(st)
        st += SWEPT_EXT_STEP_M
    if stations[-1] < reach_m:
        stations.append(reach_m)
    # 一次算所有站點（S×N），找第一個碰到的站
    poses = np.array([pose_at(s) for s in stations])
    c, sn = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
    dx = pts[None, :, 0] - poses[:, 0][:, None]
    dy = pts[None, :, 1] - poses[:, 1][:, None]
    g = rect_gap(c * dx + sn * dy, -sn * dx + c * dy, geom.front, geom.rear, geom.half_width)
    hit = np.any((g <= margin) & ((gaps0[None, :] > margin) | (g < gaps0[None, :] - GAP_DECREASE_EPS_M)), axis=1)
    idx = np.flatnonzero(hit)
    if idx.size == 0:
        return None
    k = int(idx[0])
    lo, hi = (stations[k - 1] if k > 0 else 0.0), stations[k]
    for _ in range(4):
        mid = 0.5 * (lo + hi)
        if _hit(pts, gaps0, pose_at(mid), geom, margin):
            hi = mid
        else:
            lo = mid
    return hi


def side_nearest(points, geom: Footprint, side_margin):
    """(左側最近側向距離, 右側)；x 在車身範圍內、|y| 在半寬～半寬＋side_margin。沒有點是 None。同護欄。"""
    pts = as_points(points)
    x, y = pts[:, 0], pts[:, 1]
    g = np.abs(y) - geom.half_width
    sel = (x >= -geom.rear) & (x <= geom.front) & (g >= 0.0) & (g <= side_margin)
    gl, gr = g[sel & (y > 0.0)], g[sel & (y <= 0.0)]
    return (float(gl.min()) if gl.size else None), (float(gr.min()) if gr.size else None)


def obstacle_scale(nearest_m, stop_m=OBSTACLE_STOP_M, slow_m=OBSTACLE_SLOW_M):
    """(線速度倍率, action)，同護欄。"""
    if nearest_m is None or nearest_m >= slow_m:
        return 1.0, "none"
    if nearest_m <= stop_m:
        return 0.0, "stop"
    return (nearest_m - stop_m) / (slow_m - stop_m), "slow"


def guard_motion(points, geom: Footprint, gp: GuardParams, v, w):
    """護欄（--swept-path、--swept-margin-m、--side-margin-m、--stop-below-mps，不含記憶）對前進指令
    (v ≥ SWEPT_MIN_LINEAR) 會轉發的 (linear, angular, reason)。規則同 ObstacleGuard._evaluate_motion 與
    apply() 的線速度部分；reason 是 None 代表護欄完全不改這道指令。

    v < SWEPT_MIN_LINEAR（原地轉）不在這裡處理：規劃器不介入原地轉。
    """
    lin, ang = float(v), float(w)
    pts = as_points(points)
    scale, reason = 1.0, None
    dist = swept_distance(pts, geom, lin, ang, geom.margin, gp.swept_horizon_s, reach_m=gp.slow_m)
    scale, action = obstacle_scale(dist, gp.stop_m, gp.slow_m)
    reason = "swept" if action != "none" else None
    if gp.swept_margin_m is not None and gp.swept_margin_m > geom.margin:
        keep = swept_distance(pts, geom, lin, ang, gp.swept_margin_m, gp.swept_horizon_s, reach_m=SWEPT_KEEP_SLOW_M)
        if keep is not None:
            k_scale = max(0.0, (keep - SWEPT_KEEP_STOP_M) / (SWEPT_KEEP_SLOW_M - SWEPT_KEEP_STOP_M))
            if k_scale < scale:
                scale, reason = k_scale, "keep"
    if gp.side_margin_m > 0.0:
        left, right = side_nearest(pts, geom, gp.side_margin_m)
        gaps = [g for g in (left, right) if g is not None]
        if gaps:
            side_scale = max(0.0, (min(gaps) - gp.side_stop_m) / (gp.side_margin_m - gp.side_stop_m))
            if side_scale < scale:
                scale, reason = side_scale, "side"
        if left is not None and left <= gp.side_stop_m and ang > 0.0:
            ang, reason = 0.0, "side"
        if right is not None and right <= gp.side_stop_m and ang < 0.0:
            ang, reason = 0.0, "side"
    out = lin * scale if lin > 0.0 else lin
    if 0.0 < out < gp.stop_below_mps:
        out, reason = 0.0, reason or "stop_below"
    return out, ang, reason


__all__ = [
    "Footprint", "GuardParams", "scan_to_points", "parse_scan_mask", "load_self_mask", "read_self_mask_spec",
    "SELF_MASK_CONF", "DEPLOYED_SCAN_MASK", "swept_distance", "side_nearest", "obstacle_scale",
    "guard_motion", "arc_pose", "rect_gap",
]
