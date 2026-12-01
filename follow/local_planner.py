"""考慮相機視野的局部規劃（第一層，DWA 式；FOLLOW_AVOID，預設關閉）。

純函式、不依賴 ROS。輸入光達點（車體座標：x 前、y 左）、目標（距離、方位，可為 None）、原控制器要求的
(v, ω)；輸出要送出的 (v, ω) 與診斷。

做法：
  1. 只在「要求的弧線」沿路徑淨空 < engage_clear_m、或護欄會改這道指令時介入，否則原樣輸出。
  2. 目標附近 target_mask_m 內的光達點先移除（不把要跟的人當障礙物）。
  3. 候選 v ∈ {v_req, 0.6 v_req, 0.3 v_req} × ω ∈ {−1..+1 共 21 個, ω_req}。
  4. 每條弧線用護欄同一套 swept 判斷（follow/swept_geom.py）：
     - 規劃器自己的淨空：horizon_s（1.5 s）弧線＋直線延伸到 clear_cap_m，車體外圈 path_margin_m（0.15，同護欄 keep／側邊）下
       第一個碰撞點的路徑距離；
     - 可行：淨空 > 護欄開始減速的距離（OBSTACLE_SLOW_M，0.80 m），而且護欄同參數判斷這道指令不會被改；
     - 視野：假設目標不動，期末目標相對相機的方位在 ±(HFOV/2 − fov_margin_deg) 內（目標 None 不套用）。
  5. 評分 = w_heading·cos(期末目標方位) + w_clear·min(淨空, cap)/cap + w_speed·v/v_req
           − w_dev·|ω − ω_req| − w_switch·(和上一拍轉向側相反)。
  6. 沒有可行弧線：v=0、ω=ω_req、reason=no_admissible（第二層再處理）。

補充（兩個開關，預設關閉；關閉時行為與沒有這兩個開關時逐位元相同）：
  - 避障承諾 AVOID_COMMIT（commit_frames）：一旦因障礙物介入並選了一側，就維持那一側直到「要求弧線連續 N 拍淨空」
    或超過 AVOID_COMMIT_MAX_S。期間單拍 clear 不退出（照評分選弧線，但不選另一側）；沒有可行弧線時不轉回人那邊
    （v=0，ω 若和承諾側相反就給 0）。避免兩種來回擺盪：介入→下一拍淨空→控制器轉回人→又介入，以及
    avoid（往右）↔ no_admissible（原地往左轉回人）交替。
  - 遮擋扇區單點過濾 AVOID_SPECKLE_SECTOR（例如 "9:52"，光達座標度數）：這個扇區被配件擋住，
    偶爾回一束約 1 m 的假讀值（跟著車走）；扇區內「同一筆掃描 speckle_radius_m 內沒有其他點」的單點不給規劃器用。
    護欄照常看到所有點（安全不變）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Tuple

import numpy as np

from .swept_geom import (
    DEPLOYED_SWEPT_MARGIN_M,
    OBSTACLE_SLOW_M,
    SWEPT_MIN_LINEAR,
    Footprint,
    GuardParams,
    arc_pose,
    as_points,
    guard_motion,
    side_nearest,
    swept_distance,
)

AVOID_FIELDS = ("avoid_active", "avoid_v", "avoid_w", "avoid_req_clear_m", "avoid_choice_clear_m",
                "avoid_pred_bearing_deg", "avoid_n_admissible", "avoid_reason", "scan_age_s")


@dataclass(frozen=True)
class PlannerParams:
    horizon_s: float = 1.5
    dt: float = 0.1
    engage_clear_m: float = 1.5
    admissible_clear_m: float = OBSTACLE_SLOW_M      # 護欄開始減速的距離，不另訂
    clear_cap_m: float = 2.0
    v_fracs: Tuple[float, ...] = (1.0, 0.6, 0.3)
    omega_min: float = -1.0
    omega_max: float = 1.0
    n_omega: int = 21
    target_mask_m: float = 0.35
    hfov_deg: float = 69.4
    fov_margin_deg: float = 5.0
    camera_yaw_deg: float = 0.0
    camera_forward_m: float = 0.0
    camera_lateral_m: float = 0.0
    w_heading: float = 1.0
    w_clear: float = 1.5
    w_speed: float = 0.3
    w_dev: float = 0.3
    w_switch: float = 0.3
    side_deadband: float = 0.05       # |ω| 小於這個值不算有轉向側
    side_hold_s: float = 1.0          # 不介入超過這麼久就忘掉上一拍的轉向側
    v_cap_ratio: float = 1.0          # 介入時線速度上限 = 這個值 × v_req（1.0 = 不另外限制）
    clear_margin_m: float = 0.0       # 可行條件的餘裕：淨空 > admissible + 餘裕，且護欄 swept 在 slow + 餘裕內碰不到
    # 規劃器算路徑淨空（介入判斷與可行條件）用的車體外圈。對應 deploy_guard.sh 的 --swept-margin-m（keep）與
    # --side-margin-m（側邊），兩者部署值都是 0.15。用護欄 swept 內圈 0.05 會選出護欄 keep／側邊最後不放行的貼邊路線（補記）。
    path_margin_m: float = DEPLOYED_SWEPT_MARGIN_M
    # 第二層（FOLLOW_AVOID_BLIND 開啟時才 True）：車身已經在護欄側邊外圈內時，護欄對每條弧線都一樣只減速（側邊判斷只看
    # 目前位姿），「護欄不會改」就沒有任何弧線成立而永遠停住。這時接受「只被側邊減速、沒停、ω 沒被禁止」的弧線。
    side_inside_ok: bool = False
    # 避障承諾（0 = 關閉）與遮擋扇區單點過濾（() = 關閉）。見檔頭說明。
    commit_frames: int = 0
    commit_max_s: float = 6.0
    speckle_sector_deg: Tuple[float, ...] = ()
    speckle_radius_m: float = 0.10
    geom: Footprint = field(default_factory=Footprint)
    guard: GuardParams = field(default_factory=GuardParams)

    @classmethod
    def from_config(cls, config) -> "PlannerParams":
        g = lambda name, default: getattr(config, name, default)  # noqa: E731
        return cls(
            horizon_s=g("avoid_horizon_s", 1.5), engage_clear_m=g("avoid_engage_clear_m", 1.5),
            target_mask_m=g("avoid_target_mask_m", 0.35), fov_margin_deg=g("avoid_fov_margin_deg", 5.0),
            w_heading=g("avoid_w_heading", 1.0), w_clear=g("avoid_w_clear", 1.5), w_speed=g("avoid_w_speed", 0.3),
            w_dev=g("avoid_w_dev", 0.3), w_switch=g("avoid_w_switch", 0.3),
            v_cap_ratio=g("avoid_v_cap_ratio", 1.0), clear_margin_m=g("avoid_clear_margin_m", 0.0),
            path_margin_m=g("avoid_path_margin_m", DEPLOYED_SWEPT_MARGIN_M),
            side_inside_ok=bool(g("follow_avoid_blind", False)),
            commit_frames=int(g("avoid_commit", 0)), commit_max_s=float(g("avoid_commit_max_s", 6.0)),
            speckle_sector_deg=parse_sector(g("avoid_speckle_sector", "")),
            hfov_deg=g("horizontal_fov_deg", 69.4), camera_yaw_deg=g("camera_yaw_deg", 0.0),
            camera_forward_m=g("camera_forward_m", 0.0), camera_lateral_m=g("camera_lateral_m", 0.0))


@dataclass(frozen=True)
class AvoidDecision:
    active: bool                      # True：輸出和要求的不同（介入）
    v: float
    w: float
    req_clear_m: Optional[float]      # 要求弧線的淨空（clear_cap_m 內沒碰到 = cap）
    choice_clear_m: Optional[float]
    pred_bearing_deg: Optional[float]  # 期末目標相對相機的方位
    n_admissible: Optional[int]
    reason: str                       # clear／low_speed／avoid／no_admissible／scan_stale／no_scan
    side: int = 0


def parse_sector(spec) -> Tuple[float, ...]:
    """'起:迄'（光達座標度數，例如 '9:52'）→ (起, 迄)；空字串／None → ()（關閉）。"""
    if spec is None or isinstance(spec, tuple):
        return tuple(spec or ())
    text = str(spec).strip()
    if not text:
        return ()
    try:
        a, b = (float(x) for x in text.split(":"))
    except ValueError:
        raise ValueError(f"AVOID_SPECKLE_SECTOR 格式是 起:迄（度），看不懂 {spec!r}") from None
    if not (math.isfinite(a) and math.isfinite(b)) or a >= b:
        raise ValueError(f"AVOID_SPECKLE_SECTOR 要 起 < 迄：{spec!r}")
    return (a, b)


def drop_speckle(points, p: "PlannerParams") -> np.ndarray:
    """遮擋扇區內孤立的單點（同一筆掃描 speckle_radius_m 內沒有其他點）拿掉；扇區以光達位置量角度。"""
    pts = as_points(points)
    if not p.speckle_sector_deg or pts.shape[0] == 0:
        return pts
    a0, a1 = p.speckle_sector_deg
    ang = np.degrees(np.arctan2(pts[:, 1] - p.geom.lidar_y, pts[:, 0] - p.geom.lidar_x))
    cand = np.flatnonzero((ang >= a0) & (ang <= a1))
    if cand.size == 0:
        return pts
    r2 = p.speckle_radius_m ** 2
    drop = []
    for i in cand:
        d2 = (pts[:, 0] - pts[i, 0]) ** 2 + (pts[:, 1] - pts[i, 1]) ** 2
        if int(np.count_nonzero(d2 <= r2)) <= 1:        # 只有自己
            drop.append(i)
    if not drop:
        return pts
    keep = np.ones(pts.shape[0], dtype=bool)
    keep[drop] = False
    return pts[keep]


def passthrough(v, w, reason, req_clear=None) -> AvoidDecision:
    return AvoidDecision(False, float(v), float(w), req_clear, None, None, None, reason)


def mask_target(points, target_xy, radius) -> np.ndarray:
    pts = as_points(points)
    if target_xy is None or radius <= 0.0 or pts.shape[0] == 0:
        return pts
    d2 = (pts[:, 0] - target_xy[0]) ** 2 + (pts[:, 1] - target_xy[1]) ** 2
    return pts[d2 > radius * radius]


def target_body_xy(target) -> Optional[Tuple[float, float]]:
    """target = (距離 m, 方位 rad，車體座標)。"""
    if target is None:
        return None
    d, b = target
    return d * math.cos(b), d * math.sin(b)


def camera_bearing(target_xy, pose, p: PlannerParams) -> float:
    """車子走到 pose（相對現在的車體座標）之後，不動的目標相對相機光軸的方位（rad，左正）。"""
    x, y, th = pose
    dx, dy = target_xy[0] - x, target_xy[1] - y
    c, s = math.cos(th), math.sin(th)
    bx, by = c * dx + s * dy, -s * dx + c * dy
    return math.atan2(by - p.camera_lateral_m, bx - p.camera_forward_m) - math.radians(p.camera_yaw_deg)


def _clear(points, p: PlannerParams, v, w) -> float:
    d = swept_distance(points, p.geom, v, w, p.path_margin_m, p.horizon_s, p.dt, reach_m=p.clear_cap_m)
    return p.clear_cap_m if d is None else d


def _side_inside(pts, p: PlannerParams) -> bool:
    """車身兩側已經有點在護欄側邊外圈內（但還沒到停車距離）。"""
    left, right = side_nearest(pts, p.geom, p.guard.side_margin_m)
    gaps = [g for g in (left, right) if g is not None]
    return bool(gaps) and min(gaps) > p.guard.side_stop_m


def _side(w, p: PlannerParams) -> int:
    return 0 if abs(w) < p.side_deadband else (1 if w > 0 else -1)


TRAIL_CAP_M = 1.0        # 弧線終點離人走過的路徑點這麼遠以上，路徑獎勵為 0


def plan(points, target, v_req: float, w_req: float, p: PlannerParams, prev_side: int = 0, *,
         use_fov: bool = True, trail=None, w_trail: float = 0.0, end_bonus=None,
         forbid_side: int = 0, force: bool = False) -> AvoidDecision:
    """一拍的決策。points 是車體座標光達點；target 是 (距離, 方位 rad) 或 None。

    use_fov=False（第二層盲繞用）：不套期末視野限制，其他可行條件不變。
    trail（第二層用）：人最近走過的位置（車體座標 (N,2)）；評分加 w_trail·(1 − min(終點到最近路徑點, 1 m)/1 m)。
    end_bonus（第二層用）：可呼叫，傳入弧線期末位姿 (x, y, θ)，回傳加到評分的值。
    forbid_side（避障承諾用）：不選這一側（±1）的弧線；force：要求弧線淨空也照樣評分（不直接回 clear）。
    預設值時與加入這些參數之前相同。"""
    v_req, w_req = float(v_req), float(w_req)
    if v_req < SWEPT_MIN_LINEAR:
        return passthrough(v_req, w_req, "low_speed")
    txy = target_body_xy(target)
    pts = mask_target(points, txy, p.target_mask_m)
    req_clear = _clear(pts, p, v_req, w_req)
    # 介入：要求弧線在外圈下淨空不足，或護欄會改它（後者修掉「規劃器說 clear、護欄 keep 卻停車」的死鎖）
    if (not force and req_clear >= p.engage_clear_m
            and guard_motion(pts, p.geom, p.guard, v_req, w_req)[2] is None):
        return passthrough(v_req, w_req, "clear", req_clear)
    fov_lim = math.radians(p.hfov_deg / 2.0 - p.fov_margin_deg)
    omegas = list(np.linspace(p.omega_min, p.omega_max, p.n_omega))
    if not any(abs(o - w_req) < 1e-9 for o in omegas):
        omegas.append(w_req)
    best = None
    n_ok = 0
    v_cap = v_req * p.v_cap_ratio
    vs = []
    for frac in p.v_fracs:
        v = min(v_req * frac, v_cap)
        if v >= SWEPT_MIN_LINEAR and v not in vs:
            vs.append(v)
    for v in vs:
        for w in omegas:
            w = float(w)
            if forbid_side and _side(w, p) == forbid_side:
                continue
            clear = req_clear if (v == v_req and w == w_req) else _clear(pts, p, v, w)
            if clear <= p.admissible_clear_m + p.clear_margin_m:
                continue
            end = arc_pose(v, w, p.horizon_s)
            pred = None
            if txy is not None:
                pred = camera_bearing(txy, end, p)
                if use_fov and abs(pred) > fov_lim:
                    continue
            g_lin, g_ang, g_reason = guard_motion(pts, p.geom, p.guard, v, w)
            if g_reason is not None and not (
                    p.side_inside_ok and g_reason == "side" and g_lin > 0.0 and g_ang == w
                    and _side_inside(pts, p)):
                continue
            if p.clear_margin_m > 0.0 and swept_distance(
                    pts, p.geom, v, w, p.geom.margin, p.guard.swept_horizon_s,
                    reach_m=p.guard.slow_m + p.clear_margin_m) is not None:
                continue
            n_ok += 1
            if txy is not None:
                x, y, th = end
                heading = math.cos(math.atan2(txy[1] - y, txy[0] - x) - th)
            else:
                heading = math.cos(end[2])
            side = _side(w, p)
            score = (p.w_heading * heading + p.w_clear * min(clear, p.clear_cap_m) / p.clear_cap_m
                     + p.w_speed * v / v_req - p.w_dev * abs(w - w_req)
                     - (p.w_switch if (prev_side != 0 and side == -prev_side) else 0.0))
            if trail is not None and w_trail and len(trail):
                tr = np.asarray(trail, dtype=float).reshape(-1, 2)
                dmin = float(np.min(np.hypot(tr[:, 0] - end[0], tr[:, 1] - end[1])))
                score += w_trail * max(0.0, 1.0 - min(dmin, TRAIL_CAP_M) / TRAIL_CAP_M)
            if end_bonus is not None:
                score += end_bonus(end)
            if best is None or score > best[0] + 1e-12:
                best = (score, v, w, clear, pred, side)
    if best is None:
        return AvoidDecision(True, 0.0, w_req, req_clear, None, None, 0, "no_admissible", 0)
    _, v, w, clear, pred, side = best
    active = not (v == v_req and w == w_req)
    return AvoidDecision(active, v, w, req_clear, clear, None if pred is None else math.degrees(pred),
                         n_ok, "avoid", side)


class LocalPlanner:
    """plan() 加上遲滯用的上一拍轉向側與 scan 新鮮度檢查。pipeline 每拍（FOLLOWING）呼叫 step()。"""

    def __init__(self, params: PlannerParams, scan_max_age_s: float = 0.3):
        self.p = params
        self.scan_max_age_s = scan_max_age_s
        self.prev_side = 0
        self._side_t: Optional[float] = None
        self.last: Optional[AvoidDecision] = None
        self.last_scan_age: Optional[float] = None
        self.counts = {}
        # 避障承諾（commit_frames > 0 才用）
        self.commit_side = 0
        self._commit_t0: Optional[float] = None
        self._commit_clear = 0
        self._last_step_t: Optional[float] = None
        self.commit_stats = {"engaged": 0, "released_clear": 0, "released_timeout": 0, "released_gap": 0,
                             "forced": 0, "held": 0}

    def step(self, now: float, points, scan_age_s: Optional[float], target, v_req: float,
             w_req: float) -> AvoidDecision:
        self.last_scan_age = scan_age_s
        if scan_age_s is None:
            d = passthrough(v_req, w_req, "no_scan")
        elif scan_age_s > self.scan_max_age_s or points is None:
            d = passthrough(v_req, w_req, "scan_stale")
        else:
            if self._side_t is not None and now - self._side_t > self.p.side_hold_s:
                self.prev_side, self._side_t = 0, None
            pts = drop_speckle(points, self.p) if self.p.speckle_sector_deg else points
            if self.p.commit_frames > 0:
                d = self._step_commit(now, pts, target, v_req, w_req)
            else:
                d = plan(pts, target, v_req, w_req, self.p, self.prev_side)
            if d.reason == "avoid" and d.side != 0:
                self.prev_side, self._side_t = d.side, now
            elif d.reason == "avoid":
                self._side_t = now
        self.last = d
        self.counts[d.reason] = self.counts.get(d.reason, 0) + 1
        return d

    def _release(self, why: str) -> None:
        self.commit_side, self._commit_t0, self._commit_clear = 0, None, 0
        self.commit_stats["released_" + why] += 1

    def _hold(self, d: AvoidDecision) -> AvoidDecision:
        """承諾中沒有可行弧線：停住，不朝承諾的反方向原地轉。"""
        self.commit_stats["held"] += 1
        w = d.w if _side(d.w, self.p) != -self.commit_side else 0.0
        return replace(d, v=0.0, w=float(w), active=True)

    def _step_commit(self, now, pts, target, v_req, w_req) -> AvoidDecision:
        p = self.p
        if self.commit_side:
            if self._last_step_t is not None and now - self._last_step_t > p.side_hold_s:
                self._release("gap")
            elif now - self._commit_t0 > p.commit_max_s:
                self._release("timeout")
        self._last_step_t = now
        if not self.commit_side:
            d = plan(pts, target, v_req, w_req, p, self.prev_side)
            if d.reason == "avoid" and d.active and d.side != 0:
                self.commit_side, self._commit_t0, self._commit_clear = d.side, now, 0
                self.commit_stats["engaged"] += 1
            return d
        cs = self.commit_side
        d0 = plan(pts, target, v_req, w_req, p, self.prev_side, forbid_side=-cs)
        if d0.reason == "clear":
            self._commit_clear += 1
            if self._commit_clear >= p.commit_frames:
                self._release("clear")
                return d0
            self.commit_stats["forced"] += 1
            d = plan(pts, target, v_req, w_req, p, self.prev_side, forbid_side=-cs, force=True)
            return self._hold(d) if d.reason == "no_admissible" else d
        self._commit_clear = 0
        return self._hold(d0) if d0.reason == "no_admissible" else d0

    def reset(self) -> None:
        self.last = None
        self.last_scan_age = None


def _f(x, nd=3):
    return "" if x is None else f"{x:.{nd}f}"


def avoid_row(d: Optional[AvoidDecision], scan_age_s: Optional[float]) -> dict:
    """per_frame.csv 的 avoid_* 欄位；這一拍沒評估（非 FOLLOWING）時全空。"""
    if d is None:
        return {k: "" for k in AVOID_FIELDS}
    return {"avoid_active": int(d.active), "avoid_v": _f(d.v), "avoid_w": _f(d.w),
            "avoid_req_clear_m": _f(d.req_clear_m), "avoid_choice_clear_m": _f(d.choice_clear_m),
            "avoid_pred_bearing_deg": _f(d.pred_bearing_deg, 1),
            "avoid_n_admissible": "" if d.n_admissible is None else d.n_admissible,
            "avoid_reason": d.reason, "scan_age_s": _f(scan_age_s)}


__all__ = ["AVOID_FIELDS", "PlannerParams", "AvoidDecision", "LocalPlanner", "plan", "avoid_row",
           "mask_target", "camera_bearing", "parse_sector", "drop_speckle"]
