"""沿路徑跟的「直線可通行就直接追人」混合模式（BREADCRUMB_LOS，預設關閉）。

純邏輯，不 import rclpy。每拍由 FollowPipeline 呼叫 LosSelector.select()，結果決定這一拍的方向
朝人（direct 的控制）還是朝路徑點（原本的 breadcrumb）：

- 擋線判斷：車與人之間、寬度等於車寬的走廊內（光達座標，已扣掉光達相對 base_footprint 的位置），
  比人近 block_margin_m 以上的地方有至少 min_points 個點，才算被擋。比只看人的那一條射線嚴格：
  光達解析度 1.5°、約一半的射線無效，單一射線會漏掉偏一邊的箱子。無效讀值不算擋。
- 遲滯：被擋連續 block_hold_s 才改追路徑點；暢通連續 clear_hold_s 才改回追人。
- 視野保護：人的方位超過門檻（左右不同，相機在右側 11 cm）就朝人，回到門檻內 5° 才解除；
  這條優先於擋線判斷，因為目標出畫面後就跟丟了。
  被擋時門檻放寬 los_fov_blocked_extra_deg，而且視野保護期間只轉向不前進（繞障時車不該朝箱角開）。
- 第二版（BREADCRUMB_LOS_V2，預設關閉；關閉時上面的行為完全不變）：走廊半寬＝車體半寬＋安全距離；被擋改追路徑點後
  會鎖住，直到造成阻擋的點都在後輪軸線之後，或沿路徑走了 los_v2_min_travel_m 且連續 los_v2_clear_s 暢通，才切回追人；
  視野保護保留，但被擋時不朝障礙物那一側轉（這時繼續追路徑點，人就算出畫面也是走既有的跟丟流程）。
- /scan 過期或沒有：退回原本的 breadcrumb（不套視野保護），並記錄原因。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

MODE_DIRECT = "direct"
MODE_CRUMB = "crumb"
REASON_CLEAR = "clear"
REASON_BLOCKED = "blocked"
REASON_FOV = "fov_guard"
REASON_NO_SCAN = "scan_missing"
REASON_STALE = "scan_stale"
REASON_HOLD_BLOCK = "hold_blocked"
REASON_HOLD_CLEAR = "hold_clear"
REASON_LATCHED = "v2_latched"
REASON_FOV_HELD = "v2_fov_held_obstacle_side"


@dataclass(frozen=True)
class ScanSnapshot:
    """收到 /scan 當下的內容。age_s 由提供者算（呼叫當下到收到訊息的秒數）。"""

    angle_min: float
    angle_increment: float
    ranges: Sequence[float]
    age_s: float


@dataclass(frozen=True)
class LosDecision:
    mode: str
    reason: str
    blocked: Optional[bool] = None     # None：這一拍沒有做擋線判斷（沒有 scan）
    block_range_m: Optional[float] = None
    scan_age_s: Optional[float] = None


def person_in_lidar(distance_m: float, bearing_rad: float, lidar_x: float, lidar_y: float = 0.0) -> tuple[float, float]:
    """人從車體座標（距離、方位）換到光達座標（距離、方位）。lidar_x 是光達在 base_footprint 前方的距離。"""
    x = distance_m * math.cos(bearing_rad) - lidar_x
    y = distance_m * math.sin(bearing_rad) - lidar_y
    return math.hypot(x, y), math.atan2(y, x)


def line_blocked(scan: ScanSnapshot, range_l: float, bearing_l: float, *, margin_m: float, half_width_m: float,
                 min_points: int, skip_near_m: float) -> tuple[bool, Optional[float]]:
    """光達座標：沿人的方向、半寬 half_width_m 的走廊內，距離 < range_l − margin_m 的點數是否 ≥ min_points。

    skip_near_m 以內不算（打到車體自己）。回傳 (是否被擋, 第 min_points 近的距離)。
    """
    limit = range_l - margin_m
    if limit <= skip_near_m:
        return False, None
    c, s = math.cos(bearing_l), math.sin(bearing_l)
    along = []
    for i, r in enumerate(scan.ranges):
        r = float(r)
        if not math.isfinite(r) or r <= 0.0 or r < skip_near_m:
            continue
        a = scan.angle_min + i * scan.angle_increment
        lx, ly = r * math.cos(a), r * math.sin(a)
        t = lx * c + ly * s
        if t <= skip_near_m or t >= limit:
            continue
        if abs(-lx * s + ly * c) <= half_width_m:
            along.append(t)
    along.sort()
    n = max(1, int(min_points))
    if len(along) >= n:
        return True, along[n - 1]
    return False, None


def line_blockers(scan: ScanSnapshot, range_l: float, bearing_l: float, *, margin_m: float, half_width_m: float,
                  skip_near_m: float) -> list[tuple[float, float, float]]:
    """走廊內比人近 margin_m 以上的所有點：[(沿線距離, 光達 x, 光達 y)]，由近到遠。第二版用。"""
    limit = range_l - margin_m
    if limit <= skip_near_m:
        return []
    c, s = math.cos(bearing_l), math.sin(bearing_l)
    out = []
    for i, r in enumerate(scan.ranges):
        r = float(r)
        if not math.isfinite(r) or r <= 0.0 or r < skip_near_m:
            continue
        a = scan.angle_min + i * scan.angle_increment
        lx, ly = r * math.cos(a), r * math.sin(a)
        t = lx * c + ly * s
        if skip_near_m < t < limit and abs(-lx * s + ly * c) <= half_width_m:
            out.append((t, lx, ly))
    out.sort()
    return out


def clear_crumb_heading(scan: ScanSnapshot, crumbs_body, *, half_width_m: float, lidar_x: float, skip_near_m: float,
                        min_points: int, min_dist_m: float) -> Optional[float]:
    """第二版追路徑點時：由舊到新找第一個「車到它的走廊內沒有點」的路徑點，回傳它的方位；都不行回傳 None（走原本的選點）。

    原本的選點跳過 lookahead 內的點，可能直接瞄準繞過障礙物之後的點，直線切過箱角，守門程式只能停車。"""
    for gx, gy in crumbs_body:
        dist = math.hypot(gx, gy)
        if gx <= 0.0 or dist < min_dist_m:
            continue
        rng, brg = person_in_lidar(dist, math.atan2(gy, gx), lidar_x)
        if len(line_blockers(scan, rng, brg, margin_m=0.0, half_width_m=half_width_m, skip_near_m=skip_near_m)) < min_points:
            return math.atan2(gy, gx)
    return None


def clear_heading_near(scan: ScanSnapshot, base_rad: float, *, half_width_m: float, lidar_x: float, skip_near_m: float,
                       min_points: int, reach_m: float = 0.8, step_deg: float = 5.0, max_deg: float = 60.0) -> Optional[float]:
    """由 base_rad 往兩側找最近的方向，車沿它走 reach_m 不會碰到走廊內的點。找不到回傳 None。"""
    k = 0
    while k * step_deg <= max_deg:
        for sign in ((1.0, -1.0) if k else (1.0,)):
            h = base_rad + sign * math.radians(k * step_deg)
            rng, brg = person_in_lidar(reach_m, h, lidar_x)
            if len(line_blockers(scan, rng, brg, margin_m=0.0, half_width_m=half_width_m, skip_near_m=skip_near_m)) < min_points:
                return h
        k += 1
    return None


class LosSelector:
    """每個 FollowPipeline 一個。不碰控制器，只回傳決定。"""

    def __init__(self, config, scan_provider: Optional[Callable[[], Optional[ScanSnapshot]]] = None):
        self.cfg = config
        self.scan_provider = scan_provider
        self.mode = MODE_DIRECT
        self._blocked_since: Optional[float] = None
        self._clear_since: Optional[float] = None
        self._fov_active = False
        self.last: Optional[LosDecision] = None
        self.counts: dict = {}
        self._latch: list = []           # 第二版：造成阻擋的點（世界座標）
        self._latch_cells: set = set()
        self._travel = 0.0
        self._prev_xy = None

    def reset(self) -> None:
        self.mode = MODE_DIRECT
        self._blocked_since = self._clear_since = None
        self._fov_active = False
        self._latch, self._latch_cells, self._travel, self._prev_xy = [], set(), 0.0, None

    def _fov_guard(self, bearing_rad: float, blocked: bool = False) -> bool:
        cfg = self.cfg
        deg = math.degrees(bearing_rad)
        limit = cfg.los_fov_left_deg if deg >= 0 else cfg.los_fov_right_deg
        if blocked:
            limit += cfg.los_fov_blocked_extra_deg
        if self._fov_active:
            self._fov_active = abs(deg) > limit - cfg.los_fov_release_deg
        else:
            self._fov_active = abs(deg) > limit
        return self._fov_active

    def select(self, now: float, distance_m: float, bearing_rad: float, pose=None) -> LosDecision:
        cfg = self.cfg
        scan = self.scan_provider() if self.scan_provider is not None else None
        if scan is None:
            d = LosDecision(MODE_CRUMB, REASON_NO_SCAN)
            self.reset()
        elif scan.age_s > cfg.los_scan_max_age_s:
            d = LosDecision(MODE_CRUMB, REASON_STALE, scan_age_s=scan.age_s)
            self.reset()
        else:
            d = (self._decide_v2(now, distance_m, bearing_rad, scan, pose) if cfg.breadcrumb_los_v2
                 else self._decide(now, distance_m, bearing_rad, scan))
        self.last = d
        self.counts[d.reason] = self.counts.get(d.reason, 0) + 1
        return d

    def _decide(self, now: float, distance_m: float, bearing_rad: float, scan: ScanSnapshot) -> LosDecision:
        cfg = self.cfg
        rng, brg = person_in_lidar(distance_m, bearing_rad, cfg.los_lidar_x_m)
        blocked, at = line_blocked(scan, rng, brg, margin_m=cfg.los_block_margin_m, half_width_m=cfg.los_half_width_m,
                                   min_points=cfg.los_min_points, skip_near_m=cfg.los_skip_near_m)
        if blocked:
            self._clear_since = None
            if self._blocked_since is None:
                self._blocked_since = now
        else:
            self._blocked_since = None
            if self._clear_since is None:
                self._clear_since = now
        if blocked and self.mode == MODE_DIRECT and now - self._blocked_since >= cfg.los_block_hold_s:
            self.mode = MODE_CRUMB
        elif not blocked and self.mode == MODE_CRUMB and now - self._clear_since >= cfg.los_clear_hold_s:
            self.mode = MODE_DIRECT
        fov = self._fov_guard(bearing_rad, blocked)
        if fov:
            return LosDecision(MODE_DIRECT, REASON_FOV, blocked, at, scan.age_s)
        if self.mode == MODE_DIRECT:
            reason = REASON_HOLD_BLOCK if blocked else REASON_CLEAR
        else:
            reason = REASON_BLOCKED if blocked else REASON_HOLD_CLEAR
        return LosDecision(self.mode, reason, blocked, at, scan.age_s)


    def _latch_add(self, blockers, pose, min_points) -> None:
        if pose is None or len(blockers) < min_points:
            return
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        lx0 = self.cfg.los_lidar_x_m
        for _t, lx, ly in blockers:
            bx = lx + lx0
            wx, wy = pose.x + c * bx - s * ly, pose.y + s * bx + c * ly
            cell = (round(wx / 0.1), round(wy / 0.1))
            if cell not in self._latch_cells and len(self._latch) < 60:
                self._latch_cells.add(cell)
                self._latch.append((wx, wy))

    def _latch_body(self, pose) -> list:
        if pose is None:
            return []
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        out = []
        for wx, wy in self._latch:
            dx, dy = wx - pose.x, wy - pose.y
            out.append((c * dx + s * dy, -s * dx + c * dy))
        return out

    def _decide_v2(self, now: float, distance_m: float, bearing_rad: float, scan: ScanSnapshot, pose) -> LosDecision:
        cfg = self.cfg
        rng, brg = person_in_lidar(distance_m, bearing_rad, cfg.los_lidar_x_m)
        blockers = line_blockers(scan, rng, brg, margin_m=cfg.los_block_margin_m,
                                 half_width_m=cfg.los_v2_body_half_m + cfg.los_v2_safety_m, skip_near_m=cfg.los_skip_near_m)
        blocked = len(blockers) >= cfg.los_min_points
        at = blockers[cfg.los_min_points - 1][0] if blocked else None
        if pose is not None:
            if self._prev_xy is not None:
                self._travel += math.hypot(pose.x - self._prev_xy[0], pose.y - self._prev_xy[1])
            self._prev_xy = (pose.x, pose.y)
        if blocked:
            self._clear_since = None
            if self._blocked_since is None:
                self._blocked_since = now
        else:
            self._blocked_since = None
            if self._clear_since is None:
                self._clear_since = now
        if self.mode == MODE_DIRECT and blocked and now - self._blocked_since >= cfg.los_block_hold_s:
            self.mode = MODE_CRUMB
            self._latch, self._latch_cells, self._travel = [], set(), 0.0
        reason = None
        if self.mode == MODE_CRUMB:
            self._latch_add(blockers, pose, cfg.los_min_points)
            body = self._latch_body(pose)
            passed = bool(body) and all(x < 0.0 for x, _y in body)
            travelled = (not blocked and self._travel >= cfg.los_v2_min_travel_m
                         and now - self._clear_since >= cfg.los_v2_clear_s)
            if (passed or travelled) and not blocked:
                self.mode = MODE_DIRECT
                self._latch, self._latch_cells = [], set()
            else:
                reason = REASON_BLOCKED if blocked else REASON_LATCHED
        latched = self.mode == MODE_CRUMB
        fov = self._fov_guard(bearing_rad, blocked or latched)
        if fov:
            ahead = [(x, y) for x, y in self._latch_body(pose) if x > 0.0]
            if latched and ahead:
                near = min(ahead, key=lambda p: p[0])
                if abs(near[1]) < 0.05 or near[1] * bearing_rad > 0.0:
                    return LosDecision(MODE_CRUMB, REASON_FOV_HELD, blocked, at, scan.age_s)
            return LosDecision(MODE_DIRECT, REASON_FOV, blocked or latched, at, scan.age_s)
        if latched:
            return LosDecision(MODE_CRUMB, reason, blocked, at, scan.age_s)
        return LosDecision(MODE_DIRECT, REASON_HOLD_BLOCK if blocked else REASON_CLEAR, blocked, at, scan.age_s)


LOS_FIELDS = ["los_mode", "los_reason", "los_blocked", "los_block_range_m", "los_scan_age_s"]


def los_row(decision: Optional[LosDecision]) -> dict:
    """per_frame.csv 多出來的欄位（只在開關打開時寫）。這一拍沒有決定（非跟隨）時留空。"""
    if decision is None:
        return {k: "" for k in LOS_FIELDS}
    return {"los_mode": decision.mode, "los_reason": decision.reason,
            "los_blocked": "" if decision.blocked is None else int(decision.blocked),
            "los_block_range_m": "" if decision.block_range_m is None else f"{decision.block_range_m:.3f}",
            "los_scan_age_s": "" if decision.scan_age_s is None else f"{decision.scan_age_s:.3f}"}


__all__ = ["LOS_FIELDS", "LosDecision", "clear_crumb_heading", "clear_heading_near", "line_blockers", "LosSelector", "MODE_CRUMB", "MODE_DIRECT", "ScanSnapshot", "line_blocked",
           "los_row", "person_in_lidar"]
