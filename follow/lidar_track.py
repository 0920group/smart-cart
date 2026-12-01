"""光達短暫接手追蹤（LIDAR_HANDOFF，預設關閉）。純邏輯，不 import rclpy，不碰身分判斷。

目標從畫面邊緣離開時，用光達從最後的位置繼續追。靠的是連續性：
- 每拍只找上一拍位置附近的腿（gate），人不可能瞬間移動
- 目標附近另有一團可能是人（second_person_m 內）：分不清楚，立刻放棄
- 超過時間、移動太遠、連續配對不到、/scan 過期：放棄

這裡只回答「人大概在哪」，不代表身分。回到畫面一定要通過原本的找回門檻。
靜態判斷只用過去的資料。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class TrackParams:
    cluster_gap_m: float = 0.12        # 相鄰兩點距離小於這個值算同一團
    leg_max_m: float = 0.35            # 一條腿（或兩腿併在一起）的最大寬度
    person_merge_m: float = 0.55       # 兩團距離小於這個值算同一個人的兩條腿
    static_cell_m: float = 0.1
    static_window_s: float = 6.0       # 靜態判斷看過去多久
    static_frac: float = 0.35          # 比例超過就是靜態物：光達約一半射線無效，箱子實測只有 0.4–0.6
    gate_m: float = 0.3                # 這一拍追蹤位置能跑多遠（基本值）：0.5 時會跳到牆上
    gate_speed_mps: float = 1.2        # 人最快假設，乘上經過時間加到 gate
    second_person_m: float = 1.0       # 目標這個範圍內還有另一團可能是人：分不清楚，放棄
    max_lost_scans: int = 5            # 連續幾拍配對不到就放棄（0.5 s）
    max_handoff_s: float = 8.0
    max_travel_m: float = 3.0
    start_match_m: float = 0.6         # 接手開始時，光達人團離相機最後位置多遠內才算配對到


def scan_world_points(angle_min, angle_increment, ranges, x, y, yaw, lidar_x, rmax=8.0):
    """LaserScan → 世界座標的點（依角度順序）：[(wx, wy)]。"""
    pts = []
    c, s = math.cos(yaw), math.sin(yaw)
    for i, r in enumerate(ranges):
        r = float(r)
        if math.isfinite(r) and 0.05 < r < rmax:
            a = angle_min + i * angle_increment
            bx, by = r * math.cos(a) + lidar_x, r * math.sin(a)
            pts.append((x + c * bx - s * by, y + s * bx + c * by))
    return pts


def cluster_scan(pts, gap):
    """依角度順序，相鄰距離小於 gap 的分成一團。"""
    groups, cur = [], []
    for p in pts:
        if cur and math.hypot(p[0] - cur[-1][0], p[1] - cur[-1][1]) > gap:
            groups.append(cur)
            cur = []
        cur.append(p)
    if cur:
        groups.append(cur)
    return groups


class StaticMap:
    """過去 window 秒每一格被掃到的次數。只用過去的資料。

    比例的分母是「這格第一次被看到以來的 scan 數」：車子前進時新看到的貨架也要在約 1 s 內算靜態，
    分母用整個視窗的話，剛進視野的東西比例都很低，全部會被當成可能是人。"""

    def __init__(self, cell, window_s, min_span=8):
        self.cell, self.window_s = cell, window_s
        self.frames: list = []
        self.count: dict = {}
        self.first: dict = {}
        self.n = 0
        self.min_span = min_span

    def add(self, t, pts):
        cells = {(math.floor(p[0] / self.cell), math.floor(p[1] / self.cell)) for p in pts}
        self.frames.append((t, cells))
        self.n += 1
        for k in cells:
            self.count[k] = self.count.get(k, 0) + 1
            self.first.setdefault(k, self.n)
        while self.frames and t - self.frames[0][0] > self.window_s:
            _, old = self.frames.pop(0)
            for k in old:
                self.count[k] -= 1
                if self.count[k] <= 0:
                    del self.count[k]
                    self.first.pop(k, None)

    def frac(self, x, y):
        k0, k1 = math.floor(x / self.cell), math.floor(y / self.cell)
        best = 0.0
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                k = (k0 + a, k1 + b)
                c = self.count.get(k, 0)
                if c:
                    span = self.n - self.first[k] + 1
                    if span >= self.min_span:
                        best = max(best, c / span)
        return best


def person_candidates(pts, static: StaticMap, prm: TrackParams, keep_near=None):
    """這筆 scan 裡可能是人的團：不靜態、寬度像腿，兩條腿合併。回傳 [(x, y, 腿數, 點數)]。

    keep_near：目前追蹤的位置；站著不動的目標也會變「靜態」，這個位置附近不套靜態過濾。"""
    legs = []
    for g in cluster_scan(pts, prm.cluster_gap_m):
        w = math.hypot(g[0][0] - g[-1][0], g[0][1] - g[-1][1])
        if w > prm.leg_max_m or len(g) < 2:
            continue
        cx, cy = sum(p[0] for p in g) / len(g), sum(p[1] for p in g) / len(g)
        if static.frac(cx, cy) >= prm.static_frac and not (
                keep_near is not None and math.hypot(cx - keep_near[0], cy - keep_near[1]) < 0.35):
            continue
        legs.append((cx, cy, len(g)))
    used = [False] * len(legs)
    out = []
    for i, a in enumerate(legs):
        if used[i]:
            continue
        used[i] = True
        best, bd = None, prm.person_merge_m
        for j, b in enumerate(legs):
            if not used[j]:
                d = math.hypot(a[0] - b[0], a[1] - b[1])
                if d < bd:
                    best, bd = j, d
        if best is not None:
            used[best] = True
            b = legs[best]
            out.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 2, a[2] + b[2]))
        else:
            out.append((a[0], a[1], 1, a[2]))
    return out


ABORT_NO_START = "起始配對不到"
ABORT_LOST = "連續配對不到"
ABORT_SECOND = "附近有第二團"
ABORT_TIME = "超過最長時間"
ABORT_TRAVEL = "超過最大移動距離"
ABORT_SCAN = "scan過期"


class LidarHandoff:
    """observe() 每筆新的 scan 呼叫一次（平常就要呼叫，靜態圖才有資料）；begin() 開始接手。"""

    def __init__(self, prm: Optional[TrackParams] = None):
        self.prm = prm or TrackParams()
        self.static = StaticMap(self.prm.static_cell_m, self.prm.static_window_s)
        self.active = False
        self.pos: Optional[tuple] = None
        self.reason = ""
        self.track: list = []
        self._t0 = self._last_t = 0.0
        self._missed = 0
        self._travel = 0.0
        self._first = False

    def begin(self, t: float, xy) -> None:
        self.active = True
        self.pos = (float(xy[0]), float(xy[1]))
        self.reason = "tracking"
        self.track = []
        self._t0 = self._last_t = t
        self._missed = 0
        self._travel = 0.0
        self._first = True

    def stop(self, reason: str) -> None:
        self.active = False
        self.reason = reason

    def observe(self, t: float, pts) -> None:
        if self.active:
            self._step(t, pts)
        self.static.add(t, pts)

    def _step(self, t: float, pts) -> None:
        prm = self.prm
        cands = person_candidates(pts, self.static, prm, keep_near=self.pos)
        dt = t - self._last_t
        gate = prm.start_match_m if self._first else prm.gate_m + prm.gate_speed_mps * dt
        near = sorted(((math.hypot(c[0] - self.pos[0], c[1] - self.pos[1]), c) for c in cands), key=lambda q: q[0])
        inside = [q for q in near if q[0] <= gate]
        if not inside:
            self._missed += 1
            if self._first:
                self.stop(ABORT_NO_START)
            elif self._missed > prm.max_lost_scans:
                self.stop(ABORT_LOST)
            return
        best = inside[0][1]
        others = [q for q in near if q[1] is not best and math.hypot(q[1][0] - best[0], q[1][1] - best[1]) <= prm.second_person_m]
        if others:
            self.stop(ABORT_SECOND)
            return
        self._travel += math.hypot(best[0] - self.pos[0], best[1] - self.pos[1])
        self.pos = (best[0], best[1])
        self._last_t, self._missed, self._first = t, 0, False
        self.track.append((round(t, 3), round(best[0], 3), round(best[1], 3), best[2], best[3]))
        if t - self._t0 > prm.max_handoff_s:
            self.stop(ABORT_TIME)
        elif self._travel > prm.max_travel_m:
            self.stop(ABORT_TRAVEL)


def eligible_reason(reason: str) -> bool:
    """看不到或框被裁切才准接手。驗證失敗、物理檢查造成的 LOST 不准。"""
    return reason in ("TARGET_LOST", "VERIFY_DEFERRED_TIMEOUT")


def person_near_track(person_bearing_rad, person_distance_m, track_range_m, track_bearing_rad,
                      gate_rad: float, gate_m: float) -> bool:
    """回到畫面的人是不是在光達追的位置附近。距離未知時只比方位。"""
    diff = math.atan2(math.sin(person_bearing_rad - track_bearing_rad), math.cos(person_bearing_rad - track_bearing_rad))
    if abs(diff) > gate_rad:
        return False
    if person_distance_m is None:
        return True
    return abs(person_distance_m - track_range_m) <= gate_m


HANDOFF_FIELDS = ["handoff_active", "handoff_reason", "handoff_x", "handoff_y"]

__all__ = ["HANDOFF_FIELDS", "LidarHandoff", "StaticMap", "TrackParams", "cluster_scan", "eligible_reason", "person_candidates",
           "person_near_track", "scan_world_points"]
