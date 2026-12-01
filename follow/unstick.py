"""沿路徑跟的死結解除（BREADCRUMB_UNSTICK，預設關閉）。純邏輯，不 import rclpy。

死結：線速度看人（人已在目標距離，v≈0）、角速度看舊路徑點（已對正，ω≈0），人在 −42° 車也不動。

進入：FOLLOWING／WAITING，上一拍要求的 |v| < unstick_v_eps 且 |ω| < unstick_w_eps，連續 unstick_hold_s 秒，
      而且人的方位超過 unstick_enter_deg。
期間：方向朝人、不前進；並把舊路徑點清掉（比人遠的、方位和人差超過 unstick_crumb_bearing_deg 的）。
      只在人已在目標距離內（d ≤ target＋unstick_near_margin_m）才清；人還遠時舊點可能是繞障路線。
解除：人的方位回到 unstick_exit_deg 以內（遲滯 15°→8°）。沒有觀測的拍數不改變狀態。
"""
from __future__ import annotations

import math
from typing import Optional


class UnstickMonitor:
    def __init__(self, config):
        self.cfg = config
        self.active = False
        self._still_since: Optional[float] = None
        self.enters = 0

    def reset(self) -> None:
        self.active = False
        self._still_since = None

    def update(self, now: float, last_v: float, last_w: float, bearing_rad: float) -> bool:
        """回傳這一拍要不要只轉向朝人。"""
        cfg = self.cfg
        deg = abs(math.degrees(bearing_rad))
        if self.active:
            if deg <= cfg.unstick_exit_deg:
                self.active = False
                self._still_since = None
            return self.active
        if abs(last_v) < cfg.unstick_v_eps and abs(last_w) < cfg.unstick_w_eps:
            if self._still_since is None:
                self._still_since = now
            if now - self._still_since >= cfg.unstick_hold_s and deg > cfg.unstick_enter_deg:
                self.active = True
                self.enters += 1
        else:
            self._still_since = None
        return self.active


def stale_crumb(crumb_body: tuple[float, float], distance_m: float, bearing_rad: float, max_bearing_deg: float) -> bool:
    """人已在目標距離內時，這個路徑點（車體座標）算不算舊點：比人遠，或方位和人差太多。"""
    gx, gy = crumb_body
    if math.hypot(gx, gy) > distance_m:
        return True
    diff = math.atan2(math.sin(math.atan2(gy, gx) - bearing_rad), math.cos(math.atan2(gy, gx) - bearing_rad))
    return abs(math.degrees(diff)) > max_bearing_deg


UNSTICK_FIELDS = ["unstick_active"]

__all__ = ["UNSTICK_FIELDS", "UnstickMonitor", "stale_crumb"]
