"""跟丟後沿已確認路徑續行（lost_continue_trail，obstacle_r1 項目 E，；預設關閉）。

⚠️ 這個功能讓「身分未確認時車子移動」由 0 變成有上限的非 0。只在以下全部成立時才動，
缺一就維持既有的立即停車：

  - control_mode == "breadcrumb" 且 breadcrumb_strict開啟：路徑點都是身分已確認時放的
  - 這一次 LOST 的原因是 TARGET_LOST（目標從畫面消失）；GUARD_SUSPICIOUS、VERIFY_FAILED、
    VERIFY_DEFERRED_TIMEOUT 一律立即停車
  - 收到新鮮的 /cmd_vel_guard/status（訊息 ≤ lost_continue_status_max_age_s），而且
    obstacle_guard_enabled 為真、scan_age_s < lost_continue_status_max_age_s（車上第一層  在運作）
  - 里程計可信（的過期／跳動檢查）
  - 有可走的路徑：進 LOST 前保留下來的 crumb，加上最後一次確認身分時人的位置（終點）

續行時：
  - 只沿凍結的路徑走，不加入任何新點；終點是最後一個已確認的點
  - 線速度上限 lost_continue_max_linear_ms（0.10 m/s，直接截斷、不經過加速度限制往上）；
    方向偏差 > 0.6 rad 時先原地轉
  - 任一條件觸發就停車：到達終點、續行 lost_continue_max_s（3.0 s）、累計移動 lost_continue_max_m（1.5 m）、
    guard 狀態不新鮮或關閉、里程計不可信
  - 狀態機照常每幀嘗試 reacquire（門檻 0.80，不在這裡改）；找回就回到原本的流程
  - 停車之後，若 lost_search_rotate（另一個旗標，預設關閉）開啟，且停車原因是到達終點或時間／距離上限，
    就朝人最後的行進方向原地轉（只轉不前進），轉到 0.15 rad 內或 lost_search_max_s 為止

純 Python，不 import rclpy。guard 狀態由呼叫端給一個函式：回傳 (status dict, 訊息年齡秒數) 或 None。
"""
from __future__ import annotations

import math
from typing import Callable, Optional

from .config import Config
from .geometry import RobotPose, world_to_body

GuardStatusFn = Callable[[], Optional[tuple]]

TURN_FIRST_RAD = 0.6
SEARCH_DONE_RAD = 0.15


def guard_status_ok(status_fn: Optional[GuardStatusFn], max_age_s: float) -> tuple[bool, str]:
    """(可以續行, 原因)。"""
    if status_fn is None:
        return False, "no guard status source"
    try:
        got = status_fn()
    except Exception as exc:  # noqa: BLE001 - 狀態來源出錯就當作沒有
        return False, f"guard status error {exc!r}"
    if got is None:
        return False, "guard status never received"
    status, age = got
    if age is None or age > max_age_s:
        return False, f"guard status stale {age}"
    if not isinstance(status, dict) or status.get("obstacle_guard_enabled") is not True:
        return False, "obstacle guard disabled"
    scan_age = status.get("scan_age_s")
    if scan_age is None or not scan_age < max_age_s:
        return False, f"scan stale {scan_age}"
    return True, "ok"


class TrailContinuation:
    """一次 LOST 的續行狀態。FollowPipeline 在 LOST 的每一拍呼叫 step()，離開 LOST 時呼叫 reset()。"""

    def __init__(self, config: Config):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.mode = "idle"            # idle → continuing → searching → done；或 refused
        self.path: list[tuple[float, float]] = []
        self.start_t: Optional[float] = None
        self.moved_m = 0.0
        self.prev_pose: Optional[RobotPose] = None
        self.search_heading: Optional[float] = None
        self.search_t: Optional[float] = None
        self.stop_reason: Optional[str] = None

    @property
    def active(self) -> bool:
        return self.mode in ("continuing", "searching")

    def begin(self, now: float, pose: RobotPose, crumbs, last_point, reason_code: Optional[str],
              status_fn: Optional[GuardStatusFn], odom_ok: bool, events: list) -> bool:
        """LOST 的第一拍：判斷要不要續行。"""
        cfg = self.config
        self.reset()
        why = None
        if reason_code != "TARGET_LOST":
            why = f"lost reason {reason_code}"
        elif not odom_ok:
            why = "odom not trusted"
        else:
            ok, msg = guard_status_ok(status_fn, cfg.lost_continue_status_max_age_s)
            if not ok:
                why = msg
        path = [tuple(p) for p in crumbs]
        if last_point is not None and (not path or math.hypot(last_point[0] - path[-1][0],
                                                               last_point[1] - path[-1][1]) > 1e-6):
            path.append(tuple(last_point))
        if why is None and not path:
            why = "no confirmed path"
        if why is None:
            gx, gy = world_to_body(pose, *path[-1])
            if math.hypot(gx, gy) <= cfg.waypoint_reached_m:
                why = "already at last confirmed point"
        if why is not None:
            self.mode = "refused"
            events.append(f"CONTINUE refused ({why})")
            return False
        self.mode = "continuing"
        self.path = path
        self.start_t = now
        self.prev_pose = pose
        events.append(f"CONTINUE start ({len(path)} points, end {path[-1][0]:.2f},{path[-1][1]:.2f})")
        return True

    def _stop(self, reason: str, events: list, pose: RobotPose, now: float) -> None:
        self.stop_reason = reason
        events.append(f"CONTINUE stop ({reason}; moved {self.moved_m:.2f} m)")
        if (self.config.lost_search_rotate and reason in ("reached", "time limit", "distance limit")
                and len(self.path) >= 1):
            if len(self.path) >= 2:
                (ax, ay), (bx, by) = self.path[-2], self.path[-1]
                heading = math.atan2(by - ay, bx - ax)
            else:
                bx, by = self.path[-1]
                heading = math.atan2(by - pose.y, bx - pose.x)
            self.search_heading = heading
            self.search_t = now
            self.mode = "searching"
            events.append(f"SEARCH start (heading {math.degrees(heading):.0f} deg)")
        else:
            self.mode = "done"

    def step(self, now: float, pose: RobotPose, status_fn: Optional[GuardStatusFn], odom_ok: bool,
             events: list) -> Optional[tuple[float, float, Optional[float]]]:
        """回傳 (linear 目標, angular 目標, linear 上限)，或 None 表示這拍要停車。"""
        cfg = self.config
        if self.mode == "continuing":
            if self.prev_pose is not None:
                self.moved_m += math.hypot(pose.x - self.prev_pose.x, pose.y - self.prev_pose.y)
            self.prev_pose = pose
            ok, msg = guard_status_ok(status_fn, cfg.lost_continue_status_max_age_s)
            if not odom_ok:
                self._stop("odom not trusted", events, pose, now)
                self.mode = "done"
                return None
            if not ok:
                self._stop(msg, events, pose, now)
                self.mode = "done"
                return None
            if now - self.start_t >= cfg.lost_continue_max_s:
                self._stop("time limit", events, pose, now)
            elif self.moved_m >= cfg.lost_continue_max_m:
                self._stop("distance limit", events, pose, now)
            else:
                ex, ey = world_to_body(pose, *self.path[-1])
                if math.hypot(ex, ey) <= cfg.waypoint_reached_m or ex <= 0.0 and math.hypot(ex, ey) < cfg.lookahead_m:
                    self._stop("reached", events, pose, now)
                else:
                    # 丟掉已到達或已在車後的點（終點除外），朝第一個超過 lookahead 的點；沒有就朝終點
                    while len(self.path) > 1:
                        gx, gy = world_to_body(pose, *self.path[0])
                        if math.hypot(gx, gy) <= cfg.waypoint_reached_m or gx <= 0.0:
                            self.path.pop(0)
                        else:
                            break
                    target = self.path[-1]
                    for p in self.path:
                        gx, gy = world_to_body(pose, *p)
                        if gx > 0.0 and math.hypot(gx, gy) > cfg.lookahead_m:
                            target = p
                            break
                    gx, gy = world_to_body(pose, *target)
                    err = math.atan2(gy, gx)
                    linear = cfg.lost_continue_max_linear_ms if abs(err) < TURN_FIRST_RAD else 0.0
                    return linear, cfg.kp_angular * err, cfg.lost_continue_max_linear_ms
        if self.mode == "searching":
            if not odom_ok:
                self.mode = "done"
                events.append("SEARCH stop (odom not trusted)")
                return None
            err = math.atan2(math.sin(self.search_heading - pose.yaw), math.cos(self.search_heading - pose.yaw))
            if abs(err) <= SEARCH_DONE_RAD or now - self.search_t >= cfg.lost_search_max_s:
                self.mode = "done"
                events.append(f"SEARCH stop ({'aligned' if abs(err) <= SEARCH_DONE_RAD else 'time limit'})")
                return None
            w = math.copysign(min(cfg.lost_search_angular_rads, cfg.kp_angular * abs(err)), err)
            return 0.0, w, 0.0
        return None


__all__ = ["TrailContinuation", "guard_status_ok"]
