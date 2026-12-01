"""遇障礙尋人（FOLLOW_SEARCH，預設關閉）。純 Python，不 import rclpy。

兩個元件，都由 FollowPipeline 在旗標開啟時建立；關閉時完全不建立、不呼叫：

- BlockMonitor：讀車上護欄的 /cmd_vel_guard/status（呼叫端給一個函式，回傳 (status dict, 訊息年齡)
  或 None），判斷「前進被擋」是否持續 ≥ search_block_s（障礙事件），以及現在是否在事件期間或
  事件結束後 search_timeout_s 內（armed）。狀態超過 search_status_max_age_s 沒更新、護欄關閉、
  scan 過期都視為未知：未知時 armed 一律為 False，不觸發任何尋人動作。
- SearchRotator：尋人模式中目標不可見時的分段原地轉向。每段轉 search_step_deg、停 search_dwell_s；
  方向先朝目標最後的方位；轉角一律由里程計 yaw 累計（不用時間估算），里程計逾時就停；
  護欄回報轉向被擋（rot_block）就換方向，兩側都擋或轉滿 search_max_deg 就 exhausted。

狀態機（follow/state_machine.py）負責：進 LOST 那一拍若 armed 就進尋人模式、保留 gallery、
逾時改用 search_timeout_s、找回改用 a–d 條件。對外 state 仍是 LOST；子狀態看 search_phase。

search_phase：none（不在尋人模式）／hold（尋人模式但不轉：目標仍看得到、護欄狀態未知、里程計逾時，
或剛進入）／rotate／dwell／found（找回的那一拍）／exhausted（轉滿或兩側都擋，等逾時）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

from .config import Config

GuardStatusFn = Callable[[], Optional[tuple]]

# 現有護欄 --swept-path 的原地轉限制把 ω 壓到 0 時的 limit_reason（cmd_vel_guard.py _evaluate_motion）
TURN_LIMIT_REASONS = ("turn", "memory", "side", "rot_block")

PHASES = ("none", "hold", "rotate", "dwell", "found", "exhausted")


@dataclass
class GuardView:
    valid: bool                    # 狀態新鮮、護欄開啟、scan 沒過期
    blocked: bool                  # 前進被擋（valid 才有意義）
    rot_blocked: bool              # 護欄回報原地轉向被擋
    rot_block_dir: Optional[int]   # 被擋的轉向方向（+1 左、-1 右）；護欄沒給時 None
    reason: str


def read_guard(status_fn: Optional[GuardStatusFn], config: Config) -> GuardView:
    """把護欄狀態轉成尋人模式要的判斷。任何例外、缺欄位都當作未知。"""
    if status_fn is None:
        return GuardView(False, False, False, None, "no guard status source")
    try:
        got = status_fn()
    except Exception as exc:  # noqa: BLE001 - 狀態來源出錯就當作未知
        return GuardView(False, False, False, None, f"guard status error {exc!r}")
    if got is None:
        return GuardView(False, False, False, None, "guard status never received")
    status, age = got
    max_age = config.search_status_max_age_s
    if age is None or age > max_age:
        return GuardView(False, False, False, None, f"guard status stale {age}")
    if not isinstance(status, dict) or status.get("obstacle_guard_enabled") is not True:
        return GuardView(False, False, False, None, "obstacle guard disabled")
    scan_age = status.get("scan_age_s")
    action = status.get("action")
    if scan_age is None or not scan_age < max_age or action == "scan_stale":
        return GuardView(False, False, False, None, f"scan stale {scan_age}")
    scale = status.get("scale")
    blocked = action == "stop" or (
        action == "slow" and isinstance(scale, (int, float))
        and scale * config.max_linear_ms < config.search_slow_block_mps)
    rot = status.get("rot_block") is True
    omega_scale = status.get("omega_scale")
    if (not rot and isinstance(omega_scale, (int, float)) and omega_scale <= 0.0
            and status.get("limit_reason") in TURN_LIMIT_REASONS):
        rot = True
    d = status.get("rot_block_dir")
    rot_dir = int(d) if isinstance(d, (int, float)) and d in (1, -1) else None
    return GuardView(True, bool(blocked), rot, rot_dir if rot else None, f"action={action}")


class BlockMonitor:
    """障礙事件：runner 要求前進（上一拍線速度 > 0）而護欄回報前進被擋，持續 ≥ search_block_s。
    armed＝事件期間或事件最後一拍後 search_timeout_s 內，且狀態有效。

    「要求前進」這一條：車在 LOST／IDLE／WAITING 不想走時，人站在保險桿前護欄也會回報 stop，那不是障礙
    。"""

    def __init__(self, config: Config):
        self.config = config
        self._blocked_since: Optional[float] = None
        self._last_event_t: Optional[float] = None
        self.view = GuardView(False, False, False, None, "not updated")
        self.armed = False
        self.events = 0              # 障礙事件開始的次數（統計用）
        self._in_event = False

    def update(self, now: float, status_fn: Optional[GuardStatusFn], wants_forward: bool = True,
               planner_blocked: bool = False) -> bool:
        """planner_blocked（FOLLOW_AVOID_BLIND 才會傳 True）：規劃器 no_admissible 把線速度改成 0（控制器原本要前進），
        護欄看不到前進指令、不會回報 stop，但對尋人來說一樣是「想前進而被擋」。仍要求護欄狀態有效。"""
        cfg = self.config
        self.view = view = read_guard(status_fn, cfg)
        if view.valid and ((view.blocked and wants_forward) or planner_blocked):
            if self._blocked_since is None:
                self._blocked_since = now
            if now - self._blocked_since >= cfg.search_block_s:
                if not self._in_event:
                    self.events += 1
                self._in_event = True
                self._last_event_t = now
        else:
            self._blocked_since = None
            self._in_event = False
        self.armed = view.valid and self._last_event_t is not None and (
            now - self._last_event_t <= cfg.search_timeout_s)
        return self.armed


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class SearchRotator:
    """一次尋人模式的分段轉向。start() 進尋人模式時呼叫；之後每拍 step() 回傳角速度（線速度永遠 0）。"""

    def __init__(self, config: Config):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.phase = "none"
        self.direction = 1
        self.turned_rad = 0.0          # 累計已轉（絕對值，各段相加）
        self.segment_rad = 0.0         # 這一段已轉
        self.blocked_dirs: set[int] = set()
        self._prev_yaw: Optional[float] = None
        self._dwell_until: Optional[float] = None
        self._progress_t: Optional[float] = None
        self.stop_reason: Optional[str] = None

    @property
    def active(self) -> bool:
        return self.phase != "none"

    def start(self, now: float, last_bearing_rad: Optional[float]) -> None:
        self.reset()
        self.phase = "hold"
        self.direction = -1 if (last_bearing_rad is not None and last_bearing_rad < 0.0) else 1

    def _switch_direction(self, now: float, why: str, events: list) -> None:
        self.blocked_dirs.add(self.direction)
        if -self.direction in self.blocked_dirs:
            self.phase = "exhausted"
            self.stop_reason = f"both directions blocked ({why})"
            events.append(f"SEARCH exhausted: {self.stop_reason}")
            return
        self.direction = -self.direction
        self.segment_rad = 0.0
        self._progress_t = now
        events.append(f"SEARCH {why} -> direction {'+' if self.direction > 0 else '-'}")

    def step(self, now: float, *, target_visible: bool, guard: GuardView,
             yaw: Optional[float], odom_age_s: Optional[float], events: list) -> float:
        """回傳這一拍的 ω（rad/s）。target_visible：原目標 track 這一拍看得到。"""
        cfg = self.config
        if self.phase in ("none", "exhausted", "found"):
            self._prev_yaw = yaw
            return 0.0
        # 里程計累計：不論這一拍轉不轉都更新，指令停了以後的慣性也算進去（只算往目前方向的部分）
        odom_ok = yaw is not None and odom_age_s is not None and odom_age_s <= cfg.search_odom_max_age_s
        if odom_ok and self._prev_yaw is not None and self.phase == "rotate":
            d = _wrap(yaw - self._prev_yaw) * self.direction
            if d > 1e-4:
                self.turned_rad += d
                self.segment_rad += d
                self._progress_t = now
        self._prev_yaw = yaw if odom_ok else None

        if target_visible or not guard.valid or not odom_ok:
            why = ("target visible" if target_visible else
                   ("guard " + guard.reason) if not guard.valid else f"odom stale {odom_age_s}")
            if self.phase != "hold":
                events.append(f"SEARCH hold ({why})")
            self.phase = "hold"
            self._progress_t = None
            return 0.0
        if self.turned_rad >= math.radians(cfg.search_max_deg) - 1e-6:
            self.phase = "exhausted"
            self.stop_reason = f"turned {math.degrees(self.turned_rad):.0f} deg"
            events.append(f"SEARCH exhausted: {self.stop_reason}")
            return 0.0
        if guard.rot_blocked and (guard.rot_block_dir is None or guard.rot_block_dir == self.direction):
            self._switch_direction(now, "rot_block", events)
            if self.phase == "exhausted":
                return 0.0
        if self.phase == "dwell":
            if now < (self._dwell_until or now):
                return 0.0
            self.phase = "rotate"
            self.segment_rad = 0.0
            self._progress_t = now
        elif self.phase == "hold":
            self.phase = "rotate"
            self.segment_rad = 0.0
            self._progress_t = now
            events.append(f"SEARCH rotate direction {'+' if self.direction > 0 else '-'}")
        # phase == rotate
        if self.segment_rad >= math.radians(cfg.search_step_deg) - 1e-6:
            self.phase = "dwell"
            self._dwell_until = now + cfg.search_dwell_s
            self.segment_rad = 0.0
            events.append(f"SEARCH dwell at {math.degrees(self.turned_rad):.0f} deg")
            return 0.0
        if self._progress_t is not None and now - self._progress_t > cfg.search_stall_s:
            self._switch_direction(now, "stall (odom not turning)", events)
            if self.phase == "exhausted":
                return 0.0
        return self.direction * cfg.search_omega

    def found(self) -> None:
        self.phase = "found"

    def pause(self) -> None:
        """SEARCH_CENTER 置中期間：不累計轉角（置中的轉動不算尋人轉角），也不判斷轉不動。"""
        self._prev_yaw = None
        self._progress_t = None

    def resume(self, now: float) -> None:
        """置中結束、恢復原本的轉動。"""
        self._prev_yaw = None
        self._progress_t = now

    def row(self, remaining_s: Optional[float]) -> dict:
        return {"search_phase": self.phase,
                "search_dir": "" if self.phase == "none" else self.direction,
                "search_turned_deg": "" if self.phase == "none" else f"{math.degrees(self.turned_rad):.1f}",
                "search_remaining_s": "" if remaining_s is None else f"{remaining_s:.1f}"}


SEARCH_FIELDS = ("search_phase", "search_dir", "search_turned_deg", "search_remaining_s",
                 "search_armed", "guard_blocked", "guard_rot_block")


__all__ = ["BlockMonitor", "GuardView", "PHASES", "SEARCH_FIELDS", "SearchRotator", "read_guard"]
