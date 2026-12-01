"""第二層：允許短暫看不到人（FOLLOW_AVOID_BLIND， 提案，預設關閉；需要 FOLLOW_AVOID=1）。純 Python，不 import rclpy。

觸發（由 FollowPipeline 判斷）：FOLLOWING 中規劃器 no_admissible，但把視野限制拿掉（其他條件不變：外圈、護欄不會改）
就有可行弧線。這時狀態機轉 LOST（保留綁定與 gallery，比照尋人模式，不會因 LOST_TIMEOUT 回待機），由 BlindAvoid 接手：

  drive      用里程計推估的人位置（進入時的位置＋最近約 1 s 的速度，上限 1.0 m/s）當目標選弧線，不套視野限制，
             另加「人剛走過的路徑」獎勵。上限 AVOID_BLIND_MAX_S、車頭相對進入時偏轉 AVOID_BLIND_MAX_TURN_DEG；
             沒有可行弧線就停。朝推估位置的直線淨空 > AVOID_BLIND_PASSED_M（已繞過）也結束。
  turn_back  原地朝推估位置轉，直到推估方位在相機中央 ±AVOID_BLIND_CENTER_DEG 內。
  dwell      停 AVOID_BLIND_DWELL_S 讓狀態機用原本的找回條件判斷。
  結束       找回 → FOLLOWING（由狀態機決定）；沒找回 → 交給既有尋人模式（FOLLOW_SEARCH 的分段原地轉）。

補充（皆預設關閉，關閉時行為不變）：
  sweep      AVOID_BLIND_SWEEP：推估速度不可靠時，dwell 沒找回 → 以推估方位為中心先往繞行側、再往另一側各轉
             AVOID_BLIND_SWEEP_DEG（置中再判斷照常），掃完才交給尋人；尋人第一個方向用繞行側（pipeline 處理）。
  update     AVOID_BLIND_UPDATE：盲繞中看到候選人就用那一幀更新推估位置（update_target）。
  continue   AVOID_BLIND_CONTINUE：同一障礙事件再次觸發時，drive 只選原繞行側的弧線（start(..., side=)），上限
             AVOID_BLIND_CONT_MAX_S。

找回條件完全不變（狀態機 _try_reacquire_search 的 a–d）。drive 階段在人離開畫面之前不做找回判斷，
避免剛轉開、人還在畫面裡就找回又立刻觸發盲繞（來回切換）；這只會讓找回更晚，不會放寬。
"""
from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np

from .config import Config
from .geometry import RobotPose, world_to_body
from .local_planner import PlannerParams, camera_bearing, plan
from .swept_geom import swept_distance

BLIND_FIELDS = ("blind_active", "blind_elapsed_s", "blind_turn_deg", "pred_target_x", "pred_target_y",
                "blind_phase", "blind_reason")
TURN_STALL_S = 2.0       # 轉回時里程計這麼久沒轉動 → 當作轉不動，交給尋人
TURN_BACK_MAX_S = 8.0    # 轉回階段的總時間上限
MIN_OMEGA = 0.12


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class PersonTrack:
    """人最近的世界座標（里程計座標）位置，給推估速度與「剛走過的路徑」用。"""

    def __init__(self, keep_s: float = 5.0):
        self.keep_s = keep_s
        self.points: deque = deque()

    def add(self, t: float, x: float, y: float) -> None:
        self.points.append((t, x, y))
        while self.points and t - self.points[0][0] > self.keep_s:
            self.points.popleft()

    def last(self) -> Optional[tuple]:
        return self.points[-1] if self.points else None

    def velocity(self, now: float, window_s: float = 1.0, max_speed: float = 1.0) -> Optional[tuple]:
        """最近 window_s 內頭尾兩點的平均速度（m/s，世界座標）；點少於 3 或時間跨度 < 0.5 s 時 None（當作靜止）。"""
        pts = [p for p in self.points if now - p[0] <= window_s]
        if len(pts) < 3 or pts[-1][0] - pts[0][0] < 0.5:
            return None
        dt = pts[-1][0] - pts[0][0]
        vx, vy = (pts[-1][1] - pts[0][1]) / dt, (pts[-1][2] - pts[0][2]) / dt
        sp = math.hypot(vx, vy)
        if sp > max_speed:
            vx, vy = vx * max_speed / sp, vy * max_speed / sp
        return vx, vy

    def trail(self, now: float, keep_s: float) -> list:
        return [(x, y) for t, x, y in self.points if now - t <= keep_s]


class BlindAvoid:
    """一次盲繞。start() 由 pipeline 在觸發時呼叫；之後 LOST 期間每拍 step()。"""

    def __init__(self, config: Config, params: PlannerParams):
        self.cfg = config
        self.p = params
        self.episodes = 0
        self.reset()

    def reset(self) -> None:
        self.phase = "none"
        self.reason = ""
        self.start_t: Optional[float] = None
        self.start_yaw = 0.0
        self.p0: Optional[tuple] = None
        self.vel: Optional[tuple] = None
        self.trail_world: list = []
        self.left_view = False
        self._phase_t: Optional[float] = None
        self._dwell_until: Optional[float] = None
        self._prev_yaw: Optional[float] = None
        self._progress_t: Optional[float] = None
        self._v_nominal = 0.0
        self.last_pred: Optional[tuple] = None
        self.last_turn_deg = 0.0
        self.last_elapsed = 0.0
        self.side = 0                    # 這次盲繞車繞的那一側（+1 左、−1 右、0 未定）
        self.forced_side = 0             # 延續模式：只選這一側
        self.continued = False
        self._sweep_targets: list = []
        self._sweep_center_yaw: Optional[float] = None
        self.updates = 0
        self._recenters = 0
        self._clear_run = 0
        self._req_run = 0

    @property
    def active(self) -> bool:
        return self.phase != "none"

    def start(self, now: float, pose: RobotPose, person_xy: tuple, vel: Optional[tuple], trail_world: list,
              v_nominal: float, reason: str, side: int = 0) -> None:
        self.reset()
        if side:
            self.side = self.forced_side = int(side)
            self.continued = True
        self.phase = "drive"
        self.reason = reason
        self.start_t = now
        self.start_yaw = pose.yaw
        self.p0 = (now, person_xy[0], person_xy[1])
        self.vel = vel
        self.trail_world = list(trail_world)
        self._v_nominal = max(0.05, float(v_nominal))
        self._phase_t = now
        self.episodes += 1

    def vel_reliable(self) -> bool:
        return self.vel is not None and math.hypot(*self.vel) >= self.cfg.avoid_blind_vel_min_ms

    def update_target(self, now: float, xy: tuple, events: list, pose: Optional[RobotPose] = None) -> None:
        """AVOID_BLIND_UPDATE：看到候選人 → 推估改成這一幀的位置、速度當作 0。停留／掃描中且新位置偏離畫面中央
        超過 2 × AVOID_BLIND_CENTER_DEG 才回到轉回階段重新置中（每次盲繞最多 3 次）。"""
        if not self.active:
            return
        self.p0 = (now, float(xy[0]), float(xy[1]))
        self.vel = None
        self.updates += 1
        if self.phase in ("dwell", "sweep") and pose is not None and self._recenters < 3:
            b_cam = camera_bearing(world_to_body(pose, *xy), (0.0, 0.0, 0.0), self.p)
            if abs(b_cam) > math.radians(2.0 * self.cfg.avoid_blind_center_deg):
                self._recenters += 1
                self._to("turn_back", now, "candidate seen off-center, re-center", events)
                self._sweep_targets = []

    def predicted(self, now: float) -> tuple:
        t0, x, y = self.p0
        if self.vel is None:
            return x, y
        dt = min(max(0.0, now - t0), self.cfg.avoid_blind_max_s + TURN_BACK_MAX_S)
        return x + self.vel[0] * dt, y + self.vel[1] * dt

    def _to(self, phase: str, now: float, why: str, events: list) -> None:
        events.append(f"BLIND {self.phase} -> {phase} ({why})")
        self.phase = phase
        self.reason = why
        self._phase_t = now
        self._progress_t = now
        self._prev_yaw = None

    def _line_clear(self, points, origin, target) -> bool:
        """車體站在 origin（車體座標 (x, y)），車頭轉向 target 後直線前進：外圈 path_margin_m 內淨空超過
        passed_m（或到人前 0.5 m）就算「朝人的直線已經通了」。"""
        dx, dy = target[0] - origin[0], target[1] - origin[1]
        d = math.hypot(dx, dy)
        b = math.atan2(dy, dx)
        reach = max(0.3, min(self.cfg.avoid_blind_passed_m, d - 0.5))
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        if len(pts):
            px, py = pts[:, 0] - origin[0], pts[:, 1] - origin[1]
            c, s = math.cos(-b), math.sin(-b)
            pts = np.column_stack([c * px - s * py, s * px + c * py])
        return swept_distance(pts, self.p.geom, 0.1, 0.0, self.p.path_margin_m, 1.0, reach_m=reach) is None

    def _need_n(self) -> int:
        return max(1, int(self.cfg.avoid_commit)) if self.cfg.avoid_blind_continue else 1

    def _passed_n(self, points, pred_body) -> bool:
        """AVOID_BLIND_CONTINUE：「朝推估位置的直線已通」要連續 N 拍才算越過（光達左前方盲區會讓箱子時有時無）。"""
        if self._passed(points, pred_body):
            self._clear_run += 1
        else:
            self._clear_run = 0
        return self._clear_run >= self._need_n()

    def _clear_ok(self) -> bool:
        return self._req_run >= self._need_n()

    def _passed(self, points, pred_body) -> bool:
        return self._line_clear(points, (0.0, 0.0), pred_body)

    def step(self, now: float, pose: RobotPose, points, target_visible: bool, events: list) -> Optional[tuple]:
        """回傳 (v, ω)；回傳 None 代表這次盲繞結束、沒找回（交給尋人）。points 是車體座標光達點或 None（scan 不可用）。"""
        cfg = self.cfg
        if not self.active:
            return None
        if not target_visible:
            self.left_view = True
        self.last_elapsed = now - self.start_t
        self.last_turn_deg = math.degrees(abs(_wrap(pose.yaw - self.start_yaw)))
        pred = self.predicted(now)
        self.last_pred = pred
        pb = world_to_body(pose, *pred)
        if self.phase == "drive":
            if points is None:
                self._to("turn_back", now, "scan unavailable", events)
            elif self.last_elapsed >= (cfg.avoid_blind_cont_max_s if self.continued else cfg.avoid_blind_max_s):
                lim = cfg.avoid_blind_cont_max_s if self.continued else cfg.avoid_blind_max_s
                self._to("turn_back", now, f"time {lim:.1f}s", events)
            elif self.last_turn_deg >= cfg.avoid_blind_max_turn_deg:
                self._to("turn_back", now, f"turn {cfg.avoid_blind_max_turn_deg:.0f} deg", events)
            elif self._passed_n(points, pb):
                self._to("turn_back", now, "passed (clear toward predicted target)", events)
            else:
                d, b = math.hypot(*pb), math.atan2(pb[1], pb[0])
                v_req = max(0.05, min(self._v_nominal, cfg.kp_linear * (d - cfg.target_dist_m)))
                w_req = max(-cfg.max_angular_rads, min(cfg.max_angular_rads, cfg.kp_angular * b))
                trail = [world_to_body(pose, x, y) for x, y in self.trail_world]
                # 盲繞的目的就是讓「朝人的直線」通：弧線終點若已經通，加 avoid_blind_w_los
                los = (lambda end: cfg.avoid_blind_w_los if self._line_clear(points, end[:2], pb) else 0.0) \
                    if cfg.avoid_blind_w_los else None
                kw = {"forbid_side": -self.forced_side} if self.forced_side else {}
                dec = plan(points, (d, b), v_req, w_req, self.p, use_fov=False, trail=trail or None,
                           w_trail=cfg.avoid_w_trail, end_bonus=los, **kw)
                if dec.reason == "avoid" and dec.v > 0.0:
                    if cfg.avoid_blind_continue and not self.forced_side and dec.side != 0:
                        self.forced_side = dec.side          # 第一次選定一側後，這次盲繞不換邊
                    if dec.side != 0 and not self.side:
                        self.side = dec.side
                    return dec.v, dec.w
                self._req_run = self._req_run + 1 if dec.reason == "clear" else 0
                if dec.reason == "clear" and self._clear_ok():
                    self._to("turn_back", now, "passed (requested arc clear)", events)
                elif dec.reason == "clear":
                    return dec.v, dec.w                     # AVOID_BLIND_CONTINUE：還沒連續 N 拍淨空，照要求弧線前進
                else:
                    return 0.0, 0.0                     # 沒有可行弧線：停，等上限到再轉回
        if self.phase == "turn_back":
            b_cam = camera_bearing(pb, (0.0, 0.0, 0.0), self.p)
            if abs(b_cam) <= math.radians(cfg.avoid_blind_center_deg):
                self._to("dwell", now, "predicted target centered", events)
                self._dwell_until = now + cfg.avoid_blind_dwell_s
                return 0.0, 0.0
            if self._prev_yaw is not None and abs(_wrap(pose.yaw - self._prev_yaw)) > 1e-3:
                self._progress_t = now
            self._prev_yaw = pose.yaw
            if ((self._progress_t is not None and now - self._progress_t > TURN_STALL_S)
                    or now - self._phase_t > TURN_BACK_MAX_S):
                events.append("BLIND end: turn back stalled")
                self.reset()
                return None
            w = max(-cfg.avoid_blind_turn_omega, min(cfg.avoid_blind_turn_omega, 1.5 * b_cam))
            if abs(w) < MIN_OMEGA:
                w = math.copysign(MIN_OMEGA, b_cam)
            return 0.0, w
        if self.phase == "dwell":
            if self._dwell_until is None or now >= self._dwell_until:
                if cfg.avoid_blind_sweep and not self.vel_reliable() and self._sweep_center_yaw is None:
                    s_ = self.side or 1
                    self._sweep_center_yaw = pose.yaw
                    a = math.radians(cfg.avoid_blind_sweep_deg)
                    self._sweep_targets = [pose.yaw + s_ * a, pose.yaw - s_ * a]
                    self._to("sweep", now, f"prediction stale, sweep {'+' if s_ > 0 else '-'} first", events)
                else:
                    events.append(f"BLIND end: not reacquired after dwell ({now - self.start_t:.1f}s)")
                    self.reset()
                    return None
            else:
                return 0.0, 0.0
        if self.phase == "sweep":
            while self._sweep_targets and abs(_wrap(self._sweep_targets[0] - pose.yaw)) <= math.radians(3.0):
                self._sweep_targets.pop(0)
                self._progress_t = now
            if not self._sweep_targets:
                events.append(f"BLIND end: not reacquired after sweep ({now - self.start_t:.1f}s)")
                self.reset()
                return None
            if self._prev_yaw is not None and abs(_wrap(pose.yaw - self._prev_yaw)) > 1e-3:
                self._progress_t = now
            self._prev_yaw = pose.yaw
            if self._progress_t is not None and now - self._progress_t > TURN_STALL_S:
                events.append("BLIND end: sweep stalled")
                self.reset()
                return None
            err = _wrap(self._sweep_targets[0] - pose.yaw)
            w = max(-cfg.avoid_blind_turn_omega, min(cfg.avoid_blind_turn_omega, 1.5 * err))
            if abs(w) < MIN_OMEGA:
                w = math.copysign(MIN_OMEGA, err)
            return 0.0, w
        return None

    def row(self) -> dict:
        if not self.active:
            return {"blind_active": 0, "blind_elapsed_s": "", "blind_turn_deg": "", "pred_target_x": "",
                    "pred_target_y": "", "blind_phase": "none", "blind_reason": ""}
        px, py = self.last_pred if self.last_pred is not None else ("", "")
        return {"blind_active": 1, "blind_elapsed_s": f"{self.last_elapsed:.2f}",
                "blind_turn_deg": f"{self.last_turn_deg:.1f}",
                "pred_target_x": "" if px == "" else f"{px:.3f}", "pred_target_y": "" if py == "" else f"{py:.3f}",
                "blind_phase": self.phase, "blind_reason": self.reason}


__all__ = ["BLIND_FIELDS", "BlindAvoid", "PersonTrack"]
