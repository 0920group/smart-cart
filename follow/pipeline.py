"""Main loop assembly: frame -> perception -> guards -> state machine -> control.

Nothing here touches ROS: `step()` returns a Command and stops there. On the
car, `follow.runner --ros2` calls `step()` once per colour frame and publishes
the result through `follow.ros2.bridge`. `--demo` runs a scripted simulation
with no camera and no robot.
"""

from __future__ import annotations

import argparse
import math
from typing import Optional, Sequence

import numpy as np

from .config import Config, load_config
from .control import FollowController, bearing_from_bbox
from .depth import DepthProvider, FakeDepth
from .diagnostics import (
    DepthDiagnostics,
    DepthQualityReason,
    DiagnosticsRecorder,
    ReidDecision,
    StepDiagnostics,
    classify_depth_reason,
    recorder_from_config,
)
from dataclasses import replace

from .geometry import CameraIntrinsics, RobotPose, TargetObservation, body_to_world, world_to_body
from .guards import PhysicsGuard
from .lidar_track import LidarHandoff, TrackParams, eligible_reason, person_near_track, scan_world_points
from .los import LosSelector, clear_crumb_heading, clear_heading_near
from .blind import BlindAvoid, PersonTrack
from .local_planner import LocalPlanner, PlannerParams, camera_bearing
from .local_planner import plan as plan_arcs
from .search_center import SearchCenter
from .tierb import TierB, TierBParams
from .lost_continue import TrailContinuation
from .search import BlockMonitor, SearchRotator
from .unstick import UnstickMonitor, stale_crumb
from .odometry import OdometryProvider, StaticOdometryProvider
from .state_machine import FollowStateMachine
from .types import Command, Person, State, StepInput, StepResult


AVOID_EVENT_SWITCH_M = 0.3      # AVOID_BLIND_CONTINUE：人相對第一次盲繞時往另一側橫移這麼多就不延續


class FollowPipeline:
    def __init__(
        self,
        config: Optional[Config] = None,
        scorer=None,
        depth: Optional[DepthProvider] = None,
        perception=None,
        recorder: Optional[DiagnosticsRecorder] = None,
        odometry: Optional[OdometryProvider] = None,
        intrinsics: Optional[CameraIntrinsics] = None,
        guard_status=None,
        scan_provider=None,
        avoid_scan_provider=None,
    ):
        self.config = config or load_config()
        # lost_continue_trail用：回傳 (/cmd_vel_guard/status dict, 訊息年齡秒數) 或 None。
        # runner --ros2 才會接上；沒接（錄影重播、測試）時永遠不續行。
        self.guard_status = guard_status
        self.guard = PhysicsGuard(self.config)
        self.state_machine = FollowStateMachine(self.config, scorer=scorer, guard=self.guard)
        # Camera intrinsics are a property of the hardware, not of the tick, so
        # they are handed over once here rather than plumbed through StepInput.
        self.controller = FollowController(self.config, intrinsics=intrinsics)
        self.depth = depth
        self.perception = perception
        # LOG_LEVEL defaults to OFF, so an unconfigured recorder is a no-op:
        # existing callers see no new console or file output.
        self.recorder = recorder if recorder is not None else recorder_from_config(self.config)
        # No odometry source is the common case until vehicle integration:
        # StaticOdometryProvider reproduces the old fixed-frame assumption
        # exactly, so callers that never pass `odometry` see unchanged
        # behaviour (see FollowController.update's `robot_pose` docstring).
        self.odometry: OdometryProvider = odometry if odometry is not None else StaticOdometryProvider()
        # breadcrumb_strict：上一拍的位姿與時間，判斷里程計跳動用
        self._strict_prev_pose: Optional[RobotPose] = None
        self._strict_prev_t: Optional[float] = None
        # 最後一次確認身分時人的世界座標（breadcrumb_strict 才更新），續行的終點
        self._last_confirmed_point: Optional[tuple[float, float]] = None
        self._continuer = TrailContinuation(self.config)
        # BREADCRUMB_LOS：只有開關打開且是 breadcrumb 模式才建立；None 時走原本的路徑。
        self.los: Optional[LosSelector] = None
        if self.config.breadcrumb_los and self.config.control_mode == "breadcrumb":
            self.los = LosSelector(self.config, scan_provider)
        self.los_decision = None
        # BREADCRUMB_UNSTICK：同樣只有開關打開且是 breadcrumb 才建立
        self.unstick: Optional[UnstickMonitor] = None
        if self.config.breadcrumb_unstick and self.config.control_mode == "breadcrumb":
            self.unstick = UnstickMonitor(self.config)
        self.unstick_active = False
        self._last_cmd = (0.0, 0.0)
        # LIDAR_HANDOFF：開關打開且有 /scan 提供者才建立。LOST 期間才動作，不改狀態機、不碰 gallery、不改門檻。
        self.handoff: Optional[LidarHandoff] = None
        self._handoff_scan_provider = scan_provider
        self._handoff_scan_t: Optional[float] = None
        self._handoff_last = None          # (世界座標, 方位 rad, 時間)
        self._handoff_score: Optional[float] = None
        self.handoff_driving = False
        if self.config.lidar_handoff and scan_provider is not None:
            cfg = self.config
            self.handoff = LidarHandoff(TrackParams(second_person_m=cfg.handoff_second_person_m,
                                                    max_handoff_s=cfg.handoff_max_s, max_travel_m=cfg.handoff_max_travel_m))
        # FOLLOW_SEARCH：只有開關打開才建立；None 時走原本的路徑。護欄狀態來自 guard_status
        # （runner --ros2 才接得上；沒接時 armed 永遠 False，永遠不進尋人模式）。
        self.search_monitor: Optional[BlockMonitor] = None
        self.search: Optional[SearchRotator] = None
        self._last_target_bearing: Optional[float] = None
        self._search_now = 0.0
        self._search_prev_linear = 0.0     # 上一拍 pipeline 要求的線速度（障礙事件要「想前進而被擋」）
        if self.config.follow_search:
            self.search_monitor = BlockMonitor(self.config)
            self.search = SearchRotator(self.config)
        # FOLLOW_AVOID：開關打開才建立；avoid_scan_provider 回傳
        # (angle_min, angle_increment, ranges, range_min, range_max, 年齡秒) 或 None（runner --ros2 才接得上）。
        self.avoid: Optional[LocalPlanner] = None
        self._avoid_scan_provider = avoid_scan_provider
        self.avoid_decision = None
        if self.config.follow_avoid:
            self.avoid = LocalPlanner(PlannerParams.from_config(self.config),
                                      scan_max_age_s=self.config.avoid_scan_max_age_s)
        self._avoid_points = None          # 這一拍 _avoid_command 用的光達點與要求的 (v, ω)（盲繞觸發判斷用）
        self._avoid_req = (0.0, 0.0)
        # FOLLOW_AVOID_BLIND（需 FOLLOW_AVOID）與 SEARCH_CENTER：開關打開才建立；None 時走原本的路徑。
        self.blind: Optional[BlindAvoid] = None
        self.person_track: Optional[PersonTrack] = None
        self.blind_log: list = []          # 每次盲繞：(開始, 結束, 結果)
        self._blind_start_t: Optional[float] = None
        self._planner_blocked = False      # 上一拍規劃器 no_admissible 而控制器要前進（盲繞開啟時才算障礙事件）
        if self.config.follow_avoid_blind and self.avoid is not None:
            self.blind = BlindAvoid(self.config, self.avoid.p)
            self.person_track = PersonTrack(keep_s=max(self.config.avoid_trail_s, 1.0))
        self.center: Optional[SearchCenter] = SearchCenter(self.config) if self.config.search_center else None
        self._cam_params = PlannerParams.from_config(self.config)
        # 盲繞沒找回後尋人第一個方向的提示；同一障礙事件
        # {"side", "t0", "clear_run"}。旗標關時永遠是 None。
        self._search_dir_hint = 0
        self._avoid_event: Optional[dict] = None
        self._blind_origin = None          # 這次障礙事件第一次盲繞開始時（人的世界座標, 車頭 yaw）
        self.blind_stats = {"fresh": 0, "continued": 0, "updates": 0, "sweeps": 0, "events_passed": 0}
        # TIERB_SHADOW（提案）：條件 B 影子模式，只讀這一拍的結果，不改任何決策。
        self.tierb: Optional[TierB] = TierB(TierBParams.from_config(self.config)) if self.config.tierb_shadow else None

    @property
    def breadcrumb_strict(self) -> bool:
        return self.config.breadcrumb_strict and self.config.control_mode == "breadcrumb"

    @property
    def lost_continue_enabled(self) -> bool:
        return self.breadcrumb_strict and self.config.lost_continue_trail

    def _v2_crumb_heading(self, pose: RobotPose) -> Optional[float]:
        """BREADCRUMB_LOS_V2 追路徑點時的方向：見 follow.los.clear_crumb_heading。"""
        scan = self.los.scan_provider()
        if scan is None or scan.age_s > self.config.los_scan_max_age_s:
            return None
        cfg = self.config
        crumbs = [world_to_body(pose, *p) for p in self.controller.trail.points]
        half = cfg.los_v2_body_half_m + cfg.los_v2_safety_m
        heading = clear_crumb_heading(scan, crumbs, half_width_m=half, lidar_x=cfg.los_lidar_x_m,
                                      skip_near_m=cfg.los_skip_near_m, min_points=cfg.los_min_points,
                                      min_dist_m=cfg.los_v2_min_crumb_m)
        if heading is not None:
            return heading
        # 到路徑點的直線都會切到障礙物：往路徑點方向附近找走得開的方向，不要等守門程式停車
        ahead = [c for c in crumbs if c[0] > 0.0 and math.hypot(*c) >= cfg.los_v2_min_crumb_m]
        if not ahead:
            return None
        base = math.atan2(ahead[0][1], ahead[0][0])
        return clear_heading_near(scan, base, half_width_m=half, lidar_x=cfg.los_lidar_x_m,
                                  skip_near_m=cfg.los_skip_near_m, min_points=cfg.los_min_points)

    def _odom_age_s(self) -> Optional[float]:
        """里程計多久沒更新；提供者沒有 age_s（Static／Simulated）時視為永遠新鮮（0）。

        Ros2OdometryProvider.age_s() 不帶參數時用 time.monotonic()，與收到訊息時的時鐘相同。"""
        fn = getattr(self.odometry, "age_s", None)
        return fn() if callable(fn) else 0.0

    def _strict_odom_check(self, now: float, pose: RobotPose, events: list) -> bool:
        """breadcrumb_strict：里程計可信就回傳 True。跳動時清空 crumb。每拍都要呼叫。"""
        cfg = self.config
        ok = True
        age = self._odom_age_s()
        if age is None or age > cfg.breadcrumb_odom_max_age_s:
            ok = False
            events.append("BREADCRUMB odom stale " + ("never" if age is None else f"{age:.2f}s"))
        prev, prev_t = self._strict_prev_pose, self._strict_prev_t
        if prev is not None and prev_t is not None:
            dt = max(0.0, now - prev_t)
            moved = math.hypot(pose.x - prev.x, pose.y - prev.y)
            turned = abs(math.atan2(math.sin(pose.yaw - prev.yaw), math.cos(pose.yaw - prev.yaw)))
            if (moved > cfg.breadcrumb_odom_jump_m + 2.0 * cfg.max_linear_ms * dt
                    or turned > cfg.breadcrumb_odom_jump_rad + 2.0 * cfg.max_angular_rads * dt):
                ok = False
                dropped = len(self.controller.trail)
                self.controller.trail.clear()
                events.append(f"BREADCRUMB odom jump {moved:.2f}m {math.degrees(turned):.0f}deg "
                              f"-> cleared {dropped} crumbs")
        self._strict_prev_pose, self._strict_prev_t = pose, now
        return ok

    def _handoff_filter(self, inp: StepInput) -> StepInput:
        """接手期間只讓光達追的位置附近的人進狀態機（只會更嚴格，分數門檻不動）。"""
        pose = self.odometry.get_pose(inp.now)
        dx, dy = self.handoff.pos[0] - pose.x, self.handoff.pos[1] - pose.y
        rng = math.hypot(dx, dy)
        brg = math.atan2(dy, dx) - pose.yaw
        cfg = self.config
        keep = []
        for p in inp.persons:
            b = inp.bearings.get(p.track_id) if inp.bearings else None
            if b is None and self.controller.intrinsics is not None:
                b = bearing_from_bbox(p, cfg, self.controller.intrinsics)
            if b is None:
                continue
            b = b - math.radians(cfg.handoff_bearing_offset_deg)
            if person_near_track(b, inp.depth.get(p.track_id), rng, brg, math.radians(cfg.handoff_return_deg), cfg.handoff_return_m):
                keep.append(p)
        return replace(inp, persons=keep)

    def _handoff_feed(self, now: float, pose: RobotPose) -> None:
        """每拍把新的 /scan 餵給追蹤器。"""
        scan = self._handoff_scan_provider()
        if scan is None or scan.age_s > self.config.los_scan_max_age_s:
            if self.handoff.active:
                self.handoff.stop("scan過期")
            return
        t = now - scan.age_s
        if self._handoff_scan_t is not None and abs(t - self._handoff_scan_t) < 1e-3:
            return
        self._handoff_scan_t = t
        self.handoff.observe(t, scan_world_points(scan.angle_min, scan.angle_increment, scan.ranges, pose.x, pose.y, pose.yaw,
                                                  self.config.los_lidar_x_m))

    def _handoff_begin(self, now: float, out) -> None:
        """進 LOST 那一拍：條件都符合才接手。"""
        cfg = self.config
        if out.transition is None or out.transition.to_state != State.LOST.value or self.handoff.active:
            return
        reason = out.transition.reason.value
        if not eligible_reason(reason):
            self.handoff.reason = f"不接手:{reason}"
        elif self._handoff_score is None or self._handoff_score < cfg.handoff_min_score:
            self.handoff.reason = "不接手:驗證分數"
        elif self._handoff_last is None or now - self._handoff_last[2] > cfg.handoff_last_seen_max_s:
            self.handoff.reason = "不接手:位置太舊"
        elif abs(math.degrees(self._handoff_last[1])) < cfg.handoff_edge_deg:
            self.handoff.reason = "不接手:不在畫面邊緣"
        else:
            self.handoff.begin(now, self._handoff_last[0])
            out.events.append(f"HANDOFF begin {self._handoff_last[0][0]:.2f} {self._handoff_last[0][1]:.2f}")

    def _handoff_command(self, now: float, pose: RobotPose, strict_odom_ok: bool):
        """接手中的 (線速度, 角速度)：朝光達追的位置，第二版鎖住時沿路徑點。上限 handoff_max_linear_ms。"""
        cfg = self.config
        dx, dy = self.handoff.pos[0] - pose.x, self.handoff.pos[1] - pose.y
        d = math.hypot(dx, dy)
        b = math.atan2(math.sin(math.atan2(dy, dx) - pose.yaw), math.cos(math.atan2(dy, dx) - pose.yaw))
        heading = b
        linear = max(0.0, cfg.kp_linear * (d - cfg.target_dist_m))
        if self.los is not None:
            self.los_decision = self.los.select(now, d, b, pose=pose)
            if self.los_decision.mode == "crumb" and cfg.breadcrumb_los_v2:
                h = self._v2_crumb_heading(pose)
                if h is not None:
                    heading = h
                    linear = max(linear, cfg.handoff_max_linear_ms)    # 繞障時人可能已經很近，仍要走完路徑
        if not strict_odom_ok:
            linear = 0.0
        return linear, cfg.kp_angular * heading

    def release(self, now: float, reason: str = "external release") -> bool:
        """解除綁定、回 IDLE（web link 的 release）。只能由跑 step() 的同一個執行緒、在兩次 step() 之間呼叫。

        狀態機清掉目標與 gallery；路徑點、續行、光達接手由下一拍 step() 的 IDLE 分支照既有流程收掉
        （送零、清 trail）。已經是 IDLE 時回 False。
        """
        return self.state_machine.release(now, reason)

    def search_row(self, now: float) -> dict:
        """per_frame 的 FOLLOW_SEARCH 欄位（follow.search.SEARCH_FIELDS）。只有開關打開時才呼叫。"""
        view = self.search_monitor.view
        row = self.search.row(self.state_machine.search_remaining_s(now))
        row.update({"search_armed": int(self.search_monitor.armed),
                    "guard_blocked": int(view.blocked) if view.valid else "",
                    "guard_rot_block": int(view.rot_blocked) if view.valid else ""})
        return row

    def search_snapshot(self, now: Optional[float] = None) -> dict:
        """web link /api/v1/state 的 search 欄位。now 用 pipeline 的時間軸（預設最近一拍 step 的 now）。"""
        now = self._search_now if now is None else now
        view = self.search_monitor.view
        return {"phase": self.search.phase, "active": self.state_machine.search_active,
                "armed": self.search_monitor.armed,
                "turned_deg": round(math.degrees(self.search.turned_rad), 1) if self.search.active else None,
                "remaining_s": (None if self.state_machine.search_remaining_s(now) is None
                                else round(self.state_machine.search_remaining_s(now), 1)),
                "direction": self.search.direction if self.search.active else None,
                "guard_valid": view.valid, "guard_blocked": view.blocked if view.valid else None}

    def _center_candidates(self, inp: StepInput) -> dict:
        """SEARCH_CENTER：{track_id: (這一拍尋人模式的分數, 相機方位 rad)}。分數只來自狀態機（物理檢查判可疑的不計分）。"""
        scores = self.state_machine.search_scores
        out = {}
        for p in inp.persons or []:
            if p.track_id is None or p.track_id not in scores:
                continue
            b = inp.bearings.get(p.track_id) if inp.bearings else None
            d = inp.depth.get(p.track_id)
            if b is not None and d is not None:
                cam_b = camera_bearing((d * math.cos(b), d * math.sin(b)), (0.0, 0.0, 0.0), self._cam_params)
            else:
                cam_b = bearing_from_bbox(p, self.config, self.controller.intrinsics)
            out[p.track_id] = (scores[p.track_id], cam_b)
        return out

    def _center_command(self, now: float, inp: StepInput, out) -> Optional[float]:
        if self.center is None or out.state is not State.LOST or not self.state_machine.search_active:
            return None
        return self.center.step(now, self._center_candidates(inp), out.events)

    def _search_command(self, now: float, out, robot_pose: RobotPose, inp: Optional[StepInput] = None) -> Optional[float]:
        """尋人模式中這一拍的角速度；不在尋人模式回 None。"""
        sm = self.state_machine
        if out.state is not State.LOST or not sm.search_active:
            return None
        if self.center is not None and inp is not None:
            was = self.center.active
            w = self._center_command(now, inp, out)
            if w is not None:
                if self.search.active:
                    self.search.pause()
                return w
            if was and self.search.active:
                self.search.resume(now)
        if not self.search.active:
            hint = self._search_dir_hint
            self.search.start(now, (1e-3 * hint) if hint else self._last_target_bearing)
            self._search_dir_hint = 0
            out.events.append(f"SEARCH start: last bearing "
                              + ("unknown" if self._last_target_bearing is None
                                 else f"{math.degrees(self._last_target_bearing):.1f} deg")
                              + f", first direction {'+' if self.search.direction > 0 else '-'}"
                              + (" (blind detour side)" if hint else ""))
        return self.search.step(now, target_visible=out.target is not None, guard=self.search_monitor.view,
                                yaw=robot_pose.yaw, odom_age_s=self._odom_age_s(), events=out.events)

    def _avoid_command(self, now: float, command: Command, target_obs) -> Command:
        """FOLLOW_AVOID：FOLLOWING 時依光達改寫 (v, ω)。scan 沒有或過期就原樣輸出（護欄照常保護）。"""
        from .swept_geom import scan_to_points  # noqa: PLC0415
        scan = self._avoid_scan_provider() if self._avoid_scan_provider is not None else None
        points = age = None
        if scan is not None:
            a_min, a_inc, ranges, rmin, rmax, age = scan
            if age <= self.avoid.scan_max_age_s:
                points = scan_to_points(ranges, a_min, a_inc, rmin, rmax, self.avoid.p.geom)
        target = None if target_obs is None else (target_obs.distance, target_obs.bearing)
        self._avoid_points = points
        self._avoid_req = (command.linear_x, command.angular_z)
        d = self.avoid.step(now, points, age, target, command.linear_x, command.angular_z)
        self.avoid_decision = d
        if d.active:
            return self.controller.override(Command(d.v, d.w))
        return command

    def _scan_points(self):
        """(車體座標光達點或 None)；scan 沒有或超過 avoid_scan_max_age_s 時 None。"""
        from .swept_geom import scan_to_points  # noqa: PLC0415
        scan = self._avoid_scan_provider() if self._avoid_scan_provider is not None else None
        if scan is None:
            return None
        a_min, a_inc, ranges, rmin, rmax, age = scan
        if age > self.avoid.scan_max_age_s:
            return None
        return scan_to_points(ranges, a_min, a_inc, rmin, rmax, self.avoid.p.geom)

    def _maybe_start_blind(self, now: float, out, robot_pose: RobotPose, target_obs, command: Command) -> Command:
        """FOLLOWING、規劃器 no_admissible、拿掉視野限制就有可行弧線 → 盲繞開始。回傳這一拍要送的指令。"""
        d = self.avoid_decision
        if (d is None or d.reason != "no_admissible" or target_obs is None or self._avoid_points is None
                or self.person_track is None or self.person_track.last() is None):
            return command
        v_req, w_req = self._avoid_req
        nofov = plan_arcs(self._avoid_points, (target_obs.distance, target_obs.bearing), v_req, w_req,
                          self.avoid.p, use_fov=False)
        if not nofov.n_admissible:
            return command
        _, px, py = self.person_track.last()
        vel = self.person_track.velocity(now, 1.0, self.config.avoid_blind_max_speed_ms)
        trail = self.person_track.trail(now, self.config.avoid_trail_s)
        ev = self._avoid_event
        if ev is not None and now - ev["t0"] > self.config.avoid_blind_event_s:
            ev = self._avoid_event = None
        side = ev["side"] if (self.config.avoid_blind_continue and ev is not None) else 0
        if side and ev.get("origin") is not None:
            (ox, oy), oyaw = ev["origin"]
            lat = -math.sin(oyaw) * (px - ox) + math.cos(oyaw) * (py - oy)
            if lat * side <= -AVOID_EVENT_SWITCH_M:
                out.events.append(f"AVOID event end: person moved to the other side ({lat:+.2f} m)")
                self._avoid_event = None
                side = 0
        self.blind.start(now, robot_pose, (px, py), vel, trail, self.config.max_linear_ms,
                         f"no_admissible in FOV, {nofov.n_admissible} arcs without FOV", **({"side": side} if side else {}))
        if self.config.avoid_blind_continue or self.config.avoid_blind_sweep or self.config.avoid_blind_update:
            self.blind_stats["continued" if side else "fresh"] += 1
        if side:
            out.events.append(f"BLIND continue: same obstacle event, side {'+' if side > 0 else '-'}")
        else:
            self._blind_origin = ((px, py), robot_pose.yaw)
        self.state_machine.begin_blind(now, "blind avoid")
        out.events.append(f"BLIND start: target ({px:.2f}, {py:.2f}) vel "
                          + ("none" if vel is None else f"({vel[0]:.2f}, {vel[1]:.2f})")
                          + f", {nofov.n_admissible} arcs without FOV")
        self._blind_start_t = now
        cmd = self.blind.step(now, robot_pose, self._avoid_points, True, out.events)
        if cmd is None:
            return command
        return self.controller.override(Command(cmd[0], cmd[1]))

    def _note_blind_side(self, now: float, search_hint: bool = False) -> None:
        """盲繞結束時記下繞行側（延續與尋人方向用）。旗標都關時不動任何狀態。"""
        cfg = self.config
        side = self.blind.side if self.blind is not None else 0
        if not side:
            return
        if cfg.avoid_blind_continue:
            if self._avoid_event is None:
                self._avoid_event = {"side": side, "t0": now, "clear_run": 0, "origin": self._blind_origin}
            else:
                self._avoid_event["clear_run"] = 0
        if cfg.avoid_blind_sweep and search_hint:
            self._search_dir_hint = side

    def _end_blind(self, now: float, outcome: str, out) -> None:
        if self.blind is not None and self.blind.active:
            self._note_blind_side(now)
            out.events.append(f"BLIND end: {outcome} after {now - self.blind.start_t:.1f}s")
            self.blind_log.append((self.blind.start_t, now, outcome))
            self.blind.reset()

    def _update_avoid_event(self, now: float, out) -> None:
        """AVOID_BLIND_CONTINUE：要求弧線連續 max(1, AVOID_COMMIT) 拍淨空＝越過，或超過 AVOID_BLIND_EVENT_S → 事件結束。"""
        ev = self._avoid_event
        if self.blind is not None and self.blind.active:
            return
        d = self.avoid_decision
        if now - ev["t0"] > self.config.avoid_blind_event_s:
            out.events.append("AVOID event end: timeout")
            self._avoid_event = None
            return
        if d is not None and d.reason == "clear":
            ev["clear_run"] += 1
            if ev["clear_run"] >= max(1, self.config.avoid_commit):
                out.events.append(f"AVOID event end: passed (requested arc clear {ev['clear_run']} frames)")
                self.blind_stats["events_passed"] += 1
                self._avoid_event = None
        elif d is not None and d.reason in ("avoid", "no_admissible"):
            ev["clear_run"] = 0

    def _blind_update_from_candidates(self, now: float, inp: StepInput, out, robot_pose: RobotPose) -> None:
        """AVOID_BLIND_UPDATE：這一拍看到的候選人（本人 track 優先，否則尋人分數 ≥ SEARCH_CENTER_MIN_SCORE 的最高分）
        → 更新盲繞推估位置。只決定往哪裡看，找回條件不變。"""
        cand = None
        tid = self.state_machine.target_id
        scores = self.state_machine.search_scores or {}
        ids = [p.track_id for p in (inp.persons or []) if p.track_id is not None]
        if tid is not None and tid in ids:
            cand = tid
        else:
            ok = [(scores[i], i) for i in ids if i in scores and scores[i] >= self.config.search_center_min_score]
            if ok:
                cand = max(ok)[1]
        if cand is None:
            return
        b = inp.bearings.get(cand) if inp.bearings else None
        d = inp.depth.get(cand) if inp.depth else None
        if b is None or d is None or not math.isfinite(d):
            return
        xy = body_to_world(robot_pose, d * math.cos(b), d * math.sin(b))
        self.blind.update_target(now, xy, out.events, robot_pose)
        self.blind_stats["updates"] += 1

    def _tierb_shadow(self, inp: StepInput, out, robot_pose: RobotPose) -> None:
        """條件 B 影子：只讀狀態機這一拍的輸出與分數（LOG_REID_DEBUG 時的全部候選，否則尋人模式分數），不寫回任何狀態。"""
        sm = self.state_machine
        following = out.state in (State.FOLLOWING, State.WAITING) and out.target is not None
        tid_follow = out.target.track_id if following else None

        def world(tid):
            b = inp.bearings.get(tid) if inp.bearings else None
            d = inp.depth.get(tid) if inp.depth else None
            if b is None or d is None or not math.isfinite(d):
                return None
            return body_to_world(robot_pose, d * math.cos(b), d * math.sin(b))

        dbg = getattr(sm, "_reid_scores", None)
        scores = dict(dbg if dbg is not None else (sm.search_scores or {}))
        cands = {p.track_id: (scores.get(p.track_id), world(p.track_id), inp.depth.get(p.track_id) if inp.depth else None)
                 for p in (inp.persons or []) if p.track_id is not None and p.track_id != tid_follow}
        tr = out.transition
        reason = (tr.reason.value if tr is not None and tr.to_state == State.LOST.value else None)
        self.tierb.update(inp.now, following, world(tid_follow) if following else None, cands, lost_reason=reason)

    def tierb_row(self) -> dict:
        return dict(self.tierb.last)

    def blind_row(self) -> dict:
        return self.blind.row()

    def step(self, inp: StepInput) -> StepResult:
        if (self.handoff is not None and self.handoff.active and inp.persons):
            inp = self._handoff_filter(inp)
        if self.search_monitor is not None:
            self._search_now = inp.now
            inp = replace(inp, search_armed=self.search_monitor.update(
                inp.now, self.guard_status, wants_forward=self._search_prev_linear > 0.0,
                **({"planner_blocked": self._planner_blocked} if self.blind is not None else {})))
        if self.config.cross_guard:
            # CROSS_GUARD：狀態機要把人的位置換成世界座標，先給它這一拍的位姿（旗標關閉時不多取這一次）
            inp = replace(inp, robot_pose=self.odometry.get_pose(inp.now))
        out = self.state_machine.step(inp)
        robot_pose = self.odometry.get_pose(inp.now)
        if self.tierb is not None:
            self._tierb_shadow(inp, out, robot_pose)
        if self.search is not None and self.search.active and not self.state_machine.search_active:
            if self.state_machine.search_found_tick:
                self.search.found()
                out.events.append(f"SEARCH found after {math.degrees(self.search.turned_rad):.0f} deg")
            else:
                self.search.reset()
        elif self.search is not None and self.search.phase == "found":
            self.search.reset()
        if self.handoff is not None:
            self._handoff_feed(inp.now, robot_pose)
        strict = self.breadcrumb_strict
        odom_ok = self._strict_odom_check(inp.now, robot_pose, out.events) if strict else True

        if out.watchdog_tripped:
            command = self.controller.halt_immediately(inp.now, robot_pose)
        elif out.state in (State.FOLLOWING, State.WAITING) and out.target is not None:
            bearing = inp.bearings.get(out.target.track_id) if inp.bearings else None
            target_obs = None
            if bearing is not None and out.distance_m is not None:
                # 相機外參啟用：距離與方位角都是地面座標（見 follow.geometry.
                # camera_point_to_body），不再由 bbox 推方位角。
                target_obs = TargetObservation(
                    x=out.distance_m * math.cos(bearing), y=out.distance_m * math.sin(bearing),
                    distance=out.distance_m, bearing=bearing, timestamp=inp.now)
            if self.search is not None and bearing is not None:
                self._last_target_bearing = bearing
            if self.handoff is not None:
                if self.handoff.active:
                    self.handoff.stop("回到畫面")
                    out.events.append("HANDOFF end reacquired")
                if out.reid is not None and out.reid.score is not None and out.reid.decision is ReidDecision.ACCEPTED:
                    self._handoff_score = out.reid.score
                if target_obs is not None:
                    b = target_obs.bearing - math.radians(self.config.handoff_bearing_offset_deg)
                    self._handoff_last = (body_to_world(robot_pose, target_obs.distance * math.cos(b), target_obs.distance * math.sin(b)),
                                          target_obs.bearing, inp.now)
            steer_kw = {}
            if self.los is not None:
                self.los_decision = None
                if target_obs is not None:
                    self.los_decision = self.los.select(inp.now, target_obs.distance, target_obs.bearing,
                                                        pose=robot_pose)
                    if self.los_decision.mode == "direct":
                        steer_kw = {"steer_to_person": True}
                    elif self.config.breadcrumb_los_v2 and self.los.scan_provider is not None:
                        steer_kw = {"heading_override": self._v2_crumb_heading}
            los_turn_only = (self.los is not None and self.los_decision is not None
                             and self.los_decision.reason == "fov_guard" and bool(self.los_decision.blocked)
                             and self.config.los_fov_blocked_no_linear)
            if self.unstick is not None:
                was_active = self.unstick_active
                if target_obs is not None:
                    self.unstick_active = self.unstick.update(inp.now, self._last_cmd[0], self._last_cmd[1], target_obs.bearing)
                if self.unstick_active and target_obs is not None:
                    steer_kw = {"steer_to_person": True}
                    los_turn_only = True
                    if target_obs.distance <= self.config.target_dist_m + self.config.unstick_near_margin_m:
                        d, b = target_obs.distance, target_obs.bearing
                        self.controller.trail.prune(lambda p: not stale_crumb(
                            world_to_body(robot_pose, *p), d, b, self.config.unstick_crumb_bearing_deg))
                if self.unstick_active != was_active:
                    out.events.append("UNSTICK enter" if self.unstick_active else "UNSTICK exit")
            if strict:
                # 只在身分已確認的幀放 crumb：FOLLOWING／WAITING（out.state 已是這一拍轉換後的
                # 狀態，進 LOST 的那一拍走不到這裡）、不在 verify 延後中、里程計可信
                push = odom_ok and not self.state_machine.verify_deferred
                command = self.controller.update(
                    inp.now, allow_linear=out.allow_linear, allow_angular=out.allow_angular,
                    target=out.target, distance_m=out.distance_m, robot_pose=robot_pose,
                    target_obs=target_obs, push_crumb=push, **steer_kw)
                if not odom_ok:
                    command = self.controller.zero_linear(command)
                diag = self.controller.last_diagnostics
                if push and diag is not None and diag.target_pose is not None:
                    self._last_confirmed_point = body_to_world(
                        robot_pose, diag.target_pose.x, diag.target_pose.y)
            else:
                command = self.controller.update(
                    inp.now,
                    allow_linear=out.allow_linear,
                    allow_angular=out.allow_angular,
                    target=out.target,
                    distance_m=out.distance_m,
                    robot_pose=robot_pose,
                    target_obs=target_obs,
                    **steer_kw,
                )
            if los_turn_only:
                command = self.controller.zero_linear(command)
            if self.avoid is not None:
                self.avoid_decision = None
                self._avoid_points = None
                if out.state is State.FOLLOWING:
                    command = self._avoid_command(inp.now, command, target_obs)
            if self.blind is not None:
                if self.blind.active:
                    self._end_blind(inp.now, "reacquired", out)
                if target_obs is not None:
                    self.person_track.add(inp.now, *body_to_world(robot_pose, target_obs.x, target_obs.y))
                if out.state is State.FOLLOWING:
                    command = self._maybe_start_blind(inp.now, out, robot_pose, target_obs, command)
                if self._avoid_event is not None:
                    self._update_avoid_event(inp.now, out)
            if self.center is not None:
                self.center.reset()
        elif out.state in (State.IDLE, State.LOST, State.ENROLLING):
            blind_cmd = None
            if self.blind is not None and self.blind.active:
                if out.state is not State.LOST:
                    self._end_blind(inp.now, f"state {out.state.value}", out)
                else:
                    if out.target is None or self.blind.phase != "drive":
                        self.state_machine.allow_reacquire()
                    if self.config.avoid_blind_update:
                        self._blind_update_from_candidates(inp.now, inp, out, robot_pose)
                    phase_before = self.blind.phase
                    side_before = self.blind.side
                    blind_cmd = self.blind.step(inp.now, robot_pose, self._scan_points(), out.target is not None,
                                                out.events)
                    if self.blind.phase == "sweep" and phase_before != "sweep":
                        self.blind_stats["sweeps"] += 1
                    if blind_cmd is None:
                        self.blind_log.append((self.blind.start_t if self.blind.start_t is not None
                                               else self._blind_start_t, inp.now, "not found"))
                        self.state_machine.allow_reacquire()
                        if side_before and (self.config.avoid_blind_sweep or self.config.avoid_blind_continue):
                            self.blind.side = side_before
                            self._note_blind_side(inp.now, search_hint=True)
                            self.blind.side = 0
                    elif self.blind.phase in ("turn_back", "dwell", "sweep") and phase_before == self.blind.phase:
                        cw = self._center_command(inp.now, inp, out)
                        if cw is not None:
                            blind_cmd = (0.0, cw)
            if out.state is not State.LOST and self.center is not None:
                self.center.reset()
            if self.avoid is not None:
                self.avoid_decision = None
            if self.los is not None:
                self.los_decision = None
            if self.unstick is not None:
                self.unstick.reset()
                self.unstick_active = False
            # Safety stop, not a comfort stop: do not let the acceleration limiter
            # keep the robot rolling toward someone we can no longer identify.
            # Physical deceleration is the base controller's job.
            # breadcrumb_strict：LOST 時保留已確認的 crumb（不新增），找回後沿用。
            continued = None
            if out.state is State.LOST and self.lost_continue_enabled:
                # ⚠️ 只有 TARGET_LOST 且 guard 狀態新鮮時才沿已確認路徑續行，其餘立即停車
                if out.transition is not None and out.transition.to_state == State.LOST.value:
                    self._continuer.begin(inp.now, robot_pose, self.controller.trail.points,
                                          self._last_confirmed_point, out.transition.reason.value,
                                          self.guard_status, odom_ok, out.events)
                if self._continuer.active:
                    continued = self._continuer.step(inp.now, robot_pose, self.guard_status, odom_ok,
                                                     out.events)
            if not (strict and out.state is State.LOST):
                self.controller.trail.clear()
                self._last_confirmed_point = None
            if self.handoff is not None:
                if out.state is State.LOST:
                    self._handoff_begin(inp.now, out)
                elif self.handoff.active:
                    self.handoff.stop("逾時回待機")
                if out.state is State.LOST and self.handoff.active:
                    lin, ang = self._handoff_command(inp.now, robot_pose, odom_ok)
                    continued = (lin, ang, self.config.handoff_max_linear_ms)
                    self.handoff_driving = True
            if blind_cmd is not None and continued is None:
                continued = (blind_cmd[0], blind_cmd[1], None)
            if (self.search is not None and continued is None
                    and not (self.config.cross_guard and self.state_machine.cross_guard_active)):
                omega = self._search_command(inp.now, out, robot_pose, inp)
                if omega:                               # 0 或 None：照原本 LOST 立即停車
                    continued = (0.0, omega, 0.0)       # 尋人只原地轉，線速度固定 0
            if self.config.cross_guard and self.state_machine.cross_guard_active:
                continued = None                        # CROSS_GUARD 保護期：車停（不續行、不尋人轉向）
            if continued is not None:
                command = self.controller.drive(inp.now, continued[0], continued[1], robot_pose,
                                                linear_cap=continued[2])
            else:
                command = self.controller.halt_immediately(inp.now, robot_pose)
        else:
            command = self.controller.stop(inp.now, robot_pose)

        if self.unstick is not None:
            self._last_cmd = (command.linear_x, command.angular_z)
        if self.search_monitor is not None:
            self._search_prev_linear = command.linear_x
        if self.blind is not None:
            d_ = self.avoid_decision
            self._planner_blocked = bool(d_ is not None and d_.reason == "no_admissible" and self._avoid_req[0] > 0.0)

        if out.state is not State.LOST and self._continuer.mode != "idle":
            self._continuer.reset()

        # Closes the loop for a simulated odometry source: the *next* tick's
        # get_pose() should reflect the command just issued. Real backends
        # (wheel encoders, VIO) have no such method -- they report the
        # world's actual motion instead of a caller's intention -- so this is
        # a no-op for everything except SimulatedOdometryProvider.
        integrator = getattr(self.odometry, "integrate", None)
        if callable(integrator):
            integrator(inp.now, command.linear_x, command.angular_z)

        diagnostics = StepDiagnostics(
            timestamp=inp.now,
            state=out.state.value,
            target_id=out.target_id,
            candidate_count=out.target_diag.candidate_count if out.target_diag is not None else 0,
            distance_m=out.distance_m,
            linear_cmd=command.linear_x,
            angular_cmd=command.angular_z,
            watchdog_tripped=out.watchdog_tripped,
            events=list(out.events),
            transition=out.transition,
            target=out.target_diag,
            reid=out.reid,
            depth=self._depth_diagnostics(out.target_id, out.distance_m),
            guards=out.guards,
            control=self.controller.last_diagnostics,
        )
        self.recorder.record(diagnostics)

        return StepResult(
            state=out.state,
            target_id=out.target_id,
            target=out.target,
            distance_m=out.distance_m,
            command=command,
            watchdog_tripped=out.watchdog_tripped,
            events=out.events,
            diagnostics=diagnostics,
        )

    def _depth_diagnostics(
        self, target_id: Optional[int], distance_m: Optional[float]
    ) -> Optional[DepthDiagnostics]:
        """Quality metrics for the target's distance, when the depth provider
        exposes them (RealSenseDepth does; FakeDepth does not -- see
        DepthDiagnostics)."""
        if target_id is None:
            return None
        getter = getattr(self.depth, "last_measurement", None)
        if callable(getter):
            m = getter(target_id)
            if m is not None:
                stddev = None if math.isnan(m.depth_stddev) else m.depth_stddev
                return DepthDiagnostics(
                    track_id=target_id,
                    raw_distance_m=m.raw_m,
                    filtered_distance_m=m.distance_m,
                    depth_stddev=stddev,
                    valid_pixel_count=m.valid_pixel_count,
                    valid_ratio=m.valid_ratio,
                    roi_type=m.source.upper() if m.source != "none" else None,
                    measurement_valid=m.valid,
                    reason=classify_depth_reason(m.reason),
                )
        if distance_m is None:
            return None
        # Provider gives only a bare float (FakeDepth): report what's knowable.
        return DepthDiagnostics(
            track_id=target_id,
            raw_distance_m=None,
            filtered_distance_m=distance_m,
            depth_stddev=None,
            valid_pixel_count=None,
            valid_ratio=None,
            roi_type=None,
            measurement_valid=True,
            reason=DepthQualityReason.UNKNOWN,
        )

    def step_frame(self, now: float, frame: np.ndarray) -> StepResult:
        """Live path: run perception on a frame, then the usual step."""
        if self.perception is None:
            raise RuntimeError("no Perception configured")
        persons = self.perception.process(frame)
        depths = self.depth.distances(persons, now) if self.depth is not None else {}
        return self.step(StepInput(now=now, persons=persons, depth=depths, frame=frame))

    def close(self) -> None:
        """Flush and close any diagnostics export file. Safe to call always."""
        self.recorder.close()


# ---------------------------------------------------------------------------
# Demo scenario: appear -> bind -> follow -> vanish -> LOST -> reacquire ->
# follow -> vanish -> LOST timeout -> IDLE
# ---------------------------------------------------------------------------

def _person(track_id: int, cx: float, height: float, gesture: bool, config: Config) -> Person:
    half_w = height * 0.22
    top = config.frame_height / 2.0 - height / 2.0
    bbox = (cx - half_w, top, cx + half_w, top + height)
    kp = np.zeros((17, 3), dtype=np.float32)
    shoulder_y = top + height * 0.22
    kp[5] = (cx - half_w * 0.6, shoulder_y, 0.9)
    kp[6] = (cx + half_w * 0.6, shoulder_y, 0.9)
    wrist_y = shoulder_y - height * 0.1 if gesture else shoulder_y + height * 0.35
    kp[9] = (cx - half_w * 0.8, wrist_y, 0.9)
    kp[10] = (cx + half_w * 0.8, wrist_y, 0.9)
    kp[11] = (cx - half_w * 0.5, top + height * 0.55, 0.9)
    kp[12] = (cx + half_w * 0.5, top + height * 0.55, 0.9)
    return Person(track_id=track_id, bbox=bbox, conf=0.9, keypoints=kp)


class ScriptedScorer:
    """Stand-in for OSNet in the demo: similarity is a property of the track id."""

    def __init__(self, same_ids: Sequence[int], same_score=0.92, other_score=0.41):
        self.same_ids = set(same_ids)
        self.same_score = same_score
        self.other_score = other_score
        self._count = 0

    @property
    def sample_count(self) -> int:
        return self._count

    def reset(self) -> None:
        self._count = 0

    def enroll(self, frame, person, *, source: str = "auto") -> bool:
        self._count += 1
        return True

    def score(self, frame, person):
        if self._count == 0:
            return None
        return self.same_score if person.track_id in self.same_ids else self.other_score


def build_demo(config: Optional[Config] = None):
    """Returns (pipeline, list of StepInput) for a 200-step scripted run."""
    config = config or load_config()
    dt = 0.1
    steps = 200
    frame = np.zeros((config.frame_height, config.frame_width, 3), dtype=np.uint8)

    # Distance profile. Rates stay well under MAX_HUMAN_SPEED_MS so the physics
    # guard does not (correctly) veto the approach as implausible.
    depth = FakeDepth(
        keyframes=[(0.0, 2.5), (4.5, 2.2), (5.5, 0.70), (6.2, 0.70), (7.0, 1.8), (20.0, 2.2)]
    )

    inputs: list[StepInput] = []
    for i in range(steps):
        now = i * dt
        persons: Optional[list[Person]] = []

        if i < 5:
            persons = []                                      # empty scene
        elif i < 20:
            persons = [_person(1, 640, 420, gesture=True, config=config)]    # gesture -> bind
        elif i < 40:
            cx = 640 + 60 * math.sin((i - 20) * 0.08)
            persons = [_person(1, cx, 420, gesture=False, config=config)]    # following
        elif i < 47:
            # 0.7s perception stall: longer than WATCHDOG_MS, so the watchdog
            # fires while the binding is deliberately preserved.
            persons = None
        elif i < 70:
            cx = 640 + 60 * math.sin((i - 20) * 0.08)
            persons = [_person(1, cx, 420, gesture=False, config=config)]    # close approach
        elif i < 85:
            persons = []                                      # vanishes -> LOST
        elif i < 95:
            persons = [_person(1, 700, 430, gesture=False, config=config)]   # reacquire
        else:
            persons = []                                      # gone -> timeout -> IDLE

        depths = depth.distances(persons or [], now)
        inputs.append(StepInput(now=now, persons=persons, depth=depths, frame=frame))

    pipeline = FollowPipeline(config=config, scorer=ScriptedScorer(same_ids=[1]), depth=depth)
    return pipeline, inputs


def run_demo() -> int:
    config = load_config()
    pipeline, inputs = build_demo(config)
    print(f"{'step':>4} {'t':>6} {'state':<10} {'id':>3} {'dist':>6} {'lin':>6} {'ang':>7}  events")
    last_state = None
    for i, inp in enumerate(inputs):
        result = pipeline.step(inp)
        changed = result.state != last_state
        if changed or result.events or i % 20 == 0:
            dist = f"{result.distance_m:.2f}" if result.distance_m is not None else "  -  "
            tid = str(result.target_id) if result.target_id is not None else "-"
            marker = "*" if changed else " "
            print(
                f"{i:>4} {inp.now:>6.1f} {result.state.value:<10} {tid:>3} {dist:>6} "
                f"{result.command.linear_x:>6.3f} {result.command.angular_z:>7.3f} {marker} "
                + "; ".join(result.events)
            )
        last_state = result.state
    pipeline.close()
    return 0


# ---------------------------------------------------------------------------
# Odometry demo: shows the breadcrumb-drift fix directly. A target is
# observed once; the robot then rotates in place with no new sighting. The
# pre-odometry controller would have kept steering at the stale body-frame
# offset (heading error stuck near 0, as if the target were still dead
# ahead); the odometry-aware one re-derives the bearing from the robot's
# live pose and correctly reports the target off to the side.
# ---------------------------------------------------------------------------

def run_odometry_demo() -> int:
    config = load_config()
    controller = FollowController(config)

    origin = RobotPose(0.0, 0.0, 0.0, 0.0)
    person = _person(1, config.frame_width / 2, 420, gesture=False, config=config)
    controller.update(0.0, True, True, target=person, distance_m=2.0, robot_pose=origin)
    diag = controller.last_diagnostics
    print(
        f"t=0.0  observed target dead ahead at 2.00 m  "
        f"heading_error={diag.heading_error_rad:+.3f} rad  robot={diag.robot_pose}"
    )

    # Robot rotates 90 degrees left in place (e.g. commanded, or a
    # disturbance); no new sighting arrives this tick.
    turned = RobotPose(0.0, 0.0, math.pi / 2, 1.0)
    controller.update(1.0, True, True, robot_pose=turned)
    diag = controller.last_diagnostics
    print(
        f"t=1.0  robot turned 90 deg left, no new sighting  "
        f"heading_error={diag.heading_error_rad:+.3f} rad  robot={diag.robot_pose}"
    )
    print(
        "       (a frame-naive controller would report ~+0.000 rad here -- "
        "still 'dead ahead' -- because it never re-derives bearing from the "
        "robot's current heading; expected here is close to -1.571 rad, "
        "since a target that was ahead is now to the robot's right)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="follow pipeline (Wave A, offline)")
    parser.add_argument("--demo", action="store_true", help="run the scripted simulation")
    parser.add_argument(
        "--demo-odometry",
        action="store_true",
        help="show the breadcrumb re-projection fix under a robot rotation",
    )
    args = parser.parse_args()
    if args.demo:
        return run_demo()
    if args.demo_odometry:
        return run_odometry_demo()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
