"""Follow state machine: IDLE / ENROLLING / FOLLOWING / WAITING / LOST.

Design decisions taken where the spec left room (all revisited in the report):

1. Watchdog does not change state. A stalled perception tick forces a zero
   command but keeps the target binding, so a dropped frame cannot destroy a
   good follow. Only real evidence (absence, guard, failed verify) moves state.
2. WAITING uses hysteresis: enter below wait_enter_dist_m, leave only above
   wait_exit_dist_m. Without it a target hovering at the boundary oscillates
   every tick.
3. WAITING keeps verifying and can drop to LOST. Standing close is exactly when
   an ID swap is most costly.
4. LOST commands zero motion by default: moving while unsure who is in front of
   the robot is the wrong risk to take. The exceptions are opt-in and bounded --
   obstacle search (FOLLOW_SEARCH, rotates in place) and blind avoidance
   (FOLLOW_AVOID_BLIND, drives a few seconds at the normal speed cap); both keep
   the binding and are commanded by the pipeline, not here. LOST_CONTINUE_TRAIL
   and LIDAR_HANDOFF also drive in LOST but are off and not deployed.
5. LOST -> IDLE on timeout clears the gallery. IDLE means unbound; keeping a
   stale gallery would let a later stranger reacquire against it.
6. Verification that cannot be computed (no frame, degenerate crop) is skipped
   without resetting the interval timer, so it retries on the next tick rather
   than counting as a failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import math

import numpy as np

from .config import Config
from .diagnostics import (
    GuardDiagnostics,
    ReidDecision,
    ReidDiagnostics,
    ReidReasonCode,
    TargetDiagnostics,
    TransitionDiagnostics,
    TransitionReason,
)
from .geometry import body_to_world
from .guards import PhysicsGuard
from .reacq_guard import CrossGuard, CrossGuardParams, GestureWindow, ScoreEvidence, is_duplicate
from .reid import bbox_touches_top, verify_defer_reason
from .types import L_SHOULDER, L_WRIST, R_SHOULDER, R_WRIST, Person, State, StepInput


@dataclass
class StateOutput:
    state: State
    target_id: Optional[int]
    target: Optional[Person]
    distance_m: Optional[float]
    watchdog_tripped: bool
    allow_linear: bool
    allow_angular: bool
    events: list[str] = field(default_factory=list)
    # Populated additively for observability; nothing here feeds back into a
    # decision. See follow.diagnostics for field meaning.
    transition: Optional[TransitionDiagnostics] = None
    target_diag: Optional[TargetDiagnostics] = None
    reid: Optional[ReidDiagnostics] = None
    guards: list[GuardDiagnostics] = field(default_factory=list)


REID_DEBUG_FIELDS = ("reid_dbg_n", "reid_top1", "reid_top1_track", "reid_top2", "reid_top2_track", "reid_margin_ok")


def wrist_above_shoulder(person: Person, min_conf: float) -> bool:
    """Binding gesture: either wrist raised above the shoulder on that side.

    Image coordinates, so 'above' means a smaller y. Both keypoints involved
    must clear min_conf or the pair is ignored -- a low-confidence wrist floating
    near the head is the classic false positive here.
    """
    kp = person.keypoints
    if kp is None or len(kp) <= max(R_WRIST, R_SHOULDER):
        return False
    kp = np.asarray(kp)
    if kp.ndim != 2 or kp.shape[1] < 3:
        return False
    for wrist_idx, shoulder_idx in ((L_WRIST, L_SHOULDER), (R_WRIST, R_SHOULDER)):
        wx, wy, wc = kp[wrist_idx][:3]
        sx, sy, sc = kp[shoulder_idx][:3]
        if wc >= min_conf and sc >= min_conf and wy < sy:
            return True
    return False


# COCO-17 indices only the R2 gesture needs (shoulders/wrists come from types).
NOSE, L_EYE, R_EYE = 0, 1, 2
L_ELBOW, R_ELBOW = 7, 8


def wrist_above_nose_elbow_up(person: Person, min_conf: float) -> bool:
    """Binding gesture R2: on either side, the wrist is above the head reference
    and the elbow on that side is above its shoulder.

    Head reference is the nose; when the nose is below min_conf, the higher of
    the eyes that clear min_conf. No usable head point -> False. Every keypoint
    involved must clear min_conf. Same definition as analysis_g13 eval_rules.py
    (r1_sides/r2_sides). A phone held up to the face or ear keeps the elbow low,
    which is what this rule relies on.
    """
    kp = person.keypoints
    if kp is None or len(kp) <= max(R_WRIST, R_SHOULDER, R_ELBOW):
        return False
    kp = np.asarray(kp)
    if kp.ndim != 2 or kp.shape[1] < 3:
        return False
    if kp[NOSE][2] >= min_conf:
        head_y = kp[NOSE][1]
    else:
        eyes = [kp[i][1] for i in (L_EYE, R_EYE) if kp[i][2] >= min_conf]
        if not eyes:
            return False
        head_y = min(eyes)
    for wrist_idx, elbow_idx, shoulder_idx in (
        (L_WRIST, L_ELBOW, L_SHOULDER),
        (R_WRIST, R_ELBOW, R_SHOULDER),
    ):
        wx, wy, wc = kp[wrist_idx][:3]
        ex, ey, ec = kp[elbow_idx][:3]
        sx, sy, sc = kp[shoulder_idx][:3]
        if (wc >= min_conf and wy < head_y
                and ec >= min_conf and sc >= min_conf and ey < sy):
            return True
    return False


def enroll_orientation(person: Person, min_conf: float) -> str:
    """建檔期用的朝向：front / side / back。

    正面 = 鼻子與雙眼信心都 >= min_conf；背面 = 三點都 < min_conf 而且兩肩都
    >= min_conf；其他（含沒有關鍵點）算側面。reid.orientation() 的定義不同
    （nose > 0.5 就算正面、nose < 0.3 才算背面），所以不共用。
    """
    kp = person.keypoints
    if kp is None or len(kp) <= max(R_SHOULDER, R_EYE):
        return "side"
    kp = np.asarray(kp)
    if kp.ndim != 2 or kp.shape[1] < 3:
        return "side"
    face = [kp[i][2] for i in (NOSE, L_EYE, R_EYE)]
    if all(c >= min_conf for c in face):
        return "front"
    if all(c < min_conf for c in face) and kp[L_SHOULDER][2] >= min_conf and kp[R_SHOULDER][2] >= min_conf:
        return "back"
    return "side"


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class FollowStateMachine:
    def __init__(self, config: Config, scorer=None, guard: Optional[PhysicsGuard] = None):
        self.config = config
        self.scorer = scorer
        self.guard = guard if guard is not None else PhysicsGuard(config)

        self.state = State.IDLE
        self.target_id: Optional[int] = None
        self._gesture_streak: dict[int, int] = {}
        # bind_rule == "r3"：每個 track 目前這一段 R2 連續成立的起始時間。
        self._gesture_since: dict[int, float] = {}
        self._last_perception_t: Optional[float] = None
        self._last_verify_t: Optional[float] = None
        # 規則 Q：第一次因為畫面品質延後 verify 的時間；沒有在延後時是 None。
        self._verify_deferred_since: Optional[float] = None
        # 上一次 _maybe_verify 回 False 的原因，給 step() 決定 transition 用。
        self._verify_failure_reason: TransitionReason = TransitionReason.VERIFY_FAILED
        self._lost_since: Optional[float] = None
        # 建檔期（ENROLLING）的狀態；只在 enroll_phase 開啟時使用。
        self._enroll_started: Optional[float] = None
        self._enroll_last_sample: Optional[float] = None
        self._enroll_last_seen: Optional[float] = None
        self._enroll_counts: dict[str, int] = {"front": 0, "side": 0, "back": 0}
        self._enroll_skipped: int = 0
        # Target lifecycle, for TargetDiagnostics. See _reset_binding for when
        # these clear and the bottom of step() for when they advance.
        self._tracking_age_frames: int = 0
        self._frames_since_last_seen: int = 0
        self._last_valid_distance: Optional[float] = None
        # REACQUIRE_AMBIGUITY：這一段 LOST 裡連續模糊的起始時間；不模糊時是 None。
        self._ambiguous_since: Optional[float] = None
        # release() 在兩拍之間呼叫時產生的事件與轉換，併進下一拍的輸出（沒呼叫過時永遠是空的）。
        self._pending_events: list[str] = []
        self._pending_transition: Optional[TransitionDiagnostics] = None
        # FOLLOW_SEARCH／CLOSE_TRUNC_TOLERANT／REACQ_SAME_TRACK_THRESH（皆預設關閉）。
        # 關閉時這些欄位永遠維持初始值，不影響任何決策。
        self._search_armed_tick = False      # 這一拍 pipeline 給的 armed（只在 follow_search 時為真）
        self._search_active = False          # 尋人模式中（對外 state 仍是 LOST）
        self._search_since: Optional[float] = None
        self.search_found_tick = False       # 這一拍從尋人模式找回
        self._seen_streak: dict[int, int] = {}   # track_id -> 連續被看到的處理幀數
        self._tick_seen_ids: set = set()
        self._lost_track_continuous = False  # 原 track 從遺失前到現在每一拍都看得到
        self._defer_track_id: Optional[int] = None
        self._close_trunc_holding = False
        # LOG_REID_DEBUG（預設關閉）：這一拍算過的 {track_id: 分數}；關閉時永遠是 None
        self._reid_scores: Optional[dict] = None
        # FOLLOW_AVOID_BLIND（預設關閉）：盲繞 drive 階段、人還沒離開畫面前不做找回判斷
        self._blind_hold_reacq = False
        # 尋人模式這一拍算過分數的候選 {track_id: 分數}（SEARCH_CENTER 用來決定置中誰；不影響找回判斷）
        self.search_scores: dict = {}
        # 找回與綁定修正 F1／F2／F3（follow/reacq_guard.py，皆預設關閉；關閉時這些物件是 None、不參與任何決策）
        self._evidence: Optional[ScoreEvidence] = (
            ScoreEvidence(config.reacq_evidence_mode, config.reacq_evidence_k) if config.reacq_evidence else None)
        self._cross: Optional[CrossGuard] = (
            CrossGuard(CrossGuardParams.from_config(config)) if config.cross_guard else None)
        self._gesture_win: Optional[GestureWindow] = (
            GestureWindow(config.bind_window_s, config.bind_hold_s, config.bind_max_gap_s)
            if (config.bind_tolerant and config.bind_rule == "r3") else None)
        # F4 COVISIBLE_EXCLUDE：跟隨中和本人同時可見（非重複框）的 track；旗標關閉時永遠是空的、沒有人讀
        self._known_others: set = set()
        # F4 修補 COVISIBLE_RESET_ON_VERIFY_FAIL：上一次確認身分（核對通過／綁定／找回）之後才加入 _known_others 的 track；
        # 旗標關閉時永遠是空的、沒有人讀
        self._others_pending: set = set()
        self._excluded_noted: set = set()    # 這一段 LOST 已經寫過事件的被排除 track（避免每拍重複）
        self._dup_params = CrossGuardParams.from_config(config)
        self._cross_allowed = None           # 這一拍 CROSS_GUARD 只准找回的 track（None＝不限制）
        self._cross_blocked = False          # 這一拍 CROSS_GUARD 要求不找回、車停

    @property
    def verify_deferred(self) -> bool:
        """目前是否在規則 Q 的延後核對中（唯讀，給 pipeline 的 breadcrumb_strict 判斷用）。"""
        return self._verify_deferred_since is not None

    @property
    def cross_guard_active(self) -> bool:
        """CROSS_GUARD 保護期中、這一拍不找回（唯讀；pipeline 用它讓車停著）。旗標關閉時永遠是 False。"""
        return self._cross_blocked

    @property
    def search_active(self) -> bool:
        """尋人模式中（FOLLOW_SEARCH，唯讀）。"""
        return self._search_active

    def search_remaining_s(self, now: float) -> Optional[float]:
        if not self._search_active or self._search_since is None:
            return None
        return max(0.0, self.config.search_timeout_s - (now - self._search_since))

    def _note_score(self, track_id, score) -> None:
        if self._reid_scores is not None and score is not None and track_id is not None:
            self._reid_scores[track_id] = float(score)

    def reid_debug_row(self) -> dict:
        """LOG_REID_DEBUG 的 per_frame 欄位：這一拍算過分數的候選數、最高與次高（分數、track_id）、
        次佳差距（最高 − 次高 ≥ reacquire_ambiguity_margin，只有一個候選視為成立）。沒算任何分數時全部空白。"""
        sc = self._reid_scores or {}
        if not sc:
            return {k: "" for k in REID_DEBUG_FIELDS}
        ranked = sorted(sc.items(), key=lambda kv: kv[1], reverse=True)
        (t1, s1) = ranked[0]
        t2, s2 = ranked[1] if len(ranked) > 1 else ("", None)
        ok = s2 is None or s1 - s2 >= self.config.reacquire_ambiguity_margin
        return {"reid_dbg_n": len(ranked), "reid_top1": f"{s1:.6f}", "reid_top1_track": t1,
                "reid_top2": "" if s2 is None else f"{s2:.6f}", "reid_top2_track": t2,
                "reid_margin_ok": int(ok)}

    # -- helpers ---------------------------------------------------------
    def _reset_binding(self) -> None:
        self.target_id = None
        self._last_verify_t = None
        self._verify_deferred_since = None
        self._lost_since = None
        self._clear_enrollment()
        self._gesture_streak.clear()
        self._gesture_since.clear()
        self._tracking_age_frames = 0
        self._frames_since_last_seen = 0
        self._last_valid_distance = None
        self._ambiguous_since = None
        self._search_active = False
        self._search_since = None
        self._lost_track_continuous = False
        self._defer_track_id = None
        self._close_trunc_holding = False
        self._blind_hold_reacq = False
        if self._evidence is not None:
            self._evidence.reset()
        if self._cross is not None:
            self._cross.clear()
        self._cross_allowed = None
        self._cross_blocked = False
        if self._gesture_win is not None:
            self._gesture_win.clear()
        self._known_others.clear()
        self._others_pending.clear()
        self._excluded_noted.clear()
        if self.scorer is not None:
            self.scorer.reset()
        self.guard.reset()

    def _clear_enrollment(self) -> None:
        self._enroll_started = None
        self._enroll_last_sample = None
        self._enroll_last_seen = None
        self._enroll_counts = {"front": 0, "side": 0, "back": 0}
        self._enroll_skipped = 0

    def _enroll_summary(self) -> str:
        c = self._enroll_counts
        return (f"front={c['front']} side={c['side']} back={c['back']} "
                f"skipped={self._enroll_skipped}")

    def _abort_enrollment(self, now: float, out: StateOutput, reason: str) -> None:
        """放棄建檔：清空 gallery 與綁定，回 IDLE。寧可重來，也不收可能是別人的樣本。"""
        summary = self._enroll_summary()
        self._reset_binding()
        self.state = State.IDLE
        out.events.append(f"ENROLL_ABORT {reason} ({summary})")
        out.transition = TransitionDiagnostics(
            t=now, from_state=State.ENROLLING.value, to_state=State.IDLE.value,
            reason=TransitionReason.ENROLL_ABORT, detail=reason,
        )

    def _step_enrolling(self, inp: StepInput, persons, verdicts, now: float,
                        out: StateOutput) -> None:
        """建檔期一拍。不做 verify、不做 reacquire、不讀手勢；指令由 pipeline 設為零。

        放棄的判斷先於取樣與完成：目標連續 > enroll_max_gap_s 不在畫面、別人的
        bbox 和目標 IoU > enroll_abort_iou、guard 判定可疑。完成（DONE／INCOMPLETE）
        只在看得到目標的那一拍判斷；看不到的時候交給消失的判斷處理。
        """
        cfg = self.config
        target = self._find_target(persons)
        if target is None:
            if now - self._enroll_last_seen > cfg.enroll_max_gap_s:
                self._abort_enrollment(now, out, "target_missing")
            return
        self._enroll_last_seen = now
        for p in persons:
            if p is target:
                continue
            if bbox_iou(p.bbox, target.bbox) > cfg.enroll_abort_iou:
                self._abort_enrollment(now, out, "overlap")
                return
        verdict = verdicts.get(target.track_id)
        if verdict is not None and verdict.suspicious:
            self._abort_enrollment(now, out, "guard")
            return

        if now - self._enroll_last_sample >= cfg.enroll_sample_interval_s:
            # 不論收或跳過，都等下一個間隔再試，避免每一拍都嘗試。
            self._enroll_last_sample = now
            reason = verify_defer_reason(target)
            if reason is None and self.scorer is not None:
                if inp.frame is None or not self.scorer.enroll(inp.frame, target, source="enroll"):
                    reason = "no_crop"
            if reason is not None:
                self._enroll_skipped += 1
                out.events.append(f"ENROLL_SKIP {reason} track {target.track_id}")
            else:
                orient = enroll_orientation(target, cfg.bind_keypoint_conf)
                self._enroll_counts[orient] += 1
                out.events.append(f"ENROLL_SAMPLE {orient} track {target.track_id}")

        elapsed = now - self._enroll_started
        c = self._enroll_counts
        complete = c["front"] >= cfg.enroll_min_front and c["back"] >= cfg.enroll_min_back
        if elapsed >= cfg.enroll_min_s and complete:
            code, tag = TransitionReason.ENROLL_DONE, "ENROLL_DONE"
        elif elapsed >= cfg.enroll_max_s:
            code, tag = TransitionReason.ENROLL_INCOMPLETE, "ENROLL_INCOMPLETE"
        else:
            return
        summary = self._enroll_summary()
        self.state = State.FOLLOWING
        # 第一次 verify 在 verify_interval_s 之後。
        self._last_verify_t = now
        self._verify_deferred_since = None
        self._clear_enrollment()
        out.events.append(f"{tag} {summary}")
        out.transition = TransitionDiagnostics(
            t=now, from_state=State.ENROLLING.value, to_state=State.FOLLOWING.value,
            reason=code, detail=summary,
        )

    def _gesture_ready(self, track_id: int, now: float) -> bool:
        if self.config.bind_rule == "r0":
            return self._gesture_streak.get(track_id, 0) >= self.config.bind_frames
        if self._gesture_win is not None:
            return self._gesture_win.ready(track_id, now)
        since = self._gesture_since.get(track_id)
        return since is not None and now - since >= self.config.bind_hold_s

    def _pick_gesture_candidate(
        self, persons: Sequence[Person], depth: dict[int, float], now: float
    ) -> Optional[Person]:
        """Nearest gesturing person wins; without depth, the largest bbox does."""
        ready = [
            p
            for p in persons
            if p.track_id is not None
            and self._gesture_ready(p.track_id, now)
        ]
        if not ready:
            return None
        with_depth = [p for p in ready if p.track_id in depth]
        if with_depth:
            return min(with_depth, key=lambda p: depth[p.track_id])
        return max(ready, key=lambda p: p.area)

    def _covisible_skip(self, track_id, score, out: StateOutput) -> bool:
        """COVISIBLE_EXCLUDE：這個 track 跟隨中曾和本人同時可見 → 找回時跳過（每段 LOST 每個 track 只寫一次事件）。"""
        if track_id not in self._known_others:
            return False
        if track_id not in self._excluded_noted:
            self._excluded_noted.add(track_id)
            out.events.append(f"COVISIBLE_EXCLUDE skip track {track_id} (seen together with target; "
                              f"score {score:.3f})")
        return True

    def _covisible_reset(self, out: StateOutput) -> None:
        """COVISIBLE_RESET_ON_VERIFY_FAIL：核對失敗 → 上一次確認身分之後才記下的「非本人」不可信，從排除名單移除。"""
        if not self._others_pending:
            return
        removed = sorted(self._others_pending & self._known_others, key=str)
        self._known_others -= self._others_pending
        self._others_pending.clear()
        if removed:
            out.events.append("COVISIBLE_RESET un-exclude track " + ",".join(str(t) for t in removed)
                              + " (recorded after last identity check; verify failed)")

    def _cross_inputs(self, inp: StepInput, persons: Sequence[Person]):
        """CROSS_GUARD 用：這一拍每個有編號的人的框、距離、世界座標（沒有方位、距離或車體位姿就沒有世界座標）。"""
        boxes, world = {}, {}
        pose = inp.robot_pose
        for p in persons:
            if p.track_id is None:
                continue
            boxes[p.track_id] = p.bbox
            b = inp.bearings.get(p.track_id) if inp.bearings else None
            d = inp.depth.get(p.track_id)
            if pose is not None and b is not None and d is not None and math.isfinite(d):
                world[p.track_id] = body_to_world(pose, d * math.cos(b), d * math.sin(b))
        return boxes, inp.depth, world

    def _find_target(self, persons: Sequence[Person]) -> Optional[Person]:
        if self.target_id is None:
            return None
        for p in persons:
            if p.track_id == self.target_id:
                return p
        return None

    def _enter_lost(
        self, now: float, out: StateOutput, reason: str, code: TransitionReason
    ) -> None:
        from_state = self.state
        self.state = State.LOST
        self._lost_since = now
        self._last_verify_t = None
        self._verify_deferred_since = None
        self._ambiguous_since = None
        self._close_trunc_holding = False
        out.events.append(f"-> LOST ({reason})")
        self._excluded_noted.clear()
        if self._evidence is not None:
            self._evidence.reset()
        self._cross_allowed = None
        self._cross_blocked = False
        if self._cross is not None:
            if self._cross.on_lost(now, code.value):
                self._cross_blocked = True
            out.events.extend(self._cross.events)
        out.transition = TransitionDiagnostics(
            t=now, from_state=from_state.value, to_state=State.LOST.value,
            reason=code, detail=reason,
        )
        if self.config.reacq_same_track_thresh is not None:
            # 原 track 這一拍還看得到、而且不是物理檢查判可疑才進 LOST，才算「連續可見」的起點
            self._lost_track_continuous = (self.target_id in self._tick_seen_ids
                                           and code is not TransitionReason.GUARD_SUSPICIOUS)
        if self._search_armed_tick:
            self._search_active = True
            self._search_since = now
            out.events.append(f"SEARCH enter (obstacle event; timeout {self.config.search_timeout_s:.0f}s, "
                              "binding and gallery kept)")

    def _enter_idle(self, now: float, out: StateOutput, reason: str,
                    code: TransitionReason = TransitionReason.LOST_TIMEOUT) -> None:
        from_state = self.state
        self.state = State.IDLE
        self._reset_binding()
        out.events.append(f"-> IDLE ({reason})")
        out.transition = TransitionDiagnostics(
            t=now, from_state=from_state.value, to_state=State.IDLE.value,
            reason=code, detail=reason,
        )

    def release(self, now: float, reason: str = "external release") -> bool:
        """解除綁定、回 IDLE（web link 的 release）。只能在兩次 step() 之間、由同一個執行緒呼叫。

        包裝 _enter_idle()：清掉目標與 gallery，等重新舉手綁定。已經是 IDLE 時什麼都不做、回
        False（冪等）。產生的事件與轉換併進下一拍 step() 的輸出，per_frame 看得到。
        """
        if self.state is State.IDLE:
            return False
        out = StateOutput(state=self.state, target_id=self.target_id, target=None, distance_m=None,
                          watchdog_tripped=False, allow_linear=False, allow_angular=False)
        self._enter_idle(now, out, reason, TransitionReason.EXTERNAL_RELEASE)
        self._pending_events.extend(out.events)
        self._pending_transition = out.transition
        return True

    def begin_blind(self, now: float, reason: str = "blind avoid") -> bool:
        """第二層盲繞開始（FOLLOW_AVOID_BLIND）：FOLLOWING -> LOST，直接進尋人模式（保留綁定與 gallery、
        不看 lost_timeout_s、找回用 a–d），並在呼叫端 allow_reacquire() 之前不做找回判斷。只能在兩次 step() 之間呼叫；
        事件與轉換併進下一拍的輸出。不是 FOLLOWING 時什麼都不做、回 False。"""
        if self.state is not State.FOLLOWING:
            return False
        out = StateOutput(state=self.state, target_id=self.target_id, target=None, distance_m=None,
                          watchdog_tripped=False, allow_linear=False, allow_angular=False)
        self._enter_lost(now, out, reason, TransitionReason.BLIND_AVOID)
        if not self._search_active:
            self._search_active = True
            self._search_since = now
            out.events.append("SEARCH enter (blind avoid; binding and gallery kept)")
        self._blind_hold_reacq = True
        self._pending_events.extend(out.events)
        self._pending_transition = out.transition
        return True

    def allow_reacquire(self) -> None:
        self._blind_hold_reacq = False

    # -- main ------------------------------------------------------------
    def step(self, inp: StepInput) -> StateOutput:
        cfg = self.config
        now = inp.now
        out = StateOutput(
            state=self.state,
            target_id=self.target_id,
            target=None,
            distance_m=None,
            watchdog_tripped=False,
            allow_linear=False,
            allow_angular=False,
        )
        if cfg.log_reid_debug:
            self._reid_scores = {}
        if self._pending_events or self._pending_transition is not None:
            out.events.extend(self._pending_events)
            out.transition = self._pending_transition
            self._pending_events = []
            self._pending_transition = None

        # --- no perception result this tick ------------------------------
        # Critically, this is NOT the same as "perception ran and saw nobody".
        # Running the normal logic here would read a stalled tick as the target
        # having disappeared and drop to LOST on a single dropped frame, which
        # is exactly what the watchdog grace period exists to prevent. Hold the
        # state; only the command is suppressed, and only once past the grace.
        if inp.persons is None:
            stale_for = None if self._last_perception_t is None else now - self._last_perception_t
            if stale_for is None or stale_for > cfg.watchdog_s:
                out.watchdog_tripped = True
                out.events.append(
                    f"watchdog: no perception for {stale_for if stale_for else 0.0:.3f}s"
                )
            out.state = self.state
            out.target_id = self.target_id
            # No persons observation exists this tick, so nothing about the
            # target's lifecycle changed -- report the frozen counters as-is.
            out.target_diag = TargetDiagnostics(
                target_id=self.target_id,
                tracking_age_frames=self._tracking_age_frames,
                frames_since_last_seen=self._frames_since_last_seen,
                last_valid_distance_m=self._last_valid_distance,
                candidate_count=0,
            )
            return out

        self._last_perception_t = now
        persons = list(inp.persons)
        if self._cross is not None and self.state is not State.LOST:
            self._cross_blocked, self._cross_allowed = False, None
        selected_this_tick: Optional[int] = None

        # --- guard every visible track ----------------------------------
        verdicts = {
            p.track_id: self.guard.check(p, now, inp.depth.get(p.track_id))
            for p in persons
            if p.track_id is not None
        }
        out.guards = [
            GuardDiagnostics(
                track_id=tid, ok=v.ok, codes=[c.value for c in v.codes], reasons=list(v.reasons)
            )
            for tid, v in verdicts.items()
        ]
        if cfg.follow_search or cfg.reacq_same_track_thresh is not None or cfg.follow_avoid_blind:
            self._search_armed_tick = bool(cfg.follow_search and inp.search_armed)
            self.search_found_tick = False
            self._tick_seen_ids = {p.track_id for p in persons if p.track_id is not None}
            self._seen_streak = {tid: self._seen_streak.get(tid, 0) + 1 for tid in self._tick_seen_ids}

        # --- gesture streaks --------------------------------------------
        # Updated every tick in every state, read only in IDLE. r3 times the
        # current unbroken run of R2: any tick where R2 fails, or the track is
        # not seen, restarts it (no gap tolerance, same as eval_rules.py R3).
        seen_ids = {p.track_id for p in persons if p.track_id is not None}
        if cfg.bind_rule == "r0":
            for p in persons:
                if p.track_id is None:
                    continue
                if wrist_above_shoulder(p, cfg.bind_keypoint_conf):
                    self._gesture_streak[p.track_id] = self._gesture_streak.get(p.track_id, 0) + 1
                else:
                    self._gesture_streak[p.track_id] = 0
            for tid in list(self._gesture_streak):
                if tid not in seen_ids:
                    del self._gesture_streak[tid]
        else:
            for p in persons:
                if p.track_id is None:
                    continue
                r2 = wrist_above_nose_elbow_up(p, cfg.bind_keypoint_conf)
                if r2:
                    self._gesture_since.setdefault(p.track_id, now)
                else:
                    self._gesture_since.pop(p.track_id, None)
                if self._gesture_win is not None:
                    self._gesture_win.update(now, p.track_id, r2)
            for tid in list(self._gesture_since):
                if tid not in seen_ids:
                    del self._gesture_since[tid]
            if self._gesture_win is not None:
                self._gesture_win.miss(now, seen_ids)

        # --- per-state ---------------------------------------------------
        if self.state is State.IDLE:
            candidate = self._pick_gesture_candidate(persons, inp.depth, now)
            if candidate is not None:
                from_state = self.state
                self.target_id = candidate.track_id
                self.state = State.FOLLOWING
                self._last_verify_t = now
                self._verify_deferred_since = None
                self._lost_since = None
                self._tracking_age_frames = 0
                self._frames_since_last_seen = 0
                self._last_valid_distance = None
                selected_this_tick = candidate.track_id
                bind_enrolled = self.scorer is None
                if self.scorer is not None:
                    self.scorer.reset()
                    if inp.frame is not None:
                        bind_enrolled = self.scorer.enroll(inp.frame, candidate, source="bind")
                if cfg.enroll_phase:
                    self.state = State.ENROLLING
                    self._clear_enrollment()
                    self._enroll_started = now
                    self._enroll_last_sample = now
                    self._enroll_last_seen = now
                    if bind_enrolled:
                        self._enroll_counts[
                            enroll_orientation(candidate, cfg.bind_keypoint_conf)] += 1
                    out.events.append(
                        f"-> ENROLLING (bound to track {candidate.track_id}; "
                        f"{self._enroll_summary()})")
                    out.transition = TransitionDiagnostics(
                        t=now, from_state=from_state.value, to_state=State.ENROLLING.value,
                        reason=TransitionReason.BIND_SUCCESS,
                        detail=f"bound to track {candidate.track_id}",
                    )
                else:
                    out.events.append(f"-> FOLLOWING (bound to track {candidate.track_id})")
                    out.transition = TransitionDiagnostics(
                        t=now, from_state=from_state.value, to_state=State.FOLLOWING.value,
                        reason=TransitionReason.BIND_SUCCESS,
                        detail=f"bound to track {candidate.track_id}",
                    )

        elif self.state is State.ENROLLING:
            self._step_enrolling(inp, persons, verdicts, now, out)

        elif self.state in (State.FOLLOWING, State.WAITING):
            target = self._find_target(persons)
            if target is not None and self._cross is not None:
                self._cross.observe_following(now, target.track_id, *self._cross_inputs(inp, persons))
            if target is not None and cfg.covisible_exclude:
                td = inp.depth.get(target.track_id)
                for p in persons:
                    if (p.track_id is not None and p.track_id != target.track_id
                            and p.track_id not in self._known_others
                            and not is_duplicate(target.bbox, p.bbox, td, inp.depth.get(p.track_id),
                                                 self._dup_params)):
                        self._known_others.add(p.track_id)
                        if cfg.covisible_reset_on_verify_fail:
                            self._others_pending.add(p.track_id)
            if target is None:
                self._enter_lost(now, out, "target not visible", TransitionReason.TARGET_LOST)
            else:
                verdict = verdicts.get(target.track_id)
                if verdict is not None and verdict.suspicious:
                    self._enter_lost(
                        now, out, "physics guard: " + "; ".join(verdict.reasons),
                        TransitionReason.GUARD_SUSPICIOUS,
                    )
                else:
                    distance = inp.depth.get(target.track_id)
                    verified = self._maybe_verify(inp, target, now, out, verdicts)
                    if verified is False:
                        deferred = (self._verify_failure_reason
                                    is TransitionReason.VERIFY_DEFERRED_TIMEOUT)
                        self._enter_lost(
                            now, out,
                            ("verification deferred past "
                             f"{cfg.verify_quality_max_defer_s}s" if deferred
                             else "periodic verification failed"),
                            self._verify_failure_reason,
                        )
                        if (cfg.covisible_reset_on_verify_fail and not deferred
                                and self._verify_failure_reason is TransitionReason.VERIFY_FAILED):
                            self._covisible_reset(out)
                    else:
                        if self.scorer is not None and inp.frame is not None:
                            # Keep the gallery fresh with confirmed views.
                            if verified is True:
                                self.scorer.enroll(inp.frame, target, source="auto")
                        self._apply_distance_state(distance, now, out)

        elif self.state is State.LOST:
            if self._lost_track_continuous and self.target_id not in self._tick_seen_ids:
                self._lost_track_continuous = False
            if self._cross is not None:
                # 保護期中仍照常算分（留紀錄、累積 F1 證據），只是不接受；結束後只准找回離推估位置最近的人
                self._cross_blocked, self._cross_allowed = self._cross.update_lost(
                    now, *self._cross_inputs(inp, persons))
                out.events.extend(self._cross.events)
            if self._search_active:
                # 尋人模式：不看 lost_timeout_s，只有 search_timeout_s 逾時或 release 才回 IDLE
                if now - self._search_since >= cfg.search_timeout_s:
                    self._enter_idle(now, out, f"search timeout {cfg.search_timeout_s}s",
                                     TransitionReason.SEARCH_TIMEOUT)
                    regained = None
                elif self._blind_hold_reacq:
                    regained = None
                    self.search_scores = {}
                else:
                    regained = self._try_reacquire_search(inp, persons, verdicts, out)
                if regained is not None:
                    from_state = self.state
                    self.target_id = regained.track_id
                    self.state = State.FOLLOWING
                    self._others_pending.clear()
                    self._last_verify_t = now
                    self._verify_deferred_since = None
                    self._lost_since = None
                    self._tracking_age_frames = 0
                    self._frames_since_last_seen = 0
                    self._last_valid_distance = None
                    self._search_active = False
                    self._search_since = None
                    self._lost_track_continuous = False
                    self._blind_hold_reacq = False
                    self.search_found_tick = True
                    selected_this_tick = regained.track_id
                    out.events.append(f"-> FOLLOWING (search reacquired track {regained.track_id})")
                    out.transition = TransitionDiagnostics(
                        t=now, from_state=from_state.value, to_state=State.FOLLOWING.value,
                        reason=TransitionReason.REACQUIRED,
                        detail=f"search reacquired track {regained.track_id}",
                    )
            elif self._lost_since is not None and now - self._lost_since >= cfg.lost_timeout_s:
                self._enter_idle(now, out, f"lost timeout {cfg.lost_timeout_s}s")
            else:
                regained = self._try_reacquire(inp, persons, verdicts, out)
                if (regained is None and self._ambiguous_since is not None
                        and now - self._ambiguous_since >= cfg.reacquire_ambiguity_hold_s):
                    # REACQUIRE_AMBIGUITY：連續模糊太久，放棄這個目標，等重新舉手綁定。
                    held = now - self._ambiguous_since
                    self._enter_idle(now, out, f"reacquire ambiguous {held:.2f}s",
                                     TransitionReason.REACQUIRE_AMBIGUOUS)
                elif regained is not None:
                    from_state = self.state
                    self.target_id = regained.track_id
                    self.state = State.FOLLOWING
                    self._others_pending.clear()
                    self._last_verify_t = now
                    self._verify_deferred_since = None
                    self._lost_since = None
                    self._tracking_age_frames = 0
                    self._frames_since_last_seen = 0
                    self._last_valid_distance = None
                    selected_this_tick = regained.track_id
                    out.events.append(f"-> FOLLOWING (reacquired track {regained.track_id})")
                    out.transition = TransitionDiagnostics(
                        t=now, from_state=from_state.value, to_state=State.FOLLOWING.value,
                        reason=TransitionReason.REACQUIRED,
                        detail=f"reacquired track {regained.track_id}",
                    )

        # --- assemble ----------------------------------------------------
        out.state = self.state
        out.target_id = self.target_id
        target = self._find_target(persons)
        out.target = target
        if target is not None and target.track_id in inp.depth:
            out.distance_m = inp.depth[target.track_id]

        # --- target lifecycle bookkeeping ---------------------------------
        if self.state in (State.FOLLOWING, State.WAITING):
            self._tracking_age_frames += 1
        if target is not None:
            self._frames_since_last_seen = 0
            if out.distance_m is not None:
                self._last_valid_distance = out.distance_m
        elif self.target_id is not None:
            self._frames_since_last_seen += 1
        out.target_diag = TargetDiagnostics(
            target_id=self.target_id,
            tracking_age_frames=self._tracking_age_frames,
            frames_since_last_seen=self._frames_since_last_seen,
            last_valid_distance_m=self._last_valid_distance,
            candidate_count=len(persons),
            selected_candidate_id=selected_this_tick,
        )

        out.allow_linear = self.state is State.FOLLOWING
        out.allow_angular = self.state in (State.FOLLOWING, State.WAITING)
        return out

    def _maybe_verify(
        self, inp: StepInput, target: Person, now: float, out: StateOutput, verdicts=None
    ) -> Optional[bool]:
        """None = not due or not computable, True = passed, False = failed.

        verify_defer_timeout_action="strict_score" 且延後逾時那一幀就地核對通過時也回 None：
        留在原狀態，但不觸發跟隨中的自動補樣本（那張是截斷的裁切）。"""
        threshold = self.config.reid_verify_th
        gallery_size = self.scorer.sample_count if self.scorer is not None else 0

        if self.scorer is None or inp.frame is None:
            out.reid = ReidDiagnostics(
                kind="verify", decision=ReidDecision.SKIPPED, reason=ReidReasonCode.NO_SCORER,
                threshold=threshold, gallery_size=gallery_size,
            )
            return None
        if self._last_verify_t is not None and now - self._last_verify_t < self.config.verify_interval_s:
            out.reid = ReidDiagnostics(
                kind="verify", decision=ReidDecision.SKIPPED, reason=ReidReasonCode.NOT_DUE,
                threshold=threshold, gallery_size=gallery_size,
            )
            return None
        # --- 規則 Q：畫面品質不足時延後，不要拿這種 crop 決定要不要放掉目標 ---
        if self.config.verify_quality_gate:
            defer_reason = verify_defer_reason(target)
            if defer_reason is not None:
                if self._verify_deferred_since is None:
                    self._verify_deferred_since = now
                    self._defer_track_id = target.track_id
                waited = now - self._verify_deferred_since
                if waited >= self.config.verify_quality_max_defer_s:
                    if self._close_trunc_hold(inp, target, defer_reason, verdicts):
                        # 不轉 LOST、不重設延後計時：截斷一解除，下一個合格幀立刻照常核對
                        if not self._close_trunc_holding:
                            out.events.append(
                                f"CLOSE_TRUNC hold: verify deferred {waited:.2f}s (truncated at top edge, "
                                f"dist {inp.depth.get(target.track_id):.2f} m, same track {target.track_id})")
                        self._close_trunc_holding = True
                        out.reid = ReidDiagnostics(
                            kind="verify", decision=ReidDecision.SKIPPED,
                            reason=ReidReasonCode.CLOSE_TRUNC_HOLD,
                            threshold=threshold, gallery_size=gallery_size,
                        )
                        return None
                    if self.config.verify_defer_timeout_action == "strict_score":
                        if self._strict_check_on_timeout(inp, target, now, out, verdicts,
                                                         waited, defer_reason, gallery_size):
                            return None
                        # 未通過或算不出分數：照舊進 LOST（out.reid 已由就地核對填好）
                        out.events.append(
                            f"verify deferred {waited:.2f}s ({defer_reason}) -> treat as failure")
                        self._verify_failure_reason = TransitionReason.VERIFY_DEFERRED_TIMEOUT
                        return False
                    out.events.append(
                        f"verify deferred {waited:.2f}s ({defer_reason}) -> treat as failure")
                    out.reid = ReidDiagnostics(
                        kind="verify", decision=ReidDecision.REJECTED,
                        reason=ReidReasonCode.QUALITY_DEFERRED,
                        threshold=threshold, gallery_size=gallery_size,
                    )
                    self._verify_failure_reason = TransitionReason.VERIFY_DEFERRED_TIMEOUT
                    return False
                out.events.append(f"verify deferred ({defer_reason}, {waited:.2f}s)")
                out.reid = ReidDiagnostics(
                    kind="verify", decision=ReidDecision.SKIPPED,
                    reason=ReidReasonCode.QUALITY_DEFERRED,
                    threshold=threshold, gallery_size=gallery_size,
                )
                # 計時器不重設：下一個品質合格的幀會立刻補做 verify，
                # 不必再等一個 verify_interval_s。
                return None
            self._verify_deferred_since = None
            if self._close_trunc_holding:
                self._close_trunc_holding = False
                out.events.append("CLOSE_TRUNC release: crop ok, verifying now")

        score = self.scorer.score(inp.frame, target)
        self._note_score(target.track_id, score)
        if score is None:
            # Cannot judge this tick; retry next tick without resetting the timer.
            out.reid = ReidDiagnostics(
                kind="verify", decision=ReidDecision.SKIPPED, reason=ReidReasonCode.NO_EMBEDDING,
                threshold=threshold, gallery_size=gallery_size,
            )
            return None
        self._last_verify_t = now
        if score < self.config.reid_verify_th:
            self._verify_failure_reason = TransitionReason.VERIFY_FAILED
            out.events.append(f"verify {score:.3f} < {self.config.reid_verify_th}")
            out.reid = ReidDiagnostics(
                kind="verify", decision=ReidDecision.REJECTED,
                reason=ReidReasonCode.SCORE_BELOW_THRESHOLD, score=score,
                threshold=threshold, gallery_size=gallery_size,
            )
            return False
        self._others_pending.clear()
        out.events.append(f"verify {score:.3f} ok")
        out.reid = ReidDiagnostics(
            kind="verify", decision=ReidDecision.ACCEPTED, reason=ReidReasonCode.OK,
            score=score, threshold=threshold, gallery_size=gallery_size,
        )
        return True

    def _strict_check_on_timeout(self, inp, target, now, out, verdicts, waited, defer_reason,
                                 gallery_size) -> bool:
        """延後逾時那一幀的就地核對。通過回 True；未通過時填 out.reid 後回 False，
        呼叫端照舊進 LOST。

        條件與 _try_reacquire 完全相同，只是對象固定是目前的目標：同一個 scorer.score、
        同一個門檻 reid_reacquire_th、同樣略過 guard 判定可疑或算不出分數的候選；目標必須是
        reacquire 在這一幀會選中的那一個（分數最高，同分取先出現者）。也就是說，只有在
        「同一幀進 LOST 再 reacquire 會找回同一個目標」時才通過，不會比 reacquire 寬鬆。
        """
        threshold = self.config.reid_reacquire_th
        best, best_score, scored, above = None, -1.0, 0, 0
        second_score = -1.0
        target_score = None
        for p in inp.persons:
            if p.track_id is None:
                continue
            verdict = (verdicts or {}).get(p.track_id)
            if verdict is not None and verdict.suspicious:
                continue
            score = self.scorer.score(inp.frame, p)
            self._note_score(p.track_id, score)
            if score is None:
                continue
            scored += 1
            if p.track_id == target.track_id:
                target_score = score
            if score >= threshold:
                above += 1
            if score > best_score:
                best, best_score, second_score = p, score, best_score
            elif score > second_score:
                second_score = score
        passed = (best is not None and best.track_id == target.track_id
                  and best_score >= threshold)
        # REACQUIRE_AMBIGUITY（預設關閉）：和 _try_reacquire 同一條規則，分不開就不算通過、照舊進 LOST
        ambiguous = (passed and self.config.reacquire_ambiguity and above >= 2
                     and best_score - second_score < self.config.reacquire_ambiguity_margin)
        if ambiguous:
            passed = False
        if passed:
            self._last_verify_t = now
            self._verify_deferred_since = None
            self._others_pending.clear()
            multi = "，另有候選也過門檻" if above > 1 else ""
            out.events.append(
                f"verify deferred {waited:.2f}s ({defer_reason}) -> strict {best_score:.3f} ok{multi}")
            out.reid = ReidDiagnostics(
                kind="verify", decision=ReidDecision.ACCEPTED,
                reason=ReidReasonCode.VERIFY_DEFERRED_STRICT_OK, score=best_score,
                threshold=threshold, gallery_size=gallery_size, candidates_scored=scored,
            )
            return True
        if ambiguous:
            detail = (f"strict: ambiguous top1={best_score:.3f} top2={second_score:.3f} "
                      f"n_above={above} margin={self.config.reacquire_ambiguity_margin}")
        elif target_score is None:
            detail = "strict: no score"
        elif best is not None and best.track_id != target.track_id:
            detail = f"strict: track {best.track_id} {best_score:.3f} > target {target_score:.3f}"
        else:
            detail = f"strict {target_score:.3f} < {threshold}"
        out.events.append(detail)
        out.reid = ReidDiagnostics(
            kind="verify", decision=ReidDecision.REJECTED,
            reason=ReidReasonCode.QUALITY_DEFERRED, score=target_score,
            threshold=threshold, gallery_size=gallery_size, candidates_scored=scored,
        )
        return False

    def _try_reacquire(self, inp, persons, verdicts, out) -> Optional[Person]:
        threshold = self.config.reid_reacquire_th
        gallery_size = self.scorer.sample_count if self.scorer is not None else 0

        if self.scorer is None or inp.frame is None:
            out.reid = ReidDiagnostics(
                kind="reacquire", decision=ReidDecision.SKIPPED, reason=ReidReasonCode.NO_SCORER,
                threshold=threshold, gallery_size=gallery_size,
            )
            return None

        best, best_score = None, -1.0
        second_score = -1.0
        scored = 0
        above_threshold = 0
        tick_scores: Optional[dict] = {} if self._evidence is not None else None
        for p in persons:
            if p.track_id is None:
                continue
            verdict = verdicts.get(p.track_id)
            if verdict is not None and verdict.suspicious:
                continue
            score = self.scorer.score(inp.frame, p)
            self._note_score(p.track_id, score)
            if score is None:
                continue
            if self._known_others and self._covisible_skip(p.track_id, score, out):
                continue
            if tick_scores is not None:
                tick_scores[p.track_id] = float(score)
            if self._cross_allowed is not None and p.track_id != self._cross_allowed:
                continue                     # CROSS_GUARD：只考慮離推估位置最近的那一個（其他人照樣算分留紀錄）
            scored += 1
            if score >= threshold:
                above_threshold += 1
            if score > best_score:
                best, best_score, second_score = p, score, best_score
            elif score > second_score:
                second_score = score

        if self._evidence is not None:
            self._evidence.update([p.track_id for p in persons if p.track_id is not None], tick_scores)
        if self._cross_blocked:
            # CROSS_GUARD 保護期：這一拍不找回（也不進歧義計時）
            out.reid = ReidDiagnostics(
                kind="reacquire",
                decision=ReidDecision.REJECTED if scored else ReidDecision.SKIPPED,
                reason=ReidReasonCode.CROSS_GUARD,
                score=best_score if scored else None, threshold=threshold,
                gallery_size=gallery_size, candidates_scored=scored,
            )
            return None

        if self.config.reacquire_ambiguity:
            if (best is not None and best_score >= threshold and above_threshold >= 2
                    and best_score - second_score < self.config.reacquire_ambiguity_margin):
                # ≥2 個候選過門檻且分不開：這一幀不尋回，維持 LOST（pipeline 送零）。
                now = inp.now
                if self._ambiguous_since is None:
                    self._ambiguous_since = now
                held = now - self._ambiguous_since
                decision = "to_idle" if held >= self.config.reacquire_ambiguity_hold_s else "hold"
                out.events.append(
                    f"REACQUIRE_AMBIGUOUS {decision} top1={best_score:.3f} top2={second_score:.3f} "
                    f"n_above={above_threshold} n_scored={scored} "
                    f"margin={self.config.reacquire_ambiguity_margin} held={held:.2f}s")
                out.reid = ReidDiagnostics(
                    kind="reacquire", decision=ReidDecision.REJECTED, reason=ReidReasonCode.AMBIGUOUS,
                    score=best_score, threshold=threshold, gallery_size=gallery_size,
                    candidates_scored=scored,
                )
                return None
            self._ambiguous_since = None

        same = self._same_track_accept(best, best_score, second_score, threshold)
        if same is not None:
            out.events.append(same)
            out.reid = ReidDiagnostics(
                kind="reacquire", decision=ReidDecision.ACCEPTED, reason=ReidReasonCode.OK,
                score=best_score, threshold=self.config.reacq_same_track_thresh,
                gallery_size=gallery_size, candidates_scored=scored,
            )
            return best

        if self._evidence is not None and best is not None and best_score >= threshold:
            cfg = self.config
            dist = inp.depth.get(best.track_id)
            ev_ok = self._evidence.ok(best.track_id, threshold)
            dist_ok = (dist is not None and math.isfinite(dist)
                       and cfg.search_reacq_min_m <= dist <= cfg.reacq_max_m)
            margin_ok = second_score < 0.0 or best_score - second_score >= cfg.reacquire_ambiguity_margin
            if not (ev_ok and dist_ok and margin_ok):
                second = "none" if second_score < 0.0 else f"{second_score:.3f}"
                dist_s = "none" if dist is None else f"{dist:.2f}"
                out.events.append(
                    f"reacquire rejected track {best.track_id} score {best_score:.3f}: "
                    f"evidence={'ok' if ev_ok else 'fail'}({cfg.reacq_evidence_mode} {cfg.reacq_evidence_k} "
                    f"{self._evidence.describe(best.track_id)}) "
                    f"dist={'ok' if dist_ok else 'fail'}({dist_s}) "
                    f"margin={'ok' if margin_ok else 'fail'}(second {second})")
                out.reid = ReidDiagnostics(
                    kind="reacquire", decision=ReidDecision.REJECTED, reason=ReidReasonCode.REACQ_EVIDENCE,
                    score=best_score, threshold=threshold, gallery_size=gallery_size,
                    candidates_scored=scored,
                )
                return None

        if best is not None and best_score >= threshold:
            out.events.append(f"reacquire score {best_score:.3f}")
            # More than one candidate cleared the bar this tick: still take the
            # best score, but flag the ambiguity for a human to check.
            reason = ReidReasonCode.MULTIPLE_CANDIDATES if above_threshold > 1 else ReidReasonCode.OK
            out.reid = ReidDiagnostics(
                kind="reacquire", decision=ReidDecision.ACCEPTED, reason=reason,
                score=best_score, threshold=threshold, gallery_size=gallery_size,
                candidates_scored=scored,
            )
            return best

        reason = ReidReasonCode.NO_EMBEDDING if scored == 0 else ReidReasonCode.NO_MATCH
        decision = ReidDecision.SKIPPED if scored == 0 else ReidDecision.REJECTED
        out.reid = ReidDiagnostics(
            kind="reacquire", decision=decision, reason=reason,
            score=best_score if scored else None, threshold=threshold,
            gallery_size=gallery_size, candidates_scored=scored,
        )
        return None

    def _same_track_accept(self, best, best_score, second_score, threshold) -> Optional[str]:
        """REACQ_SAME_TRACK_THRESH（預設不設定＝永遠回 None）：最高分的就是原 track、原 track 從遺失前到現在
        連續可見、分數 ≥ 較低門檻、與次高候選差距 ≥ reacquire_ambiguity_margin（只有一人視為成立）。
        可疑候選在呼叫端已排除（物理一致性檢查）。通過時回傳事件字串。"""
        same_th = self.config.reacq_same_track_thresh
        if (same_th is None or best is None or best_score >= threshold or not self._lost_track_continuous
                or best.track_id != self.target_id or best_score < same_th):
            return None
        margin = self.config.reacquire_ambiguity_margin
        if second_score >= 0.0 and best_score - second_score < margin:
            return None
        second = "none" if second_score < 0.0 else f"{second_score:.3f}"
        return (f"reacquire same-track {best.track_id} score {best_score:.3f} >= {same_th} "
                f"(continuous since loss; second {second})")

    def _try_reacquire_search(self, inp, persons, verdicts, out) -> Optional[Person]:
        """尋人模式的找回（FOLLOW_SEARCH）：不論 REACQUIRE_AMBIGUITY 是否開啟，a–d 全部成立才找回。
        a 最高分 ≥ reid_reacquire_th（原 track 連續可見且設了 REACQ_SAME_TRACK_THRESH 時用較低門檻）
        b 與次高候選差距 ≥ reacquire_ambiguity_margin（只有一人視為成立）
        c 候選深度有效、在 search_reacq_min_m–search_reacq_max_m
        d 候選連續被看到 ≥ search_reacq_frames 個處理幀
        物理檢查判可疑的候選不計分（同 _try_reacquire）。"""
        cfg = self.config
        threshold = cfg.reid_reacquire_th
        gallery_size = self.scorer.sample_count if self.scorer is not None else 0
        if self.scorer is None or inp.frame is None:
            out.reid = ReidDiagnostics(
                kind="reacquire", decision=ReidDecision.SKIPPED, reason=ReidReasonCode.NO_SCORER,
                threshold=threshold, gallery_size=gallery_size,
            )
            return None
        best, best_score, second_score, scored = None, -1.0, -1.0, 0
        self.search_scores = {}
        for p in persons:
            if p.track_id is None:
                continue
            verdict = verdicts.get(p.track_id)
            if verdict is not None and verdict.suspicious:
                continue
            score = self.scorer.score(inp.frame, p)
            self._note_score(p.track_id, score)
            if score is None:
                continue
            if self._known_others and self._covisible_skip(p.track_id, score, out):
                continue
            self.search_scores[p.track_id] = float(score)
            if self._cross_allowed is not None and p.track_id != self._cross_allowed:
                continue                     # CROSS_GUARD：只考慮離推估位置最近的那一個
            scored += 1
            if score > best_score:
                best, best_score, second_score = p, score, best_score
            elif score > second_score:
                second_score = score
        if self._cross_blocked:
            out.reid = ReidDiagnostics(
                kind="reacquire",
                decision=ReidDecision.REJECTED if scored else ReidDecision.SKIPPED,
                reason=ReidReasonCode.CROSS_GUARD,
                score=best_score if scored else None, threshold=threshold,
                gallery_size=gallery_size, candidates_scored=scored,
            )
            return None
        if best is None:
            out.reid = ReidDiagnostics(
                kind="reacquire", decision=ReidDecision.SKIPPED, reason=ReidReasonCode.NO_EMBEDDING,
                threshold=threshold, gallery_size=gallery_size, candidates_scored=0,
            )
            return None
        th = threshold
        if (cfg.reacq_same_track_thresh is not None and self._lost_track_continuous
                and best.track_id == self.target_id):
            th = min(threshold, cfg.reacq_same_track_thresh)
        dist = inp.depth.get(best.track_id)
        streak = self._seen_streak.get(best.track_id, 0)
        a = best_score >= th
        b = second_score < 0.0 or best_score - second_score >= cfg.reacquire_ambiguity_margin
        c = (dist is not None and math.isfinite(dist)
             and cfg.search_reacq_min_m <= dist <= cfg.search_reacq_max_m)
        d = streak >= cfg.search_reacq_frames
        second = "none" if second_score < 0.0 else f"{second_score:.3f}"
        dist_s = "none" if dist is None else f"{dist:.2f}"
        if a and b and c and d:
            out.events.append(f"SEARCH reacquire track {best.track_id} score {best_score:.3f} >= {th} "
                              f"second {second} dist {dist_s} frames {streak}")
            out.reid = ReidDiagnostics(
                kind="reacquire", decision=ReidDecision.ACCEPTED, reason=ReidReasonCode.OK,
                score=best_score, threshold=th, gallery_size=gallery_size, candidates_scored=scored,
            )
            return best
        if a:
            out.events.append(f"SEARCH reacquire rejected track {best.track_id} score {best_score:.3f}: "
                              f"margin={'ok' if b else 'fail'}(second {second}) "
                              f"dist={'ok' if c else 'fail'}({dist_s}) "
                              f"frames={'ok' if d else 'fail'}({streak})")
        out.reid = ReidDiagnostics(
            kind="reacquire", decision=ReidDecision.REJECTED,
            reason=ReidReasonCode.SEARCH_CRITERIA if a else ReidReasonCode.NO_MATCH,
            score=best_score, threshold=th, gallery_size=gallery_size, candidates_scored=scored,
        )
        return None

    def _close_trunc_hold(self, inp: StepInput, target: Person, defer_reason: str, verdicts) -> bool:
        """CLOSE_TRUNC_TOLERANT（預設關閉）：延後逾時那一幀，是否改為維持原狀態。條件全部成立才 True：
        截斷原因是 bbox 碰畫面上緣、目標距離有效且 < close_trunc_dist_m、延後開始時就是同一個 track、
        這一拍物理一致性檢查沒有判可疑。不成立就照原規則（進 LOST）。"""
        cfg = self.config
        if not cfg.close_trunc_tolerant or defer_reason != "truncated" or not bbox_touches_top(target):
            return False
        dist = inp.depth.get(target.track_id)
        if dist is None or not math.isfinite(dist) or dist >= cfg.close_trunc_dist_m:
            return False
        if self._defer_track_id != target.track_id:
            return False
        verdict = (verdicts or {}).get(target.track_id)
        return verdict is None or not verdict.suspicious

    def _apply_distance_state(self, distance: Optional[float], now: float, out: StateOutput) -> None:
        cfg = self.config
        if distance is None:
            return
        if self.state is State.FOLLOWING and distance < cfg.wait_enter_dist_m:
            from_state = self.state
            self.state = State.WAITING
            out.events.append(f"-> WAITING (dist {distance:.2f} < {cfg.wait_enter_dist_m})")
            out.transition = TransitionDiagnostics(
                t=now, from_state=from_state.value, to_state=State.WAITING.value,
                reason=TransitionReason.WAIT_ENTER,
                detail=f"dist {distance:.2f} < {cfg.wait_enter_dist_m}",
            )
        elif self.state is State.WAITING and distance >= cfg.wait_exit_dist_m:
            from_state = self.state
            self.state = State.FOLLOWING
            out.events.append(f"-> FOLLOWING (dist {distance:.2f} >= {cfg.wait_exit_dist_m})")
            out.transition = TransitionDiagnostics(
                t=now, from_state=from_state.value, to_state=State.FOLLOWING.value,
                reason=TransitionReason.WAIT_EXIT,
                detail=f"dist {distance:.2f} >= {cfg.wait_exit_dist_m}",
            )
