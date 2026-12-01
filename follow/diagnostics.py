"""Structured observability for the follow pipeline.

Every other module in this package answers a "what": what state, what
command, what distance. This module answers "why" -- it is where the reasons
behind those values are given a name, so a developer can reconstruct pipeline
behaviour from logs alone instead of re-deriving it from the arithmetic.

Deliberately near-leaf: the only internal import is follow.geometry, which is
itself a leaf (no follow imports of its own), so nothing here can create an
import cycle with the modules that report through it (guards, reid via
state_machine, control, state_machine, pipeline). Populating a diagnostics
record must never change what a module decides -- only describe the decision
already made.
"""

from __future__ import annotations

import dataclasses
import json
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, TextIO

from .geometry import RobotPose, TargetObservation


# ---------------------------------------------------------------------------
# Reason codes: the fixed vocabulary "why" is expressed in.
#
# All of these subclass (str, Enum), matching follow.types.State. A str-Enum
# serialises through json.dumps with no custom encoder (it *is* a str), so a
# JSONL export needs no bespoke handling to stay human-readable.
# ---------------------------------------------------------------------------


class LogLevel(str, Enum):
    OFF = "OFF"
    ERROR = "ERROR"
    INFO = "INFO"
    DEBUG = "DEBUG"


_LEVEL_ORDER = {LogLevel.OFF: 0, LogLevel.ERROR: 1, LogLevel.INFO: 2, LogLevel.DEBUG: 3}


class TransitionReason(str, Enum):
    """Every state edge the machine can take, named. See state_machine.py."""

    BIND_SUCCESS = "BIND_SUCCESS"  # IDLE -> FOLLOWING, or IDLE -> ENROLLING
    ENROLL_DONE = "ENROLL_DONE"  # ENROLLING -> FOLLOWING，正背面收齊
    ENROLL_INCOMPLETE = "ENROLL_INCOMPLETE"  # ENROLLING -> FOLLOWING，到 enroll_max_s 仍未收齊
    ENROLL_ABORT = "ENROLL_ABORT"  # ENROLLING -> IDLE，目標消失、重疊或 guard 可疑
    TARGET_LOST = "TARGET_LOST"  # FOLLOWING/WAITING -> LOST, track vanished
    GUARD_SUSPICIOUS = "GUARD_SUSPICIOUS"  # FOLLOWING/WAITING -> LOST, physics guard
    VERIFY_FAILED = "VERIFY_FAILED"  # FOLLOWING/WAITING -> LOST, ReID rejected
    # FOLLOWING/WAITING -> LOST：品質閘連續延後超過 verify_quality_max_defer_s，
    # 一直沒能做成一次 verify。
    VERIFY_DEFERRED_TIMEOUT = "VERIFY_DEFERRED_TIMEOUT"
    REACQUIRED = "REACQUIRED"  # LOST -> FOLLOWING
    LOST_TIMEOUT = "LOST_TIMEOUT"  # LOST -> IDLE
    # LOST -> IDLE：尋回連續模糊 ≥ reacquire_ambiguity_hold_s（REACQUIRE_AMBIGUITY，預設關閉）
    REACQUIRE_AMBIGUOUS = "REACQUIRE_AMBIGUOUS"
    # 任何狀態 -> IDLE：外部指令解除綁定（web link 的 release，FOLLOW_WEB_LINK，預設關閉）
    EXTERNAL_RELEASE = "EXTERNAL_RELEASE"
    # LOST -> IDLE：尋人模式（FOLLOW_SEARCH，預設關閉）超過 search_timeout_s 仍未找回
    SEARCH_TIMEOUT = "SEARCH_TIMEOUT"
    # FOLLOWING -> LOST：第二層盲繞開始（FOLLOW_AVOID_BLIND，預設關閉），保留綁定，比照尋人模式
    BLIND_AVOID = "BLIND_AVOID"
    WAIT_ENTER = "WAIT_ENTER"  # FOLLOWING -> WAITING
    WAIT_EXIT = "WAIT_EXIT"  # WAITING -> FOLLOWING


class ReidDecision(str, Enum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    SKIPPED = "SKIPPED"  # not due this tick, or not computable


class ReidReasonCode(str, Enum):
    OK = "OK"
    SCORE_BELOW_THRESHOLD = "SCORE_BELOW_THRESHOLD"
    NO_EMBEDDING = "NO_EMBEDDING"  # empty gallery or an uncroppable detection
    NO_MATCH = "NO_MATCH"  # candidates were scored, none cleared the threshold
    MULTIPLE_CANDIDATES = "MULTIPLE_CANDIDATES"  # more than one candidate cleared it
    # REACQUIRE_AMBIGUITY 開啟時：≥2 個候選過門檻且第一、二名差距 < margin，這一幀不尋回
    AMBIGUOUS = "AMBIGUOUS"
    NOT_DUE = "NOT_DUE"  # verify_interval_s has not elapsed
    NO_SCORER = "NO_SCORER"  # no ReID backend or no frame this tick
    QUALITY_DEFERRED = "QUALITY_DEFERRED"  # rule Q: crop truncated or orientation unknown
    # 延後逾時那一幀以 reacquire 的條件就地核對通過（verify_defer_timeout_action="strict_score"）
    VERIFY_DEFERRED_STRICT_OK = "VERIFY_DEFERRED_STRICT_OK"
    # CLOSE_TRUNC_TOLERANT（預設關閉）：近距離碰上緣的截斷，延後逾時但同一 track 連續，不判跟丟
    CLOSE_TRUNC_HOLD = "CLOSE_TRUNC_HOLD"
    # FOLLOW_SEARCH 的找回條件 a–d 有一項不成立（細節在 events）
    SEARCH_CRITERIA = "SEARCH_CRITERIA"
    # REACQ_EVIDENCE（F1，預設關閉）：分數過門檻但證據／距離／次佳差距有一項不成立（細節在 events）
    REACQ_EVIDENCE = "REACQ_EVIDENCE"
    # CROSS_GUARD（F2，預設關閉）：交錯保護期中，這一拍不找回
    CROSS_GUARD = "CROSS_GUARD"


class GuardReasonCode(str, Enum):
    PASS = "PASS"
    NEW_TRACK = "NEW_TRACK"  # first sighting; nothing to compare against yet
    LATERAL_JUMP = "LATERAL_JUMP"
    DEPTH_JUMP = "DEPTH_JUMP"
    AREA_JUMP = "AREA_JUMP"


class DepthQualityReason(str, Enum):
    OK = "OK"
    UNKNOWN = "UNKNOWN"  # provider does not expose quality metrics (e.g. FakeDepth)
    NO_MEASUREMENT = "NO_MEASUREMENT"  # no distance at all this tick
    ROI_OUT_OF_FRAME = "ROI_OUT_OF_FRAME"
    NO_VALID_PIXELS = "NO_VALID_PIXELS"
    LOW_VALID_RATIO = "LOW_VALID_RATIO"
    HIGH_STDDEV = "HIGH_STDDEV"
    STALE_FRAME = "STALE_FRAME"
    NOT_STARTED = "NOT_STARTED"


def classify_depth_reason(reason: str) -> DepthQualityReason:
    """Map DepthMeasurement's free-text reason to a fixed code, for filtering.

    The text stays as the human-readable detail; this exists so a log consumer
    can group or alert on rejection *kind* without parsing prose.
    """
    if not reason:
        return DepthQualityReason.OK
    text = reason.lower()
    if "outside the frame" in text:
        return DepthQualityReason.ROI_OUT_OF_FRAME
    if "no valid depth pixels" in text:
        return DepthQualityReason.NO_VALID_PIXELS
    if "valid ratio" in text:
        return DepthQualityReason.LOW_VALID_RATIO
    if "stddev" in text:
        return DepthQualityReason.HIGH_STDDEV
    if "stale" in text:
        return DepthQualityReason.STALE_FRAME
    if "poll()" in text or "not started" in text:
        return DepthQualityReason.NOT_STARTED
    return DepthQualityReason.UNKNOWN


# ---------------------------------------------------------------------------
# Per-subsystem diagnostic records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardDiagnostics:
    """One track's physics-guard verdict for this tick."""

    track_id: int
    ok: bool
    codes: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ReidDiagnostics:
    """ReID's contribution to this tick's decision, verify or reacquire."""

    kind: str  # "verify" | "reacquire"
    decision: ReidDecision
    reason: ReidReasonCode
    score: Optional[float] = None
    threshold: Optional[float] = None
    gallery_size: int = 0
    candidates_scored: int = 0


@dataclass(frozen=True)
class DepthDiagnostics:
    """Distance quality for the current target, when the provider exposes it.

    raw/filtered/stddev/valid_* are None when the active DepthProvider does not
    implement `last_measurement` (FakeDepth does not) -- there is nothing false
    to report, so the fields are left absent rather than guessed at.
    """

    track_id: int
    raw_distance_m: Optional[float]
    filtered_distance_m: Optional[float]
    depth_stddev: Optional[float]
    valid_pixel_count: Optional[int]
    valid_ratio: Optional[float]
    roi_type: Optional[str]  # "HIP" | "TORSO" | None
    measurement_valid: bool
    reason: DepthQualityReason = DepthQualityReason.UNKNOWN


@dataclass(frozen=True)
class TargetDiagnostics:
    """Lifecycle of the currently bound target, if any."""

    target_id: Optional[int]
    tracking_age_frames: int
    frames_since_last_seen: int
    last_valid_distance_m: Optional[float]
    candidate_count: int
    selected_candidate_id: Optional[int] = None


@dataclass(frozen=True)
class TransitionDiagnostics:
    """One state edge, with the evidence that caused it."""

    t: float
    from_state: str
    to_state: str
    reason: TransitionReason
    detail: str = ""


@dataclass(frozen=True)
class ControlDiagnostics:
    """Controller internals behind the published command, for tuning.

    `robot_pose` / `target_pose` are the odometry-aware additions: the world
    pose the controller believed it was steering from, and the body-frame
    observation (if any) it just folded into the breadcrumb trail.
    `linear_cmd_clamped` / `angular_cmd_clamped` *are* the final command sent
    -- "clamped" and "final" name the same value; the field keeps its
    original name for compatibility with existing callers and tests.
    """

    target_distance_m: Optional[float]
    distance_error_m: Optional[float]
    heading_error_rad: Optional[float]
    linear_cmd_raw: float
    angular_cmd_raw: float
    linear_cmd_clamped: float
    angular_cmd_clamped: float
    wait_mode: bool
    allow_linear: bool
    allow_angular: bool
    robot_pose: Optional[RobotPose] = None
    target_pose: Optional[TargetObservation] = None


@dataclass(frozen=True)
class StepDiagnostics:
    """Full explanation of one pipeline tick. Requirement 1's snapshot.

    Always built (construction is pure Python, no I/O); whether it gets
    printed or exported is a `LogLevel` decision made by DiagnosticsRecorder,
    not by whether the record exists. `to_dict` / `to_json_line` are the only
    two shapes anything downstream (console, JSONL file, a future replay
    tool) should need.
    """

    timestamp: float
    state: str
    target_id: Optional[int]
    candidate_count: int
    distance_m: Optional[float]
    linear_cmd: float
    angular_cmd: float
    watchdog_tripped: bool
    events: list[str] = field(default_factory=list)
    transition: Optional[TransitionDiagnostics] = None
    target: Optional[TargetDiagnostics] = None
    reid: Optional[ReidDiagnostics] = None
    depth: Optional[DepthDiagnostics] = None
    guards: list[GuardDiagnostics] = field(default_factory=list)
    control: Optional[ControlDiagnostics] = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def to_json_line(self) -> str:
        # default=str is a safety net, not a load-bearing path: every field
        # here is already a plain float/int/str/bool/None/str-Enum.
        return json.dumps(self.to_dict(), default=str)


# ---------------------------------------------------------------------------
# Sink: turns records into console lines and/or a JSONL export
# ---------------------------------------------------------------------------


def _is_notable(step: StepDiagnostics) -> bool:
    """What ERROR level keeps: adverse ticks only, to keep the signal dense."""
    if step.watchdog_tripped:
        return True
    if step.transition is not None and step.transition.to_state in ("LOST", "IDLE"):
        return True
    if any(not g.ok for g in step.guards):
        return True
    if step.reid is not None and step.reid.decision is ReidDecision.REJECTED:
        return True
    if step.depth is not None and not step.depth.measurement_valid:
        return True
    return False


def _format_info(step: StepDiagnostics) -> str:
    dist = f"{step.distance_m:.2f}" if step.distance_m is not None else "-"
    tag = f" [{step.transition.reason.value}]" if step.transition is not None else ""
    watchdog = " WATCHDOG" if step.watchdog_tripped else ""
    return (
        f"[INFO] t={step.timestamp:.3f} state={step.state} target={step.target_id} "
        f"dist={dist} cmd=({step.linear_cmd:.3f},{step.angular_cmd:.3f})"
        f"{tag}{watchdog}"
    )


def _format_debug(step: StepDiagnostics) -> str:
    parts = [_format_info(step).replace("[INFO]", "[DEBUG]", 1)]
    if step.target is not None:
        parts.append(
            f"target(age={step.target.tracking_age_frames} "
            f"unseen={step.target.frames_since_last_seen} "
            f"candidates={step.target.candidate_count})"
        )
    if step.reid is not None:
        score = "-" if step.reid.score is None else f"{step.reid.score:.3f}"
        parts.append(f"reid({step.reid.kind}={step.reid.decision.value}/{step.reid.reason.value} score={score})")
    if step.depth is not None:
        parts.append(
            f"depth(roi={step.depth.roi_type} valid={step.depth.measurement_valid} "
            f"reason={step.depth.reason.value})"
        )
    if step.guards:
        bad = [f"{g.track_id}:{','.join(g.codes)}" for g in step.guards if not g.ok]
        if bad:
            parts.append("guards(" + " ".join(bad) + ")")
    if step.control is not None:
        c = step.control
        parts.append(
            f"ctrl(raw=({c.linear_cmd_raw:.3f},{c.angular_cmd_raw:.3f}) "
            f"err_dist={c.distance_error_m} err_hd={c.heading_error_rad} wait={c.wait_mode})"
        )
        if c.robot_pose is not None:
            p = c.robot_pose
            parts.append(f"robot(x={p.x:.2f},y={p.y:.2f},yaw={p.yaw:.2f})")
    if step.events:
        parts.append("; ".join(step.events))
    return " | ".join(parts)


class DiagnosticsRecorder:
    """Central sink: console printing, JSONL streaming, and an in-memory ring
    buffer, all gated by one `LogLevel`.

    A recorder always exists on a FollowPipeline; at LogLevel.OFF (the
    default) `record()` returns immediately and touches neither stdout nor
    disk, so building one costs nothing for callers who never opt in.
    """

    def __init__(
        self,
        level: LogLevel = LogLevel.OFF,
        export_path: Optional[str] = None,
        buffer_size: int = 500,
        *,
        sink: Optional[TextIO] = None,
    ):
        self.level = level
        self.export_path = export_path
        self._file: Optional[TextIO] = None
        if export_path:
            # Fail at construction, not on the first tick that needed to log.
            self._file = open(export_path, "a", encoding="utf-8")  # noqa: SIM115
        self._sink = sink  # console override, for tests; defaults to print()
        self.history: deque[StepDiagnostics] = deque(maxlen=max(1, buffer_size))

    def record(self, step: StepDiagnostics) -> None:
        if self.level is LogLevel.OFF:
            return
        if self.level is LogLevel.ERROR and not _is_notable(step):
            return

        self.history.append(step)
        if self._file is not None:
            self._file.write(step.to_json_line())
            self._file.write("\n")
            self._file.flush()  # a debug sink favours durability over throughput

        if _LEVEL_ORDER[self.level] >= _LEVEL_ORDER[LogLevel.INFO]:
            line = _format_debug(step) if self.level is LogLevel.DEBUG else _format_info(step)
        else:
            line = _format_info(step)  # ERROR level still prints what it kept
        self._print(line)

    def _print(self, line: str) -> None:
        if self._sink is not None:
            self._sink.write(line + "\n")
        else:
            print(line)

    def export_snapshot(self, path: str) -> int:
        """Dump the in-memory buffer as one JSON array. Returns record count.

        Complements the live JSONL stream: this is a point-in-time snapshot a
        caller can request on demand (e.g. at the end of a debug run) without
        having configured file export up front.
        """
        records = [step.to_dict() for step in self.history]
        Path(path).write_text(json.dumps(records, default=str, indent=2), encoding="utf-8")
        return len(records)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "DiagnosticsRecorder":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def recorder_from_config(config) -> DiagnosticsRecorder:
    """Build a DiagnosticsRecorder from a follow.config.Config instance.

    A tiny factory rather than a Config method: Config stays framework-free
    (plain env-driven values), and this is the one place a raw log_level
    string is parsed into a LogLevel.
    """
    return DiagnosticsRecorder(
        level=LogLevel(config.log_level),
        export_path=config.diagnostics_export_path or None,
        buffer_size=config.diagnostics_buffer_size,
    )


__all__ = [
    "LogLevel",
    "TransitionReason",
    "ReidDecision",
    "ReidReasonCode",
    "GuardReasonCode",
    "DepthQualityReason",
    "classify_depth_reason",
    "GuardDiagnostics",
    "ReidDiagnostics",
    "DepthDiagnostics",
    "TargetDiagnostics",
    "TransitionDiagnostics",
    "ControlDiagnostics",
    "StepDiagnostics",
    "DiagnosticsRecorder",
    "recorder_from_config",
]
