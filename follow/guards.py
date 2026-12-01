"""Layer 1 of the three-layer defence: physical consistency.

Cheap per-track sanity checks that run before any ReID work. A track whose
apparent motion exceeds what a human body can do is far more likely to be an ID
swap onto a different person than a real movement, so the state machine treats a
suspicious verdict on the target as grounds to drop to LOST.

Note the asymmetry: these checks can only ever raise suspicion. They never
confirm identity -- that is ReID's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .config import Config
from .diagnostics import GuardReasonCode
from .types import Person


@dataclass
class GuardVerdict:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    # Machine-readable twin of `reasons`, one code per entry plus PASS/NEW_TRACK
    # when there's nothing to report. `reasons` stays free text for humans and
    # is unchanged by this field's presence.
    codes: list[GuardReasonCode] = field(default_factory=list)

    @property
    def suspicious(self) -> bool:
        return not self.ok


@dataclass
class _TrackHistory:
    t: float
    cx: float
    cy: float
    area: float
    depth: Optional[float]


class PhysicsGuard:
    """Per-track frame-to-frame plausibility."""

    def __init__(self, config: Config):
        self.config = config
        self._history: dict[int, _TrackHistory] = {}

    def reset(self, track_id: Optional[int] = None) -> None:
        if track_id is None:
            self._history.clear()
        else:
            self._history.pop(track_id, None)

    def check(self, person: Person, now: float, depth: Optional[float] = None) -> GuardVerdict:
        cfg = self.config
        cx, cy = person.center
        prev = self._history.get(person.track_id) if person.track_id is not None else None
        current = _TrackHistory(t=now, cx=cx, cy=cy, area=person.area, depth=depth)

        if person.track_id is not None:
            self._history[person.track_id] = current

        # First sighting of a track: nothing to compare against, so not suspicious.
        if prev is None:
            return GuardVerdict(ok=True, codes=[GuardReasonCode.NEW_TRACK])

        dt = now - prev.t
        if dt <= 0:
            # Same tick or clock went backwards; no usable rate.
            return GuardVerdict(ok=True, codes=[GuardReasonCode.PASS])

        reasons: list[str] = []
        codes: list[GuardReasonCode] = []

        lateral_frac = abs(cx - prev.cx) / max(1.0, float(cfg.frame_width))
        if lateral_frac / dt > cfg.max_lateral_frac_per_s:
            reasons.append(
                f"lateral jump {lateral_frac / dt:.2f} frame-widths/s "
                f"> {cfg.max_lateral_frac_per_s}"
            )
            codes.append(GuardReasonCode.LATERAL_JUMP)

        if depth is not None and prev.depth is not None:
            depth_rate = abs(depth - prev.depth) / dt
            if depth_rate > cfg.max_human_speed_ms:
                reasons.append(
                    f"depth jump {depth_rate:.2f} m/s > {cfg.max_human_speed_ms}"
                )
                codes.append(GuardReasonCode.DEPTH_JUMP)

        if prev.area > 0 and person.area > 0:
            ratio = max(person.area / prev.area, prev.area / person.area)
            # Convert to a per-second growth rate so short dt is not punished.
            if (ratio - 1.0) / dt > cfg.max_area_ratio_per_s:
                reasons.append(
                    f"area ratio {(ratio - 1.0) / dt:.2f}/s > {cfg.max_area_ratio_per_s}"
                )
                codes.append(GuardReasonCode.AREA_JUMP)

        return GuardVerdict(ok=not reasons, reasons=reasons, codes=codes or [GuardReasonCode.PASS])
