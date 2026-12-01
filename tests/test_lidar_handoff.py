"""項目 2：光達接手的條件、放棄、回到畫面重新驗證、不加 gallery、預設關閉。"""
import math
from dataclasses import replace

import numpy as np

from follow.config import Config
from follow.diagnostics import ReidDecision, ReidDiagnostics, ReidReasonCode, TransitionDiagnostics, TransitionReason
from follow.lidar_track import (ABORT_LOST, ABORT_NO_START, ABORT_SECOND, ABORT_TIME, ABORT_TRAVEL, LidarHandoff, StaticMap, TrackParams,
                                eligible_reason, person_candidates, person_near_track)
from follow.los import ScanSnapshot
from follow.pipeline import FollowPipeline
from follow.state_machine import StateOutput
from follow.types import Person, State, StepInput


def leg(cx, cy, n=4, w=0.1):
    return [(cx - w / 2 + i * w / (n - 1), cy) for i in range(n)]


def person(cx, cy):
    return leg(cx - 0.12, cy) + leg(cx + 0.12, cy)


def test_two_legs_merge_into_one_person():
    st = StaticMap(0.1, 6.0)
    c = person_candidates(person(1.0, 1.0), st, TrackParams())
    assert len(c) == 1 and c[0][2] == 2 and abs(c[0][0] - 1.0) < 0.05


def test_occluded_leg_still_tracks_one_leg():
    c = person_candidates(leg(1.0, 1.0), StaticMap(0.1, 6.0), TrackParams())
    assert len(c) == 1 and c[0][2] == 1


def test_wall_is_not_a_person():
    wall = [(x * 0.03, 2.0) for x in range(60)]
    assert person_candidates(wall, StaticMap(0.1, 6.0), TrackParams()) == []


def test_static_filter_after_seen_long_enough_but_not_target():
    st = StaticMap(0.1, 6.0)
    box = leg(2.0, 2.0)
    for k in range(10):
        st.add(k * 0.1, box)
    assert person_candidates(box, st, TrackParams()) == []
    # 站著不動的目標：追蹤位置附近不過濾
    assert len(person_candidates(box, st, TrackParams(), keep_near=(2.0, 2.0))) == 1


def _track(steps, start=(1.0, 0.0), prm=None, t0=0.0, dt=0.1):
    h = LidarHandoff(prm or TrackParams())
    h.begin(t0, start)
    for i, pts in enumerate(steps):
        h.observe(t0 + (i + 1) * dt, pts)
        if not h.active:
            break
    return h


def test_tracks_walking_person():
    h = _track([person(1.0 + 0.03 * k, 0.0) for k in range(30)])
    assert h.active and abs(h.pos[0] - 1.9) < 0.15 and len(h.track) == 30


def test_abort_when_start_has_no_match():
    assert _track([person(3.0, 0.0)]).reason == ABORT_NO_START


def test_abort_when_second_person_near():
    h = _track([person(1.0, 0.0), person(1.03, 0.0) + person(1.8, 0.0)])
    assert not h.active and h.reason == ABORT_SECOND


def test_far_person_does_not_abort():
    h = _track([person(1.0, 0.0), person(1.03, 0.0) + person(3.5, 0.0)])
    assert h.active


def test_does_not_jump_to_far_cluster():
    """追到一半人不見了、遠處出現另一團：不能跳過去，連續配對不到就放棄。"""
    steps = [person(1.0, 0.0)] + [person(2.5, 0.0)] * 8
    h = _track(steps)
    assert not h.active and h.reason == ABORT_LOST and abs(h.pos[0] - 1.0) < 0.1


def test_abort_time_and_travel():
    assert _track([person(1.0, 0.0)] * 40, prm=TrackParams(max_handoff_s=2.0)).reason == ABORT_TIME
    assert _track([person(1.0 + 0.05 * k, 0.0) for k in range(40)], prm=TrackParams(max_travel_m=1.0)).reason == ABORT_TRAVEL


def test_only_visibility_losses_are_eligible():
    assert eligible_reason("TARGET_LOST") and eligible_reason("VERIFY_DEFERRED_TIMEOUT")
    assert not eligible_reason("VERIFY_FAILED") and not eligible_reason("GUARD_SUSPICIOUS")


def test_person_near_track_gate():
    g, m = math.radians(15.0), 0.8
    assert person_near_track(0.1, 2.0, 2.2, 0.0, g, m)
    assert not person_near_track(0.5, 2.0, 2.2, 0.0, g, m)
    assert not person_near_track(0.1, 3.5, 2.2, 0.0, g, m)
    assert person_near_track(0.1, None, 2.2, 0.0, g, m)


# --- pipeline ------------------------------------------------------------------------------
class FakeSM:
    """回傳預先排好的輸出；記錄收到的 persons。"""

    verify_deferred = False

    def __init__(self):
        self.next = None
        self.seen = []

    def step(self, inp):
        self.seen.append(list(inp.persons or []))
        return self.next


class Odo:
    def get_pose(self, now):
        from follow.geometry import RobotPose
        return RobotPose(0.0, 0.0, 0.0, now)


def _scan_of(pts, age=0.01):
    n = 720
    ranges = [float("inf")] * n
    for x, y in pts:
        lx = x + 0.025
        i = int(round(math.degrees(math.atan2(y, lx)) * 2)) % n
        ranges[i] = min(ranges[i], math.hypot(lx, y))
    return ScanSnapshot(0.0, math.radians(0.5), ranges, age)


def _out(state, tr=None, reid=None, target_id=1, distance=None, person=None):
    o = StateOutput(state=state, target_id=target_id, target=person, distance_m=distance, watchdog_tripped=False,
                    allow_linear=state is State.FOLLOWING, allow_angular=state in (State.FOLLOWING, State.WAITING), events=[])
    o.transition = tr
    o.reid = reid
    return o


def _pipe(scan_box, **kw):
    cfg = replace(Config(), control_mode="breadcrumb", lidar_handoff=True, max_linear_ms=0.15, **kw)
    p = FollowPipeline(config=cfg, odometry=Odo(), scan_provider=lambda: scan_box["s"])
    p.state_machine = FakeSM()
    return p


def _follow(p, t, b_deg, d=1.5, score=0.9):
    """一拍 FOLLOWING：人在 b_deg、驗證通過。"""
    b = math.radians(b_deg)
    tgt = Person(track_id=1, bbox=(0.0, 0.0, 1.0, 1.0))
    p.state_machine.next = _out(State.FOLLOWING, person=tgt, distance=d,
                                reid=ReidDiagnostics(kind="verify", decision=ReidDecision.ACCEPTED, reason=ReidReasonCode.OK, score=score))
    return p.step(StepInput(now=t, persons=[tgt], depth={1: d}, bearings={1: b}, frame=None))


def _lost(p, t, reason=TransitionReason.TARGET_LOST):
    tr = TransitionDiagnostics(t=t, from_state="FOLLOWING", to_state="LOST", reason=reason, detail="")
    p.state_machine.next = _out(State.LOST, tr=tr)
    return p.step(StepInput(now=t, persons=[], depth={}, bearings={}, frame=None))


def _world(d, b_deg):
    return d * math.cos(math.radians(b_deg)), d * math.sin(math.radians(b_deg))


def test_pipeline_off_by_default_no_handoff():
    assert Config().lidar_handoff is False
    assert FollowPipeline(config=replace(Config(), control_mode="breadcrumb")).handoff is None
    # 開關開了但沒有 /scan：也沒有
    assert FollowPipeline(config=replace(Config(), lidar_handoff=True)).handoff is None


def test_begin_only_from_edge_with_good_score():
    box = {"s": _scan_of(person(*_world(1.5, -35.0)))}
    p = _pipe(box)
    _follow(p, 0.0, -35.0)
    r = _lost(p, 0.1)
    assert p.handoff.active and any("HANDOFF begin" in e for e in r.events)
    # 接手時低速、朝人轉
    p.state_machine.next = _out(State.LOST)
    r = p.step(StepInput(now=0.2, persons=[], depth={}, bearings={}, frame=None))
    assert r.command.linear_x <= 0.10 + 1e-9 and r.command.angular_z < 0.0


def test_no_begin_on_verify_failed_or_center_or_low_score():
    box = {"s": _scan_of(person(*_world(1.5, -35.0)))}
    p = _pipe(box)
    _follow(p, 0.0, -35.0)
    _lost(p, 0.1, TransitionReason.VERIFY_FAILED)
    assert not p.handoff.active and "VERIFY_FAILED" in p.handoff.reason
    p = _pipe(box)
    _follow(p, 0.0, -5.0)
    _lost(p, 0.1)
    assert not p.handoff.active and "邊緣" in p.handoff.reason
    p = _pipe(box)
    _follow(p, 0.0, -35.0, score=0.70)
    _lost(p, 0.1)
    assert not p.handoff.active and "分數" in p.handoff.reason


def test_abort_stops_car_on_stale_scan():
    box = {"s": _scan_of(person(*_world(1.5, -35.0)))}
    p = _pipe(box)
    _follow(p, 0.0, -35.0)
    _lost(p, 0.1)
    assert p.handoff.active
    box["s"] = _scan_of(person(*_world(1.5, -35.0)), age=2.0)
    p.state_machine.next = _out(State.LOST)
    r = p.step(StepInput(now=0.2, persons=[], depth={}, bearings={}, frame=None))
    assert not p.handoff.active and p.handoff.reason == "scan過期" and r.command.linear_x == 0.0 and r.command.angular_z == 0.0


def test_only_person_near_track_reaches_state_machine():
    """回到畫面：只有光達追的位置附近的人才交給狀態機找回，門檻由狀態機決定，沒有放寬。"""
    box = {"s": _scan_of(person(*_world(1.5, -35.0)))}
    p = _pipe(box)
    _follow(p, 0.0, -35.0)
    _lost(p, 0.1)
    near = Person(track_id=5, bbox=(0.0, 0.0, 1.0, 1.0))
    far = Person(track_id=6, bbox=(0.0, 0.0, 1.0, 1.0))
    p.state_machine.next = _out(State.LOST)
    p.step(StepInput(now=0.2, persons=[near, far], depth={5: 1.5, 6: 1.5},
                     bearings={5: math.radians(-34.0), 6: math.radians(20.0)}, frame=None))
    assert [q.track_id for q in p.state_machine.seen[-1]] == [5]


def test_handoff_never_enrolls():
    """接手期間 pipeline 不呼叫 scorer：gallery 不會變。"""
    class Scorer:
        calls = 0

        def enroll(self, *a, **k):
            Scorer.calls += 1
            return True

        def score(self, *a, **k):
            return 0.95

        def reset(self):
            pass
    box = {"s": _scan_of(person(*_world(1.5, -35.0)))}
    cfg = replace(Config(), control_mode="breadcrumb", lidar_handoff=True, max_linear_ms=0.15)
    p = FollowPipeline(config=cfg, odometry=Odo(), scan_provider=lambda: box["s"], scorer=Scorer())
    p.state_machine = FakeSM()
    _follow(p, 0.0, -35.0)
    _lost(p, 0.1)
    for k in range(5):
        p.state_machine.next = _out(State.LOST)
        p.step(StepInput(now=0.2 + k * 0.1, persons=[], depth={}, bearings={}, frame=np.zeros((2, 2, 3), dtype=np.uint8)))
    assert p.handoff.active and Scorer.calls == 0


def test_reacquire_threshold_unchanged_by_config_validation():
    import pytest
    with pytest.raises(ValueError):
        replace(Config(), handoff_min_score=0.5)


def test_write_rows_field_only_when_on(tmp_path):
    from follow.lidar_track import HANDOFF_FIELDS
    from follow.runner import CSV_FIELDS, write_rows
    path = write_rows(str(tmp_path), [])
    assert not set(HANDOFF_FIELDS) & set(open(path).readline().strip().split(","))
    assert set(CSV_FIELDS) <= set(open(write_rows(str(tmp_path), [], HANDOFF_FIELDS)).readline().strip().split(","))
