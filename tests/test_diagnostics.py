"""Structured diagnostics: reason codes, level gating, export.

These lock in the "why" layer added on top of the state machine, guards,
control and depth without changing any of their decisions -- every assertion
here is about what gets *reported*, never about a state transition that
wasn't already covered by test_state_machine.py / test_guards.py / etc.
"""

import io
import json

from conftest import FakeScorer, make_person

from follow.config import Config
from follow.control import FollowController
from follow.diagnostics import (
    DiagnosticsRecorder,
    GuardReasonCode,
    LogLevel,
    ReidDecision,
    ReidReasonCode,
    TransitionReason,
    classify_depth_reason,
)
from follow.guards import PhysicsGuard
from follow.pipeline import FollowPipeline
from follow.state_machine import FollowStateMachine
from follow.types import State, StepInput


def bind(sm, frame, config, track_id=1, start_t=0.0, dt=0.1, depth=2.0):
    t = start_t
    for _ in range(config.bind_frames + 1):
        person = make_person(track_id=track_id, gesture=True)
        sm.step(StepInput(now=t, persons=[person], depth={track_id: depth}, frame=frame))
        t += dt
    return t


# --- transitions -------------------------------------------------------

def test_bind_transition_is_reported(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = 0.0
    out = None
    for _ in range(config.bind_frames):
        out = sm.step(StepInput(now=t, persons=[make_person(gesture=True)], depth={1: 2.0}, frame=frame))
        t += 0.1
    assert out.transition is not None
    assert out.transition.reason is TransitionReason.BIND_SUCCESS
    assert out.transition.from_state == "IDLE"
    assert out.transition.to_state == "FOLLOWING"


def test_target_lost_transition_is_reported(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    out = sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    assert out.transition.reason is TransitionReason.TARGET_LOST
    assert out.transition.from_state == "FOLLOWING"
    assert out.transition.to_state == "LOST"


def test_guard_suspicious_transition_is_reported(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1, cx=50)], depth={1: 2.0}, frame=frame))
    assert out.transition.reason is TransitionReason.GUARD_SUSPICIOUS


def test_verify_failed_transition_is_reported(config, frame):
    scorer = FakeScorer(scores={1: 0.50})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += config.verify_interval_s + 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.transition.reason is TransitionReason.VERIFY_FAILED


def test_reacquired_transition_is_reported(config, frame):
    scorer = FakeScorer(scores={1: 0.93})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.transition.reason is TransitionReason.REACQUIRED
    assert out.transition.from_state == "LOST"


def test_lost_timeout_transition_is_reported(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    t += config.lost_timeout_s + 0.1
    out = sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    assert out.transition.reason is TransitionReason.LOST_TIMEOUT
    assert out.transition.to_state == "IDLE"


def test_wait_enter_and_exit_transitions_are_reported(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    depth = 2.0
    out = None
    while sm.state is State.FOLLOWING:
        t += 0.1
        depth -= 0.2
        out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: depth}, frame=frame))
    assert out.transition.reason is TransitionReason.WAIT_ENTER
    assert out.state is State.WAITING

    while sm.state is State.WAITING:
        t += 0.1
        depth += 0.2
        out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: depth}, frame=frame))
    assert out.transition.reason is TransitionReason.WAIT_EXIT
    assert out.state is State.FOLLOWING


def test_transition_is_none_on_a_quiet_tick(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.transition is None


# --- reid ---------------------------------------------------------------

def test_verify_not_due_is_reported(config, frame):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1  # well inside verify_interval_s
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.reid.decision is ReidDecision.SKIPPED
    assert out.reid.reason is ReidReasonCode.NOT_DUE


def test_verify_no_embedding_is_reported(config, frame):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    scorer.return_none = True
    t += config.verify_interval_s + 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.reid.decision is ReidDecision.SKIPPED
    assert out.reid.reason is ReidReasonCode.NO_EMBEDDING


def test_verify_score_below_threshold_is_reported(config, frame):
    scorer = FakeScorer(scores={1: 0.50})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += config.verify_interval_s + 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.reid.decision is ReidDecision.REJECTED
    assert out.reid.reason is ReidReasonCode.SCORE_BELOW_THRESHOLD
    assert out.reid.score == 0.50
    assert out.reid.threshold == config.reid_verify_th


def test_verify_ok_is_reported(config, frame):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += config.verify_interval_s + 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.reid.decision is ReidDecision.ACCEPTED
    assert out.reid.reason is ReidReasonCode.OK
    assert out.reid.gallery_size >= 1


def test_reacquire_no_match_is_reported(config, frame):
    scorer = FakeScorer(scores={1: 0.35})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.reid.kind == "reacquire"
    assert out.reid.decision is ReidDecision.REJECTED
    assert out.reid.reason is ReidReasonCode.NO_MATCH


def test_reacquire_multiple_candidates_is_flagged(config, frame):
    scorer = FakeScorer(scores={1: 0.93, 2: 0.90}, default=0.90)
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    t += 0.1
    persons = [make_person(track_id=1, cx=400), make_person(track_id=2, cx=900)]
    out = sm.step(StepInput(now=t, persons=persons, depth={1: 2.0, 2: 2.0}, frame=frame))
    assert out.reid.decision is ReidDecision.ACCEPTED
    assert out.reid.reason is ReidReasonCode.MULTIPLE_CANDIDATES
    assert out.reid.candidates_scored == 2


# --- guards ---------------------------------------------------------------

def test_guard_diagnostics_cover_every_visible_track(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    persons = [make_person(track_id=1, cx=400), make_person(track_id=2, cx=900)]
    out = sm.step(StepInput(now=t, persons=persons, depth={1: 2.0, 2: 2.0}, frame=frame))
    assert {g.track_id for g in out.guards} == {1, 2}
    assert all(g.ok for g in out.guards)


def test_guard_diagnostics_carry_the_failing_code(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1, cx=50)], depth={1: 2.0}, frame=frame))
    guard = next(g for g in out.guards if g.track_id == 1)
    assert not guard.ok
    assert GuardReasonCode.LATERAL_JUMP.value in guard.codes


def test_guard_verdict_codes_field_does_not_disturb_existing_reasons(config):
    guard = PhysicsGuard(config)
    guard.check(make_person(track_id=1, cx=200), now=0.0, depth=2.0)
    verdict = guard.check(make_person(track_id=1, cx=1100), now=0.05, depth=2.0)
    assert verdict.suspicious
    assert any("lateral" in r for r in verdict.reasons)
    assert GuardReasonCode.LATERAL_JUMP in verdict.codes


# --- target lifecycle -------------------------------------------------------

def test_tracking_age_grows_while_following(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    out = sm.step(StepInput(now=t + 0.1, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    first_age = out.target_diag.tracking_age_frames
    out = sm.step(StepInput(now=t + 0.2, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.target_diag.tracking_age_frames == first_age + 1


def test_tracking_age_starts_at_one_on_the_bind_tick(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = 0.0
    out = None
    for _ in range(config.bind_frames):
        out = sm.step(StepInput(now=t, persons=[make_person(gesture=True)], depth={1: 2.0}, frame=frame))
        t += 0.1
    assert out.state is State.FOLLOWING
    assert out.target_diag.tracking_age_frames == 1
    assert out.target_diag.selected_candidate_id == 1


def test_selected_candidate_id_set_only_on_the_bind_tick(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = 0.0
    out = None
    for _ in range(config.bind_frames):
        out = sm.step(StepInput(now=t, persons=[make_person(gesture=True)], depth={1: 2.0}, frame=frame))
        t += 0.1
    assert out.target_diag.selected_candidate_id == 1

    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.target_diag.selected_candidate_id is None


def test_frames_since_last_seen_grows_during_lost_and_resets_on_reacquire(config, frame):
    scorer = FakeScorer(scores={1: 0.93})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    assert out.target_diag.frames_since_last_seen == 1
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    assert out.target_diag.frames_since_last_seen == 2
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.target_diag.frames_since_last_seen == 0
    assert out.target_diag.tracking_age_frames == 1, "reacquire should restart the tracking session"


def test_last_valid_distance_survives_into_lost(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 3.5}, frame=frame))
    assert out.target_diag.last_valid_distance_m == 3.5
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    assert out.state is State.LOST
    assert out.target_diag.last_valid_distance_m == 3.5, "last known distance should not be erased by LOST"


def test_candidate_count_reflects_visible_persons(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    persons = [make_person(track_id=1, cx=400), make_person(track_id=2, cx=900)]
    out = sm.step(StepInput(now=t, persons=persons, depth={1: 2.0, 2: 2.0}, frame=frame))
    assert out.target_diag.candidate_count == 2


def test_watchdog_tick_still_reports_frozen_target_diagnostics(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += config.watchdog_s + 0.05
    out = sm.step(StepInput(now=t, persons=None, depth={}, frame=frame))
    assert out.watchdog_tripped
    assert out.target_diag is not None
    assert out.target_diag.target_id == 1
    assert out.target_diag.candidate_count == 0


# --- control ----------------------------------------------------------------

def test_control_diagnostics_report_wait_mode(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width * 0.2)
    controller.update(0.0, allow_linear=False, allow_angular=True, target=person, distance_m=0.6)
    diag = controller.last_diagnostics
    assert diag.wait_mode is True
    assert diag.allow_linear is False
    assert diag.linear_cmd_clamped == 0.0


def test_control_diagnostics_report_raw_and_clamped(config):
    controller = FollowController(config)
    person = make_person(cx=config.frame_width / 2)
    controller.update(0.0, True, True, target=person, distance_m=50.0)
    diag = controller.last_diagnostics
    assert diag.linear_cmd_raw >= diag.linear_cmd_clamped
    assert diag.linear_cmd_clamped <= config.max_linear_ms + 1e-9
    assert diag.target_distance_m == 50.0
    assert diag.distance_error_m == 50.0 - config.target_dist_m


def test_control_diagnostics_present_after_stop_and_halt(config):
    controller = FollowController(config)
    controller.stop(0.0)
    assert controller.last_diagnostics is not None
    assert controller.last_diagnostics.linear_cmd_clamped == 0.0

    controller.halt_immediately(1.0)
    assert controller.last_diagnostics.wait_mode is False


# --- depth reason classification --------------------------------------------

def test_classify_depth_reason_maps_known_messages():
    from follow.diagnostics import DepthQualityReason

    assert classify_depth_reason("") is DepthQualityReason.OK
    assert classify_depth_reason("ROI falls outside the frame") is DepthQualityReason.ROI_OUT_OF_FRAME
    assert classify_depth_reason("no valid depth pixels in ROI") is DepthQualityReason.NO_VALID_PIXELS
    assert classify_depth_reason("valid ratio 0.10 < 0.25") is DepthQualityReason.LOW_VALID_RATIO
    assert classify_depth_reason("ROI stddev 1.20 m > 0.5 m") is DepthQualityReason.HIGH_STDDEV
    assert classify_depth_reason("depth frame is stale (2.00s old)") is DepthQualityReason.STALE_FRAME
    assert classify_depth_reason("camera is not started; call start() first") is DepthQualityReason.NOT_STARTED
    assert classify_depth_reason("some new message") is DepthQualityReason.UNKNOWN


# --- pipeline / StepDiagnostics assembly ------------------------------------

def test_step_diagnostics_always_populated_even_at_log_level_off(config, frame, scorer):
    pipeline = FollowPipeline(config=config, scorer=scorer, depth=None)
    result = pipeline.step(StepInput(now=0.0, persons=[], depth={}, frame=frame))
    assert result.diagnostics is not None
    assert result.diagnostics.state == "IDLE"


def test_recorder_off_writes_nothing(config, frame, scorer):
    sink = io.StringIO()
    recorder = DiagnosticsRecorder(level=LogLevel.OFF, sink=sink)
    pipeline = FollowPipeline(config=config, scorer=scorer, depth=None, recorder=recorder)
    pipeline.step(StepInput(now=0.0, persons=[], depth={}, frame=frame))
    assert sink.getvalue() == ""
    assert len(recorder.history) == 0


def test_recorder_info_prints_one_line_per_tick(config, frame, scorer):
    sink = io.StringIO()
    recorder = DiagnosticsRecorder(level=LogLevel.INFO, sink=sink)
    pipeline = FollowPipeline(config=config, scorer=scorer, depth=None, recorder=recorder)
    for i in range(5):
        pipeline.step(StepInput(now=i * 0.1, persons=[], depth={}, frame=frame))
    lines = [l for l in sink.getvalue().splitlines() if l]
    assert len(lines) == 5
    assert all(l.startswith("[INFO]") for l in lines)


def test_recorder_error_level_keeps_only_notable_ticks(config, frame, scorer):
    sink = io.StringIO()
    recorder = DiagnosticsRecorder(level=LogLevel.ERROR, sink=sink)
    sm_scorer = FakeScorer()
    pipeline = FollowPipeline(config=config, scorer=sm_scorer, depth=None, recorder=recorder)

    t = 0.0
    for _ in range(config.bind_frames + 1):
        pipeline.step(StepInput(now=t, persons=[make_person(gesture=True)], depth={1: 2.0}, frame=frame))
        t += 0.1
    # Quiet following ticks: nothing notable, ERROR level should stay silent.
    t += 0.1
    pipeline.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert sink.getvalue() == "", "a clean FOLLOWING tick is not an error"

    # Target vanishes: LOST is notable.
    t += 0.1
    pipeline.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    assert "state=LOST" in sink.getvalue()


def test_jsonl_export_round_trips(config, frame, scorer, tmp_path):
    path = tmp_path / "diag.jsonl"
    recorder = DiagnosticsRecorder(level=LogLevel.INFO, export_path=str(path), sink=io.StringIO())
    pipeline = FollowPipeline(config=config, scorer=scorer, depth=None, recorder=recorder)
    for i in range(3):
        pipeline.step(StepInput(now=i * 0.1, persons=[], depth={}, frame=frame))
    recorder.close()

    lines = path.read_text().splitlines()
    assert len(lines) == 3
    records = [json.loads(l) for l in lines]
    assert records[0]["state"] == "IDLE"
    assert set(records[0]) >= {"timestamp", "state", "target_id", "guards", "control"}


def test_export_snapshot_dumps_the_buffer(config, frame, scorer, tmp_path):
    recorder = DiagnosticsRecorder(level=LogLevel.DEBUG, buffer_size=10, sink=io.StringIO())
    pipeline = FollowPipeline(config=config, scorer=scorer, depth=None, recorder=recorder)
    for i in range(4):
        pipeline.step(StepInput(now=i * 0.1, persons=[], depth={}, frame=frame))

    out_path = tmp_path / "snapshot.json"
    count = recorder.export_snapshot(str(out_path))
    assert count == 4
    data = json.loads(out_path.read_text())
    assert len(data) == 4
    assert data[-1]["state"] == "IDLE"


def test_history_buffer_is_bounded(config, frame, scorer):
    recorder = DiagnosticsRecorder(level=LogLevel.INFO, buffer_size=3, sink=io.StringIO())
    pipeline = FollowPipeline(config=config, scorer=scorer, depth=None, recorder=recorder)
    for i in range(10):
        pipeline.step(StepInput(now=i * 0.1, persons=[], depth={}, frame=frame))
    assert len(recorder.history) == 3


def test_step_diagnostics_to_json_line_is_valid_json(config, frame, scorer):
    pipeline = FollowPipeline(config=config, scorer=scorer, depth=None)
    result = pipeline.step(StepInput(now=0.0, persons=[], depth={}, frame=frame))
    parsed = json.loads(result.diagnostics.to_json_line())
    assert parsed["state"] == "IDLE"


def test_log_level_off_is_the_config_default():
    assert Config().log_level == "OFF"


def test_invalid_log_level_is_rejected():
    import os

    import pytest

    old = os.environ.get("LOG_LEVEL")
    os.environ["LOG_LEVEL"] = "VERBOSE"
    try:
        with pytest.raises(ValueError):
            Config()
    finally:
        if old is None:
            os.environ.pop("LOG_LEVEL", None)
        else:
            os.environ["LOG_LEVEL"] = old
