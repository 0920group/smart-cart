import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.state_machine import FollowStateMachine, wrist_above_shoulder
from follow.types import State, StepInput


def bind(sm, frame, config, track_id=1, start_t=0.0, dt=0.1, depth=2.0):
    """Drive the gesture long enough to bind, return the time after binding."""
    t = start_t
    for _ in range(config.bind_frames + 1):
        person = make_person(track_id=track_id, gesture=True)
        sm.step(StepInput(now=t, persons=[person], depth={track_id: depth}, frame=frame))
        t += dt
    return t


def test_gesture_detection_requires_confident_keypoints():
    raised = make_person(gesture=True)
    assert wrist_above_shoulder(raised, 0.5)

    lowered = make_person(gesture=False)
    assert not wrist_above_shoulder(lowered, 0.5)

    # Wrist is raised but the detector is unsure: must not count.
    unsure = make_person(gesture=True)
    unsure.keypoints[9][2] = 0.1
    unsure.keypoints[10][2] = 0.1
    assert not wrist_above_shoulder(unsure, 0.5)

    assert not wrist_above_shoulder(make_person(gesture=True).__class__(
        track_id=1, bbox=(0, 0, 10, 10), conf=0.9, keypoints=None), 0.5)


def test_idle_to_following_needs_sustained_gesture(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = 0.0
    for _ in range(config.bind_frames - 1):
        out = sm.step(StepInput(now=t, persons=[make_person(gesture=True)],
                                depth={1: 2.0}, frame=frame))
        assert out.state is State.IDLE, "bound before the streak was long enough"
        t += 0.1

    out = sm.step(StepInput(now=t, persons=[make_person(gesture=True)],
                            depth={1: 2.0}, frame=frame))
    assert out.state is State.FOLLOWING
    assert out.target_id == 1
    assert scorer.enrolled >= 1, "gallery should be seeded at binding"


def test_gesture_streak_resets_when_hand_drops(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = 0.0
    for _ in range(config.bind_frames - 1):
        sm.step(StepInput(now=t, persons=[make_person(gesture=True)], depth={1: 2.0}, frame=frame))
        t += 0.1
    sm.step(StepInput(now=t, persons=[make_person(gesture=False)], depth={1: 2.0}, frame=frame))
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(gesture=True)], depth={1: 2.0}, frame=frame))
    assert out.state is State.IDLE


def test_nearest_person_wins_when_two_gesture(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = 0.0
    for _ in range(config.bind_frames + 1):
        persons = [make_person(track_id=1, cx=400, gesture=True),
                   make_person(track_id=2, cx=900, gesture=True)]
        out = sm.step(StepInput(now=t, persons=persons, depth={1: 3.0, 2: 1.5}, frame=frame))
        t += 0.1
    assert out.state is State.FOLLOWING
    assert out.target_id == 2, "should bind the closer of the two gesturing people"


def test_following_to_lost_when_target_disappears(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    out = sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    assert out.state is State.LOST


def test_following_to_lost_on_failed_verification(config, frame):
    scorer = FakeScorer(scores={1: 0.50})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    # Advance past the verification interval.
    t += config.verify_interval_s + 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.state is State.LOST
    assert any("verify" in e for e in out.events)


def test_verification_passes_keeps_following(config, frame):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += config.verify_interval_s + 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.state is State.FOLLOWING


def test_uncomputable_verification_is_not_a_failure(config, frame):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    scorer.return_none = True
    t += config.verify_interval_s + 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.state is State.FOLLOWING, "unscoreable frame must not be treated as a mismatch"


def test_lost_to_following_on_reacquire(config, frame):
    scorer = FakeScorer(scores={1: 0.93, 7: 0.35})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    assert sm.step(StepInput(now=t, persons=[], depth={}, frame=frame)).state is State.LOST

    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=7)], depth={7: 2.0}, frame=frame))
    assert out.state is State.LOST, "a stranger must not reacquire"

    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.state is State.FOLLOWING
    assert out.target_id == 1


def test_reacquire_requires_reacquire_threshold_not_verify(config, frame):
    """Score between the two thresholds must not be enough to come back."""
    between = (config.reid_verify_th + config.reid_reacquire_th) / 2
    scorer = FakeScorer(scores={1: between})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.state is State.LOST


def test_lost_to_idle_on_timeout(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.1
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))

    t += config.lost_timeout_s + 0.1
    out = sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    assert out.state is State.IDLE
    assert out.target_id is None
    assert scorer.sample_count == 0, "gallery must be cleared when returning to IDLE"


def approach(sm, frame, t, target_depth, start_depth=2.0, dt=0.1, step_m=0.2, track_id=1):
    """Walk the target in/out gradually so the physics guard stays satisfied."""
    depth = start_depth
    while abs(depth - target_depth) > 1e-9:
        depth = max(target_depth, depth - step_m) if depth > target_depth else min(
            target_depth, depth + step_m
        )
        t += dt
        out = sm.step(
            StepInput(now=t, persons=[make_person(track_id=track_id)],
                      depth={track_id: depth}, frame=frame)
        )
    return t, out


def test_following_to_waiting_and_back_with_hysteresis(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)

    t, out = approach(sm, frame, t, target_depth=config.wait_enter_dist_m - 0.1)
    assert out.state is State.WAITING

    # Between enter and exit thresholds: must stay WAITING, not chatter.
    mid = (config.wait_enter_dist_m + config.wait_exit_dist_m) / 2
    t, out = approach(sm, frame, t, target_depth=mid, start_depth=config.wait_enter_dist_m - 0.1)
    assert out.state is State.WAITING

    t, out = approach(sm, frame, t, target_depth=config.wait_exit_dist_m + 0.1, start_depth=mid)
    assert out.state is State.FOLLOWING


def test_waiting_still_drops_to_lost_when_target_gone(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t, out = approach(sm, frame, t, target_depth=0.5)
    assert out.state is State.WAITING
    t += 0.1
    assert sm.step(StepInput(now=t, persons=[], depth={}, frame=frame)).state is State.LOST


def test_watchdog_trips_on_missing_perception(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)

    t += config.watchdog_s + 0.05
    out = sm.step(StepInput(now=t, persons=None, depth={}, frame=frame))
    assert out.watchdog_tripped
    assert out.state is State.FOLLOWING, "watchdog must not by itself change state"

    # Perception returns: watchdog clears, binding intact.
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert not out.watchdog_tripped
    assert out.state is State.FOLLOWING
    assert out.target_id == 1


def test_watchdog_not_tripped_within_grace(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += config.watchdog_s / 2
    out = sm.step(StepInput(now=t, persons=None, depth={}, frame=frame))
    assert not out.watchdog_tripped


def test_short_stall_does_not_look_like_target_loss(config, frame, scorer):
    """A dropped frame is not an empty scene; state must survive it."""
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    for _ in range(2):
        t += 0.05
        out = sm.step(StepInput(now=t, persons=None, depth={}, frame=frame))
        assert out.state is State.FOLLOWING
        assert out.target_id == 1


def test_empty_scene_is_distinct_from_a_stall(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += 0.05
    assert sm.step(StepInput(now=t, persons=None, depth={}, frame=frame)).state is State.FOLLOWING
    t += 0.05
    assert sm.step(StepInput(now=t, persons=[], depth={}, frame=frame)).state is State.LOST


def test_prolonged_stall_keeps_binding_but_zeroes_output(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    t += config.watchdog_s * 4
    out = sm.step(StepInput(now=t, persons=None, depth={}, frame=frame))
    assert out.watchdog_tripped
    assert out.state is State.FOLLOWING
    assert not out.allow_linear and not out.allow_angular


def test_physics_guard_suspicion_drops_to_lost(config, frame, scorer):
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    # Teleport across the frame in one tick.
    t += 0.1
    out = sm.step(StepInput(now=t, persons=[make_person(track_id=1, cx=50)],
                            depth={1: 2.0}, frame=frame))
    assert out.state is State.LOST
    assert any("physics guard" in e for e in out.events)


def test_config_rejects_inverted_hysteresis():
    import os
    from follow.config import Config as C

    old = os.environ.get("WAIT_EXIT_DIST_M")
    os.environ["WAIT_EXIT_DIST_M"] = "0.5"  # below the default enter of 0.8
    try:
        with pytest.raises(ValueError):
            C()
    finally:
        if old is None:
            os.environ.pop("WAIT_EXIT_DIST_M", None)
        else:
            os.environ["WAIT_EXIT_DIST_M"] = old
