"""verify 的品質閘（規則 Q）與它的時間上限。

依據在 docs/b0_findings.md 第 6 節：三次 VERIFY_FAILED 裡有兩次是拿截斷或
朝向判不出來的 crop 去比對。延後比對的代價是一段不核對身份的空窗，所以
一定要有上限，超過就當作核對失敗。
"""
from dataclasses import replace

import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.diagnostics import ReidDecision, ReidReasonCode, TransitionReason
from follow.reid import is_truncated, orientation, verify_defer_reason
from follow.state_machine import FollowStateMachine
from follow.types import Person, State, StepInput


def front_person(**kw):
    """make_person 預設是 nose=0 的背面；把鼻子點亮就是正面。"""
    p = make_person(**kw)
    p.keypoints[0] = (p.center[0], p.bbox[1] + 10.0, 0.9)
    return p


def unknown_person(**kw):
    """雙肩看不清、鼻子也不夠亮：front 與 back 都不成立，但頭還看得到。"""
    p = make_person(**kw)
    p.keypoints[1] = (p.center[0] - 5.0, p.bbox[1] + 10.0, 0.9)  # 左眼可見
    p.keypoints[0][2] = 0.4       # nose 介於 0.3 與 0.5 之間
    p.keypoints[5][2] = 0.2       # 雙肩不可見
    p.keypoints[6][2] = 0.2
    return p


def truncated_person(**kw):
    p = make_person(**kw)
    p.keypoints[:, 2] = 0.1       # 頭與雙肩都不可見
    return p


# --- 純函式 -------------------------------------------------------------

def test_orientation_matches_analysis_g1_rule():
    assert orientation(front_person()) == "front"
    assert orientation(make_person()) == "back"     # 雙肩可見、nose 0
    assert orientation(unknown_person()) == "unknown"


def test_truncation_covers_both_branches():
    assert is_truncated(truncated_person()) is True
    touching = make_person(cy=210.0, h=420.0)       # y1 = 0
    assert touching.bbox[1] == pytest.approx(0.0)
    assert is_truncated(touching) is True
    assert is_truncated(make_person()) is False
    assert is_truncated(Person(track_id=1, bbox=(0, 100, 50, 400), keypoints=None)) is None


def test_defer_reason():
    assert verify_defer_reason(make_person()) is None          # 背面、完整
    assert verify_defer_reason(front_person()) is None         # 正面、完整
    assert verify_defer_reason(truncated_person()) == "truncated"
    assert verify_defer_reason(make_person(cy=210.0, h=420.0)) == "truncated"
    assert verify_defer_reason(unknown_person()) == "orientation_unknown"
    assert verify_defer_reason(Person(track_id=1, bbox=(0, 100, 50, 400),
                                      keypoints=None)) == "no_keypoints"


# --- 狀態機 -------------------------------------------------------------

def drive(sm, frame, persons_at, depth=2.0, dt=0.1, start_t=0.0):
    """依序餵入 persons_at 列出的 Person，回傳每一步的 StateOutput。"""
    outs, t = [], start_t
    for person in persons_at:
        outs.append(sm.step(StepInput(now=t, persons=[person],
                                      depth={person.track_id: depth}, frame=frame)))
        t += dt
    return outs


def bind_then(sm, frame, config, tail, dt=0.1):
    gesture = [make_person(gesture=True) for _ in range(config.bind_frames + 1)]
    return drive(sm, frame, gesture + tail, dt=dt)


def test_truncated_crop_defers_instead_of_scoring(config, frame):
    scorer = FakeScorer(scores={1: 0.10})     # 一旦真的比對就會失敗
    sm = FollowStateMachine(config, scorer=scorer)
    # 綁定後撐過一個 verify 間隔，再餵截斷的畫面
    tail = [truncated_person() for _ in range(12)]
    outs = bind_then(sm, frame, config, tail, dt=0.15)
    assert outs[-1].state is State.FOLLOWING, "截斷的畫面不該用來判定失敗"
    deferred = [o for o in outs if o.reid is not None
                and o.reid.reason is ReidReasonCode.QUALITY_DEFERRED]
    assert deferred, "應該記錄延後"
    assert deferred[0].reid.decision is ReidDecision.SKIPPED


def test_orientation_unknown_defers(config, frame):
    scorer = FakeScorer(scores={1: 0.10})
    sm = FollowStateMachine(config, scorer=scorer)
    outs = bind_then(sm, frame, config, [unknown_person() for _ in range(12)], dt=0.15)
    assert outs[-1].state is State.FOLLOWING
    assert any(o.reid is not None and o.reid.reason is ReidReasonCode.QUALITY_DEFERRED
               for o in outs)


@pytest.mark.parametrize("maker", [make_person, front_person])
def test_complete_crop_is_not_deferred(config, frame, maker):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(config, scorer=scorer)
    outs = bind_then(sm, frame, config, [maker() for _ in range(20)], dt=0.15)
    assert all(o.reid is None or o.reid.reason is not ReidReasonCode.QUALITY_DEFERRED
               for o in outs)
    assert outs[-1].state is State.FOLLOWING


def test_first_good_frame_after_deferral_verifies_immediately(config, frame):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(config, scorer=scorer)
    bind_then(sm, frame, config, [])           # 綁定，最後一幀在 t = 0.8
    t_due = 0.8 + config.verify_interval_s     # 這之後 verify 才算輪到

    a = sm.step(StepInput(now=t_due + 0.1, persons=[truncated_person()],
                          depth={1: 2.0}, frame=frame))
    b = sm.step(StepInput(now=t_due + 0.2, persons=[truncated_person()],
                          depth={1: 2.0}, frame=frame))
    for out in (a, b):
        assert out.reid.reason is ReidReasonCode.QUALITY_DEFERRED
        assert out.reid.decision is ReidDecision.SKIPPED

    # 第三幀品質恢復，距離上一次 verify 還不到 verify_interval_s，
    # 但延後中的比對要立刻補做，不必再等一個間隔。
    good = sm.step(StepInput(now=t_due + 0.3, persons=[make_person()],
                             depth={1: 2.0}, frame=frame))
    assert good.reid.decision is ReidDecision.ACCEPTED, "品質恢復的那一幀就要補做 verify"
    assert good.reid.reason is ReidReasonCode.OK
    assert t_due + 0.3 - (t_due + 0.2) < config.verify_interval_s


def test_deferring_past_the_limit_enters_lost_with_its_own_reason(config, frame):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(config, scorer=scorer)
    # dt 0.5 s，連續截斷：第一次延後之後超過 verify_quality_max_defer_s 2.0 s
    tail = [truncated_person() for _ in range(10)]
    outs = bind_then(sm, frame, config, tail, dt=0.5)
    trans = [o.transition for o in outs if o.transition is not None]
    reasons = [t.reason for t in trans]
    assert TransitionReason.VERIFY_DEFERRED_TIMEOUT in reasons
    assert TransitionReason.VERIFY_FAILED not in reasons, "分數從來沒有被算過"
    idx = reasons.index(TransitionReason.VERIFY_DEFERRED_TIMEOUT)
    assert trans[idx].to_state == State.LOST.value


def test_gate_off_restores_previous_behaviour(config, frame):
    """關掉閘門時，截斷的畫面照樣拿去比對，分數不夠就 VERIFY_FAILED。"""
    off = replace(config, verify_quality_gate=False)
    scorer = FakeScorer(scores={1: 0.10})
    sm = FollowStateMachine(off, scorer=scorer)
    outs = bind_then(sm, frame, off, [truncated_person() for _ in range(12)], dt=0.15)
    reasons = [o.transition.reason for o in outs if o.transition is not None]
    assert TransitionReason.VERIFY_FAILED in reasons
    assert TransitionReason.VERIFY_DEFERRED_TIMEOUT not in reasons
    assert all(o.reid is None or o.reid.reason is not ReidReasonCode.QUALITY_DEFERRED
               for o in outs)


def test_defaults(config):
    assert config.verify_quality_gate is True
    assert config.verify_quality_max_defer_s == pytest.approx(2.0)
