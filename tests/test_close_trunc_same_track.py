"""近距離截斷不判跟丟（CLOSE_TRUNC_TOLERANT）與同 track 較低找回門檻（REACQ_SAME_TRACK_THRESH）。
皆預設關閉；條件不成立時照原規則（track 換號、物理檢查失敗、距離 ≥ 1.2 m、截斷原因不是碰上緣）。
"""
from dataclasses import replace

import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.diagnostics import TransitionReason
from follow.state_machine import FollowStateMachine
from follow.types import State, StepInput
from test_follow_search import DT, _repeat, bind, empty, seen


def test_defaults_and_env(monkeypatch, config):
    c = Config()
    assert c.close_trunc_tolerant is False and c.reacq_same_track_thresh is None and c.close_trunc_dist_m == 1.2
    monkeypatch.setenv("CLOSE_TRUNC_TOLERANT", "1")
    monkeypatch.setenv("REACQ_SAME_TRACK_THRESH", "0.76")
    c = Config()
    assert c.close_trunc_tolerant and c.reacq_same_track_thresh == 0.76
    with pytest.raises(ValueError):
        replace(config, reacq_same_track_thresh=0.70)      # 低於 verify 門檻不允許


# --- CLOSE_TRUNC_TOLERANT ---------------------------------------------------------------
def top_trunc(t, frame, *, tid=1, dist=0.9, cx=640.0, armed=False):
    """bbox 碰畫面上緣（y1 = 0）的近距離目標。"""
    return seen(t, frame, tid=tid, dist=dist, cx=cx, cy=360.0, h=720.0)


@pytest.fixture
def tcfg(config):
    return replace(config, close_trunc_tolerant=True)


TALL = {"cy": 360.0, "h": 720.0}      # 綁定時就用同樣大小的框，避免面積跳動觸發物理檢查


def _bound_then_trunc(cfg, frame, make, n=40, scores=None, **pk):
    sm = FollowStateMachine(cfg, scorer=FakeScorer(scores=scores or {1: 0.95}))
    t = bind(sm, frame, cfg, dist=0.9, **pk)
    outs = []
    for _ in range(n):
        outs.append(sm.step(make(t)))
        t += DT
    return sm, outs, t


def test_close_trunc_same_track_never_lost(tcfg, frame):
    sm, outs, t = _bound_then_trunc(tcfg, frame, lambda tt: top_trunc(tt, frame), **TALL)
    assert all(o.state in (State.FOLLOWING, State.WAITING) for o in outs)
    assert any(e.startswith("CLOSE_TRUNC hold") for o in outs for e in o.events)
    assert outs[-1].allow_angular
    # 截斷解除：下一個合格幀立刻核對
    out = sm.step(seen(t, frame, dist=0.9, cy=380.0, h=680.0))
    assert out.reid.kind == "verify" and out.reid.score == pytest.approx(0.95)
    assert any(e.startswith("CLOSE_TRUNC release") for e in out.events)


def test_close_trunc_flag_off_goes_lost(config, frame):
    sm, outs, t = _bound_then_trunc(config, frame, lambda tt: top_trunc(tt, frame), **TALL)
    reasons = [o.transition.reason for o in outs if o.transition is not None]
    assert TransitionReason.VERIFY_DEFERRED_TIMEOUT in reasons


def test_close_trunc_far_target_uses_original_rule(tcfg, frame):
    sm, outs, t = _bound_then_trunc(tcfg, frame, lambda tt: top_trunc(tt, frame, dist=1.3), **TALL)
    reasons = [o.transition.reason for o in outs if o.transition is not None]
    assert TransitionReason.VERIFY_DEFERRED_TIMEOUT in reasons


def test_close_trunc_track_change_goes_lost(tcfg, frame):
    sm = FollowStateMachine(tcfg, scorer=FakeScorer(scores={1: 0.95, 2: 0.95}))
    t = bind(sm, frame, tcfg, dist=0.9, **TALL)
    for _ in range(10):
        sm.step(top_trunc(t, frame))
        t += DT
    out = sm.step(top_trunc(t, frame, tid=2))       # track 換號：照原規則（目標不見 → LOST）
    assert out.state is State.LOST and out.transition.reason is TransitionReason.TARGET_LOST


def test_close_trunc_physics_failure_goes_lost(tcfg, frame):
    sm = FollowStateMachine(tcfg, scorer=FakeScorer(scores={1: 0.95}))
    t = bind(sm, frame, tcfg, dist=0.9, **TALL)
    for _ in range(25):
        sm.step(top_trunc(t, frame))
        t += DT
    out = sm.step(top_trunc(t, frame, cx=1100.0))   # 橫向跳 460 px：物理檢查判可疑
    assert out.state is State.LOST and out.transition.reason is TransitionReason.GUARD_SUSPICIOUS


def test_close_trunc_shoulders_hidden_not_top_edge_uses_original_rule(tcfg, frame):
    """截斷原因不是碰上緣（頭肩關鍵點都看不到）：不放寬。"""
    def hidden(tt):
        inp = seen(tt, frame, dist=0.9)
        p = inp.persons[0]
        p.keypoints[:, 2] = 0.0
        return inp
    sm, outs, t = _bound_then_trunc(tcfg, frame, hidden)
    reasons = [o.transition.reason for o in outs if o.transition is not None]
    assert TransitionReason.VERIFY_DEFERRED_TIMEOUT in reasons


# --- REACQ_SAME_TRACK_THRESH ------------------------------------------------------------
@pytest.fixture
def same_cfg(config):
    return replace(config, reacq_same_track_thresh=0.75)


def _lost_with_target_visible(cfg, frame, scores):
    scorer = FakeScorer(scores=scores)
    sm = FollowStateMachine(cfg, scorer=scorer)
    t = bind(sm, frame, cfg)
    scorer.scores[1] = 0.70                     # 核對失敗（目標仍在畫面）
    out = None
    for _ in range(40):
        out = sm.step(seen(t, frame))
        t += DT
        if out.state is State.LOST:
            break
    assert out.state is State.LOST and out.transition.reason is TransitionReason.VERIFY_FAILED
    return sm, scorer, t


def test_same_track_lower_threshold_reacquires(same_cfg, frame):
    sm, scorer, t = _lost_with_target_visible(same_cfg, frame, {1: 0.95})
    scorer.scores[1] = 0.77
    out = sm.step(seen(t, frame))
    assert out.state is State.FOLLOWING and out.target_id == 1
    assert any(e.startswith("reacquire same-track 1") for e in out.events)


def test_same_track_not_continuous_uses_normal_threshold(same_cfg, frame):
    sm, scorer, t = _lost_with_target_visible(same_cfg, frame, {1: 0.95})
    scorer.scores[1] = 0.77
    sm.step(empty(t, frame))                    # 中斷一拍
    out, t = _repeat(sm, lambda tt: seen(tt, frame), t + DT, 5)
    assert out.state is State.LOST


def test_same_track_needs_margin_over_second(same_cfg, frame):
    sm, scorer, t = _lost_with_target_visible(same_cfg, frame, {1: 0.95, 9: 0.75})
    scorer.scores[1] = 0.77

    def both(tt):
        return StepInput(now=tt, persons=[make_person(track_id=1), make_person(track_id=9, cx=1000.0)],
                         depth={1: 2.0, 9: 2.5}, frame=frame)
    out = sm.step(both(t))
    assert out.state is State.LOST              # 0.77 − 0.75 < 0.05


def test_same_track_unset_is_original_behaviour(config, frame):
    sm, scorer, t = _lost_with_target_visible(config, frame, {1: 0.95})
    scorer.scores[1] = 0.79
    out, t = _repeat(sm, lambda tt: seen(tt, frame), t, 3)
    assert out.state is State.LOST
