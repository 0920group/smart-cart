"""尋回歧義拒絕（REACQUIRE_AMBIGUITY，預設關閉）。

≥2 個非可疑候選同時過 reid_reacquire_th、且第一名減第二名 < margin：這一幀不尋回，維持 LOST；
連續模糊 ≥ hold_s 轉 IDLE。旗標關閉時行為與加入之前相同（照舊取最高分）。
"""
from dataclasses import replace

import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.diagnostics import ReidDecision, ReidReasonCode, TransitionReason
from follow.state_machine import FollowStateMachine
from follow.types import State, StepInput


def bind(sm, frame, config, track_id=1, t=0.0, dt=0.1):
    for _ in range(config.bind_frames + 1):
        sm.step(StepInput(now=t, persons=[make_person(track_id=track_id, gesture=True)],
                          depth={track_id: 2.0}, frame=frame))
        t += dt
    return t


def lose(sm, frame, t):
    out = sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    assert out.state is State.LOST
    return t + 0.1


def two(frame, t, ids=(7, 8)):
    persons = [make_person(track_id=ids[0], cx=400.0), make_person(track_id=ids[1], cx=900.0)]
    return StepInput(now=t, persons=persons, depth={ids[0]: 2.0, ids[1]: 2.2}, frame=frame)


@pytest.fixture
def amb_config(config):
    return replace(config, reacquire_ambiguity=True)


def test_defaults_are_off():
    c = Config()
    assert c.reacquire_ambiguity is False
    assert c.reacquire_ambiguity_margin == 0.05
    assert c.reacquire_ambiguity_hold_s == 2.0


def test_env_reads_flag(monkeypatch):
    monkeypatch.setenv("REACQUIRE_AMBIGUITY", "1")
    monkeypatch.setenv("REACQUIRE_AMBIGUITY_MARGIN", "0.08")
    monkeypatch.setenv("REACQUIRE_AMBIGUITY_HOLD_S", "3")
    c = Config()
    assert (c.reacquire_ambiguity, c.reacquire_ambiguity_margin, c.reacquire_ambiguity_hold_s) == (True, 0.08, 3.0)


def test_config_rejects_bad_values(config):
    with pytest.raises(ValueError):
        replace(config, reacquire_ambiguity_margin=-0.1)
    with pytest.raises(ValueError):
        replace(config, reacquire_ambiguity_hold_s=0.0)


def test_single_candidate_reacquires_normally(amb_config, frame):
    sm = FollowStateMachine(amb_config, scorer=FakeScorer(scores={7: 0.91, 8: 0.30}))
    t = lose(sm, frame, bind(sm, frame, amb_config))
    out = sm.step(two(frame, t))
    assert out.state is State.FOLLOWING and out.target_id == 7
    assert not any("REACQUIRE_AMBIGUOUS" in e for e in out.events)


def test_two_above_threshold_within_margin_holds_lost(amb_config, frame):
    sm = FollowStateMachine(amb_config, scorer=FakeScorer(scores={7: 0.91, 8: 0.89}))
    t = lose(sm, frame, bind(sm, frame, amb_config))
    out = sm.step(two(frame, t))
    assert out.state is State.LOST and out.target_id == 1      # 不尋回：仍是舊目標、LOST
    assert not out.allow_linear and not out.allow_angular
    assert out.reid.decision is ReidDecision.REJECTED and out.reid.reason is ReidReasonCode.AMBIGUOUS
    ev = [e for e in out.events if e.startswith("REACQUIRE_AMBIGUOUS")]
    assert len(ev) == 1
    assert "hold" in ev[0] and "top1=0.910" in ev[0] and "top2=0.890" in ev[0] and "n_above=2" in ev[0]


def test_gap_at_or_above_margin_takes_top1(amb_config, frame):
    sm = FollowStateMachine(amb_config, scorer=FakeScorer(scores={7: 0.95, 8: 0.85}))
    t = lose(sm, frame, bind(sm, frame, amb_config))
    out = sm.step(two(frame, t))
    assert out.state is State.FOLLOWING and out.target_id == 7
    assert out.reid.reason is ReidReasonCode.MULTIPLE_CANDIDATES      # 既有的標記照舊


def test_second_below_threshold_is_not_ambiguous(amb_config, frame):
    """第二名再接近，只要沒過尋回門檻就不算模糊（規格：兩個都要過門檻）。"""
    sm = FollowStateMachine(amb_config, scorer=FakeScorer(scores={7: 0.82, 8: 0.79}))
    t = lose(sm, frame, bind(sm, frame, amb_config))
    out = sm.step(two(frame, t))
    assert out.state is State.FOLLOWING and out.target_id == 7


def test_suspicious_candidate_is_excluded(amb_config, frame):
    """物理檢查判可疑的候選不參與（沿用 _try_reacquire 的既有略過）。"""
    sm = FollowStateMachine(amb_config, scorer=FakeScorer(scores={7: 0.91, 8: 0.90}))
    t = lose(sm, frame, bind(sm, frame, amb_config))
    sm.guard.check = (lambda p, now, d=None, _orig=sm.guard.check:
                      type("V", (), {"suspicious": p.track_id == 8, "ok": p.track_id != 8,
                                     "codes": [], "reasons": []})())
    out = sm.step(two(frame, t))
    assert out.state is State.FOLLOWING and out.target_id == 7


def test_continuous_ambiguity_past_hold_goes_idle(amb_config, frame):
    scorer = FakeScorer(scores={7: 0.91, 8: 0.90})
    sm = FollowStateMachine(amb_config, scorer=scorer)
    t = lose(sm, frame, bind(sm, frame, amb_config))
    t0 = t
    out = None
    while t - t0 < amb_config.reacquire_ambiguity_hold_s - 1e-9:
        out = sm.step(two(frame, t))
        assert out.state is State.LOST
        t += 0.1
    out = sm.step(two(frame, t))
    assert out.state is State.IDLE and out.target_id is None
    assert out.transition.reason is TransitionReason.REACQUIRE_AMBIGUOUS
    assert any(e.startswith("REACQUIRE_AMBIGUOUS to_idle") for e in out.events)
    assert scorer.sample_count == 0, "轉 IDLE 要清掉舊目標的 gallery"


def test_a_clear_tick_restarts_the_hold_timer(amb_config, frame):
    sm = FollowStateMachine(amb_config, scorer=FakeScorer(scores={7: 0.91, 8: 0.90}))
    t = lose(sm, frame, bind(sm, frame, amb_config))
    for _ in range(15):                           # 1.5 s 模糊
        assert sm.step(two(frame, t)).state is State.LOST
        t += 0.1
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))   # 一拍沒人：不模糊
    t += 0.1
    for _ in range(15):                           # 再 1.5 s，從頭算，不到 2.0 s
        assert sm.step(two(frame, t)).state is State.LOST
        t += 0.1


def test_flag_off_keeps_old_behaviour(config, frame):
    sm = FollowStateMachine(config, scorer=FakeScorer(scores={7: 0.91, 8: 0.90}))
    t = lose(sm, frame, bind(sm, frame, config))
    out = sm.step(two(frame, t))
    assert out.state is State.FOLLOWING and out.target_id == 7
    assert out.reid.reason is ReidReasonCode.MULTIPLE_CANDIDATES
    assert not any("REACQUIRE_AMBIGUOUS" in e for e in out.events)


def test_flag_off_and_on_agree_when_unambiguous(config, amb_config, frame):
    """沒有模糊的情境，開關兩邊逐拍輸出相同。"""
    def run(cfg):
        sm = FollowStateMachine(cfg, scorer=FakeScorer(scores={1: 0.93, 7: 0.40}))
        t = lose(sm, frame, bind(sm, frame, cfg))
        outs = []
        for i in range(30):
            persons = [make_person(track_id=7, cx=300.0)] + ([make_person(track_id=1)] if i > 5 else [])
            o = sm.step(StepInput(now=t, persons=persons, depth={1: 2.0, 7: 2.5}, frame=frame))
            outs.append((o.state, o.target_id, tuple(o.events)))
            t += 0.1
        return outs
    assert run(config) == run(amb_config)


def test_tracker_id_swap_goes_through_reacquire(amb_config, frame):
    """FOLLOWING 中目標換了 ID：既有程式先進 LOST，新 ID 走尋回驗證（含歧義），不直接沿用。"""
    sm = FollowStateMachine(amb_config, scorer=FakeScorer(scores={1: 0.93, 21: 0.91, 22: 0.90}))
    t = bind(sm, frame, amb_config)
    out = sm.step(two(frame, t, ids=(21, 22)))      # 目標 1 不見，出現兩個新 ID
    assert out.state is State.LOST
    out = sm.step(two(frame, t + 0.1, ids=(21, 22)))
    assert out.state is State.LOST and out.reid.reason is ReidReasonCode.AMBIGUOUS


def test_strict_check_on_timeout_also_rejects_ambiguity(amb_config):
    """延後逾時的就地核對（strict_score）用同一條規則：分不開就不通過、照舊進 LOST。"""
    import numpy as np
    from follow.pipeline import FollowPipeline
    frame = np.zeros((720, 1280, 3), np.uint8)
    for amb, expect in ((False, State.FOLLOWING), (True, State.LOST)):
        cfg = replace(amb_config, reacquire_ambiguity=amb, verify_defer_timeout_action="strict_score")
        pipe = FollowPipeline(config=cfg, scorer=FakeScorer(scores={1: 0.91, 2: 0.90}))
        other = make_person(track_id=2, cx=300.0)
        seq = ([make_person(gesture=True) for _ in range(cfg.bind_frames + 1)]
               + [make_person(track_id=1, cy=210.0, h=420.0) for _ in range(45)])   # 上緣截斷
        hit = None
        for i, p in enumerate(seq):
            persons = [p, other]
            r = pipe.step(StepInput(now=i * 0.1, persons=persons,
                                    depth={q.track_id: 2.0 for q in persons}, frame=frame))
            if any("verify deferred" in e and "->" in e for e in r.events):
                hit = r
                break
        assert hit is not None and hit.state is expect
        assert any("strict: ambiguous" in e for e in hit.events) is amb
