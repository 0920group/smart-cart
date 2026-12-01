"""延後核對逾時時就地以 reacquire 的條件核對（verify_defer_timeout_action）。

預設 "lost" 的行為與加入這個設定之前相同；"strict_score" 只在延後達到
verify_quality_max_defer_s 的那一幀計分一次，條件與 _try_reacquire 相同。
"""
from dataclasses import replace

import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.diagnostics import ReidDecision, ReidReasonCode, TransitionReason
from follow.pipeline import FollowPipeline
from follow.types import State, StepInput

DT = 0.1


def top_cut(track_id=1, cx=640.0):
    """bbox 上緣貼著畫面頂端（y1 = 0）、關鍵點都看得到：規則 Q 判為 truncated。"""
    return make_person(track_id=track_id, cx=cx, cy=210.0, h=420.0)


def cfg(action):
    return Config(bind_rule="r0", enroll_phase=False, verify_defer_timeout_action=action)


def run(config, scorer, tail, depth=2.0, frame=None, others=()):
    """綁定（r0 手勢）後餵 tail；others 是每一幀一起出現的其他人。回傳 StepResult 清單。"""
    import numpy as np
    frame = np.zeros((720, 1280, 3), np.uint8) if frame is None else frame
    pipe = FollowPipeline(config=config, scorer=scorer)
    seq = [make_person(gesture=True) for _ in range(config.bind_frames + 1)] + list(tail)
    results, t = [], 0.0
    for p in seq:
        persons = [p, *others]
        results.append(pipe.step(StepInput(now=t, persons=persons,
                                           depth={q.track_id: depth for q in persons},
                                           frame=frame)))
        t += DT
    return results


def timeout_index(results):
    for i, r in enumerate(results):
        if any("verify deferred" in e and "->" in e for e in r.events):
            return i
    return None


def test_config_rejects_unknown_action():
    with pytest.raises(ValueError):
        Config(verify_defer_timeout_action="maybe")
    assert Config().verify_defer_timeout_action == "lost"


def test_strict_pass_keeps_following_and_does_not_enroll():
    scorer = FakeScorer(scores={1: 0.85})
    results = run(cfg("strict_score"), scorer, [top_cut() for _ in range(45)])
    i = timeout_index(results)
    assert i is not None
    r = results[i]
    assert r.state is State.FOLLOWING
    assert any("strict 0.850 ok" in e for e in r.events)
    reid = r.diagnostics.reid
    assert reid.decision is ReidDecision.ACCEPTED
    assert reid.reason is ReidReasonCode.VERIFY_DEFERRED_STRICT_OK
    assert reid.threshold == 0.80
    assert r.command.linear_x > 0.0, "速度不能歸零"
    assert all(x.state is State.FOLLOWING for x in results[i:])
    # gallery 張數：綁定那一張之後，截斷畫面一張都沒有收進去
    assert scorer.enrolled == 1
    assert scorer.enroll_sources == ["bind"]


def test_strict_pass_resets_timer_so_next_check_is_one_cycle_later():
    scorer = FakeScorer(scores={1: 0.85})
    results = run(cfg("strict_score"), scorer, [top_cut() for _ in range(90)])
    checks = [k for k, r in enumerate(results) if any("strict" in e for e in r.events)]
    assert len(checks) >= 2
    # 計時器重設：下一次在 verify_interval（1.5 s）＋延後窗（2.0 s）之後，不提前。
    # 兩個比較各自可能因浮點累加多等一拍，所以上限放寬兩拍。
    gap = (checks[1] - checks[0]) * DT
    assert 3.5 - 1e-9 <= gap <= 3.5 + 2 * DT + 1e-9


def test_strict_below_threshold_goes_lost_like_before():
    scorer = FakeScorer(scores={1: 0.79})
    results = run(cfg("strict_score"), scorer, [top_cut() for _ in range(45)])
    r = results[timeout_index(results)]
    assert r.state is State.LOST
    assert r.diagnostics.transition.reason is TransitionReason.VERIFY_DEFERRED_TIMEOUT
    assert r.command.linear_x == 0.0 and r.command.angular_z == 0.0
    assert any("strict 0.790 < 0.8" in e for e in r.events)
    assert r.diagnostics.reid.decision is ReidDecision.REJECTED


def test_strict_without_score_goes_lost():
    scorer = FakeScorer(scores={1: 0.95})

    class NoneAfterBind(FakeScorer):
        def score(self, frame, person):
            return None

    s = NoneAfterBind(scores={1: 0.95})
    results = run(cfg("strict_score"), s, [top_cut() for _ in range(45)])
    r = results[timeout_index(results)]
    assert r.state is State.LOST
    assert any("strict: no score" in e for e in r.events)
    del scorer


def test_strict_is_not_looser_than_reacquire_when_someone_scores_higher():
    """另一個人分數更高時，reacquire 這一幀會選那個人，所以就地核對不通過、照舊進 LOST。"""
    scorer = FakeScorer(scores={1: 0.85, 2: 0.90})
    other = make_person(track_id=2, cx=300.0)
    results = run(cfg("strict_score"), scorer, [top_cut() for _ in range(45)], others=[other])
    r = results[timeout_index(results)]
    assert r.state is State.LOST
    assert any("strict: track 2 0.900 > target 0.850" in e for e in r.events)


def test_waiting_path_uses_the_same_logic():
    scorer = FakeScorer(scores={1: 0.85})
    results = run(cfg("strict_score"), scorer, [top_cut() for _ in range(45)], depth=0.7)
    i = timeout_index(results)
    assert results[i - 1].state is State.WAITING
    assert results[i].state is State.WAITING
    assert any("strict 0.850 ok" in e for e in results[i].events)


@pytest.mark.parametrize("score", [0.85, 0.10])
def test_lost_action_is_unchanged(score):
    """預設 "lost"：分數多少都不會就地計分，事件、狀態與加入設定之前相同。"""
    scorer = FakeScorer(scores={1: score})
    results = run(cfg("lost"), scorer, [top_cut() for _ in range(45)])
    r = results[timeout_index(results)]
    assert r.state is State.LOST
    assert r.events[0].startswith("verify deferred 2.0") and r.events[0].endswith(
        "(truncated) -> treat as failure")
    assert r.events[1] == "-> LOST (verification deferred past 2.0s)"
    assert len(r.events) == 2
    reid = r.diagnostics.reid
    assert (reid.decision, reid.reason, reid.score) == (
        ReidDecision.REJECTED, ReidReasonCode.QUALITY_DEFERRED, None)
    assert reid.threshold == 0.75
    # 預設 Config 與明確指定 "lost" 完全相同
    default = run(replace(cfg("lost"), verify_defer_timeout_action="lost"),
                  FakeScorer(scores={1: score}), [top_cut() for _ in range(45)])
    assert [x.events for x in default] == [x.events for x in results]
    assert [x.state for x in default] == [x.state for x in results]
