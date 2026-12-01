"""找回與綁定修正 F1／F2／F3（follow/reacq_guard.py，皆預設關閉）。

F1 REACQ_EVIDENCE：一般找回要同一 track 的分數證據（consec／mean）、距離範圍、次佳差距。
F2 CROSS_GUARD：目標在和別人重疊時消失 → 保護期（不找回、車停）→ 依等速推估位置選人。
F3 BIND_TOLERANT：綁定手勢容許短暫中斷。
旗標關閉時逐拍輸出與原本相同。
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.diagnostics import ReidReasonCode
from follow.geometry import RobotPose
from follow.reacq_guard import (CrossGuard, CrossGuardParams, GestureWindow, ScoreEvidence, dedup,
                                is_duplicate)
from follow.state_machine import FollowStateMachine
from follow.types import State, StepInput
from test_bind_rule import r3_person

DT = 0.07
POSE = RobotPose(x=0.0, y=0.0, yaw=0.0, timestamp=0.0)


def pose(t):
    return replace(POSE, timestamp=t)


def bind(sm, frame, config, t=0.0, track_id=1, depth=3.0):
    for _ in range(config.bind_frames + 1):
        sm.step(StepInput(now=t, persons=[make_person(track_id=track_id, gesture=True)],
                          depth={track_id: depth}, frame=frame, bearings={track_id: 0.0}, robot_pose=pose(t)))
        t += DT
    assert sm.state is State.FOLLOWING
    return t


def snapshot(out):
    return (out.state, out.target_id, tuple(out.events),
            None if out.transition is None else (out.transition.reason, out.transition.detail),
            None if out.reid is None else (out.reid.kind, out.reid.decision, out.reid.reason, out.reid.score,
                                           out.reid.threshold, out.reid.candidates_scored))


# ---------------------------------------------------------------------------- 設定
def test_defaults_are_off():
    c = Config()
    assert (c.reacq_evidence, c.cross_guard, c.bind_tolerant, c.covisible_exclude) == (False, False, False, False)
    assert (c.reacq_evidence_mode, c.reacq_evidence_k, c.reacq_max_m) == ("consec", 3, 4.0)
    assert (c.cross_guard_hold_s, c.cross_guard_max_s) == (1.5, 5.0)
    assert (c.bind_window_s, c.bind_max_gap_s, c.search_reacq_max_m, c.dup_contain_ratio) == (1.5, 0.3, 4.0, 0.0)


def test_env_reads_flags(monkeypatch):
    for k, v in (("REACQ_EVIDENCE", "1"), ("REACQ_EVIDENCE_MODE", "mean"), ("REACQ_EVIDENCE_K", "2"),
                 ("REACQ_MAX_M", "4.5"), ("SEARCH_REACQ_MAX_M", "5"), ("CROSS_GUARD", "1"),
                 ("CROSS_GUARD_HOLD_S", "1.0"), ("CROSS_GUARD_MAX_S", "4"), ("BIND_TOLERANT", "1"),
                 ("BIND_WINDOW_S", "2.0"), ("BIND_MAX_GAP_S", "0.2")):
        monkeypatch.setenv(k, v)
    c = Config()
    assert (c.reacq_evidence, c.reacq_evidence_mode, c.reacq_evidence_k, c.reacq_max_m) == (True, "mean", 2, 4.5)
    assert (c.search_reacq_max_m, c.cross_guard, c.cross_guard_hold_s, c.cross_guard_max_s) == (5.0, True, 1.0, 4.0)
    assert (c.bind_tolerant, c.bind_window_s, c.bind_max_gap_s) == (True, 2.0, 0.2)


def test_config_rejects_bad_values(config):
    for kw in ({"reacq_evidence_mode": "median"}, {"reacq_evidence_k": 0}, {"reacq_max_m": 0.5},
               {"cross_guard_max_s": 0.0}, {"cross_guard_hold_s": -1.0}, {"bind_window_s": 0.5},
               {"bind_max_gap_s": -0.1}):
        with pytest.raises(ValueError):
            replace(config, **kw)


# ---------------------------------------------------------------------------- 旗標關閉＝原本行為
def _scenario(config, frame):
    """綁定 → 另一人從旁邊重疊 → 目標消失 → 旁人單幀過門檻。回傳逐拍快照。"""
    scorer = FakeScorer(scores={1: 0.9, 14: 0.82})
    sm = FollowStateMachine(config, scorer=scorer)
    snaps = []
    t = 0.0
    for _ in range(config.bind_frames + 1):
        snaps.append(snapshot(sm.step(StepInput(now=t, persons=[make_person(track_id=1, gesture=True)],
                                                depth={1: 3.0}, frame=frame, bearings={1: 0.0}))))
        t += DT
    for i in range(5):
        persons = [make_person(track_id=1), make_person(track_id=14, cx=500.0 + 20 * i)]
        snaps.append(snapshot(sm.step(StepInput(now=t, persons=persons, depth={1: 3.0, 14: 2.0}, frame=frame,
                                                bearings={1: 0.0, 14: 0.1}))))
        t += DT
    for _ in range(4):
        snaps.append(snapshot(sm.step(StepInput(now=t, persons=[make_person(track_id=14, cx=620.0)],
                                                depth={14: 2.0}, frame=frame, bearings={14: 0.0}))))
        t += DT
    return snaps


def test_flags_off_outputs_identical_and_objects_absent(config, frame):
    sm = FollowStateMachine(config, scorer=FakeScorer())
    assert sm._evidence is None and sm._cross is None and sm._gesture_win is None
    assert sm.cross_guard_active is False
    base = _scenario(config, frame)
    # 新參數改了但旗標沒開：輸出不變
    tuned = replace(config, reacq_evidence_k=5, reacq_max_m=9.0, cross_guard_hold_s=3.0, bind_window_s=3.0)
    assert _scenario(tuned, frame) == base
    # 原本行為：消失後第二拍就以單幀 0.82 認了旁人
    assert any("reacquired track 14" in e for s in base for e in s[2])


# ---------------------------------------------------------------------------- F1
def test_score_evidence_modes():
    ev = ScoreEvidence("consec", 3)
    for s in (0.72, 0.82, 0.69):
        ev.update([14], {14: s})
    assert not ev.ok(14, 0.8)
    for s in (0.82, 0.85, 0.81):
        ev.update([14], {14: s})
    assert ev.ok(14, 0.8)
    ev.update([], {})                       # 一拍不在畫面 → 紀錄清掉
    assert ev.count(14) == 0
    m = ScoreEvidence("mean", 3)
    for s in (0.78, 0.84, 0.81):            # 平均 0.81、最後一次過
        m.update([1], {1: s})
    assert m.ok(1, 0.8)
    m.update([1], {1: 0.79})                # 最後一次沒過
    assert not m.ok(1, 0.8)
    m2 = ScoreEvidence("mean", 3)
    m2.update([1], {1: 0.9})
    assert not m2.ok(1, 0.8)                # 不滿 K 次
    m2.update([1], {})                      # 在畫面但這一拍沒分數：保留、不新增
    assert m2.count(1) == 1


def _lost_with(sm, frame, t, scorer, seq, track=14, depth=2.0, extra=None):
    """目標 1 消失；之後每拍給 track 的分數序列 seq。回傳 (outs, t)。"""
    outs = [sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))]
    assert outs[0].state is State.LOST
    t += DT
    for s in seq:
        scorer.scores[track] = s
        persons = [make_person(track_id=track)]
        d = {track: depth}
        if extra:
            persons.append(make_person(track_id=extra[0], cx=1000.0))
            scorer.scores[extra[0]] = extra[1]
            d[extra[0]] = 2.5
        outs.append(sm.step(StepInput(now=t, persons=persons, depth=d, frame=frame)))
        t += DT
    return outs, t


def test_f1_blocks_single_frame_spike_193418_type(config, frame):
    cfg = replace(config, reacq_evidence=True)
    scorer = FakeScorer(scores={1: 0.9})
    sm = FollowStateMachine(cfg, scorer=scorer)
    t = bind(sm, frame, cfg)
    outs, t = _lost_with(sm, frame, t, scorer, [0.5, 0.721, 0.819, 0.689, 0.701, 0.643])
    assert all(o.state is State.LOST for o in outs)
    rej = [o for o in outs if o.reid is not None and o.reid.reason is ReidReasonCode.REACQ_EVIDENCE]
    assert len(rej) == 1 and "evidence=fail" in rej[0].events[0]
    # 旗標關閉時同一序列第二拍就認了
    scorer2 = FakeScorer(scores={1: 0.9})
    sm2 = FollowStateMachine(config, scorer=scorer2)
    t2 = bind(sm2, frame, config)
    outs2, _ = _lost_with(sm2, frame, t2, scorer2, [0.5, 0.721, 0.819])
    assert outs2[-1].state is State.FOLLOWING and outs2[-1].target_id == 14


@pytest.mark.parametrize("mode,k,seq,accept_at", [
    # 序列第一個分數那一拍，重新出現的 track 會被物理檢查排除、不計分（既有行為），所以前面多放一個
    ("consec", 3, [0.0, 0.85, 0.86, 0.84], 4),
    ("consec", 2, [0.0, 0.70, 0.85, 0.86], 4),
    ("mean", 3, [0.0, 0.79, 0.84, 0.82], 4),
    ("mean", 3, [0.0, 0.70, 0.84, 0.82, 0.86], 5),
])
def test_f1_accepts_after_k_scores(config, frame, mode, k, seq, accept_at):
    cfg = replace(config, reacq_evidence=True, reacq_evidence_mode=mode, reacq_evidence_k=k)
    scorer = FakeScorer(scores={1: 0.9})
    sm = FollowStateMachine(cfg, scorer=scorer)
    t = bind(sm, frame, cfg)
    outs, _ = _lost_with(sm, frame, t, scorer, seq, track=1)
    states = [o.state for o in outs]
    assert states.index(State.FOLLOWING) == accept_at


def test_f1_distance_and_margin(config, frame):
    cfg = replace(config, reacq_evidence=True, reacq_evidence_k=2)
    scorer = FakeScorer(scores={1: 0.9})
    sm = FollowStateMachine(cfg, scorer=scorer)
    t = bind(sm, frame, cfg)
    outs, t = _lost_with(sm, frame, t, scorer, [0.9, 0.9, 0.9], track=1, depth=4.3)
    assert all(o.state is State.LOST for o in outs) and "dist=fail(4.30)" in outs[-1].events[0]
    # 放寬 REACQ_MAX_M 就過
    cfg2 = replace(cfg, reacq_max_m=4.5)
    scorer = FakeScorer(scores={1: 0.9})
    sm = FollowStateMachine(cfg2, scorer=scorer)
    t = bind(sm, frame, cfg2)
    outs, t = _lost_with(sm, frame, t, scorer, [0.9, 0.9, 0.9], track=1, depth=4.3)
    assert outs[-1].state is State.FOLLOWING
    # 第二人分數差 < 0.05 → 不認
    scorer = FakeScorer(scores={1: 0.9})
    sm = FollowStateMachine(cfg, scorer=scorer)
    t = bind(sm, frame, cfg)
    outs, t = _lost_with(sm, frame, t, scorer, [0.85, 0.85, 0.85], track=1, extra=(9, 0.82))
    assert all(o.state is State.LOST for o in outs) and "margin=fail" in outs[-1].events[0]
    # 沒有深度 → 不認
    scorer = FakeScorer(scores={1: 0.9})
    sm = FollowStateMachine(cfg, scorer=scorer)
    t = bind(sm, frame, cfg)
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    for i in range(3):
        o = sm.step(StepInput(now=t + DT * (i + 1), persons=[make_person(track_id=1)], depth={}, frame=frame))
    assert o.state is State.LOST and "dist=fail(none)" in o.events[0]


# ---------------------------------------------------------------------------- F2：元件
def box(cx, w=180.0, cy=360.0, h=420.0):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def test_duplicate_box_rules():
    p = CrossGuardParams()
    assert is_duplicate(box(640), box(645), 2.0, 2.1, p)
    assert not is_duplicate(box(640), box(645), 2.0, 2.5, p)        # 深度差 ≥ 0.3
    assert not is_duplicate(box(640), box(645), 2.0, None, p)       # 缺深度不當重複框
    assert not is_duplicate(box(640), box(760), 2.0, 2.0, p)        # IoU 不夠
    assert set(dedup({1: box(640), 4: box(642), 7: box(900)}, {1: 2.0, 4: 2.05, 7: 3.0}, p)) == {1, 7}


def test_partial_duplicate_box_needs_contain_ratio_230207_type():
    """半身重複框：IoU 0.66、小框幾乎全在大框裡、深度差 0.05 m。預設（只看 IoU）不算重複框；DUP_CONTAIN_RATIO=0.9 才算。"""
    a, b = (324.0, 37.0, 547.0, 712.0), (315.0, 44.0, 651.0, 711.0)
    assert not is_duplicate(a, b, 1.35, 1.40, CrossGuardParams())
    p = CrossGuardParams(dup_contain=0.9)
    assert is_duplicate(a, b, 1.35, 1.40, p)
    assert not is_duplicate(a, b, 1.35, 2.40, p)                    # 深度差大（前後兩個人）仍不是重複框
    assert CrossGuardParams.from_config(Config(dup_contain_ratio=0.9)).dup_contain == 0.9
    with pytest.raises(ValueError):
        Config(dup_contain_ratio=1.5)


def _cg_follow(cg, t0, n, other=None, target_xy=(3.0, 0.0), v=(0.0, 0.0)):
    t = t0
    for i in range(n):
        xy = (target_xy[0] + v[0] * (t - t0), target_xy[1] + v[1] * (t - t0))
        boxes, depth, world = {1: box(640)}, {1: 3.0}, {1: xy}
        if other is not None:
            boxes[14], depth[14], world[14] = box(other), 2.0, (2.0, 0.1)
        cg.observe_following(t, 1, boxes, depth, world)
        t += DT
    return t


def test_cross_guard_phases_and_selection():
    cg = CrossGuard(CrossGuardParams(hold_s=1.5, max_s=5.0))
    t = _cg_follow(cg, 0.0, 25)
    t = _cg_follow(cg, t, 5, other=560.0)                      # 幫手的框和本人水平重疊
    assert cg.on_lost(t, "TARGET_LOST")
    t_lost = t
    # 只看得到幫手一人：一直等分開
    for _ in range(5):
        assert cg.update_lost(t, {14: box(640)}, {14: 2.0}, {14: (2.0, 0.0)}) == (True, None)
        t += DT
    # 兩人都看得到、互不重疊 → 開始計 hold
    seen = ({1: box(900), 14: box(300)}, {1: 3.0, 14: 2.0}, {1: (3.0, 0.05), 14: (2.0, 1.2)})
    assert cg.update_lost(t, *seen) == (True, None) and cg.phase == "hold"
    t_sep = t
    while t - t_sep < 1.5 - 1e-9:
        assert cg.update_lost(t, *seen) == (True, None)
        t += DT
    blocked, allowed = cg.update_lost(t, *seen)
    assert (blocked, allowed) == (False, 1)                    # 本人離推估 0.05 m、幫手 1.56 m
    assert any("candidate track 1" in e for e in cg.events)
    # 兩人離推估位置差 < 0.5 m → 繼續停
    amb = ({1: box(900), 14: box(300)}, {1: 3.0, 14: 2.9}, {1: (3.0, 0.3), 14: (3.0, -0.5)})
    assert cg.update_lost(t + DT, *amb) == (True, None)
    assert any("ambiguous" in e for e in cg.events)
    # 上限到了回一般 LOST
    assert cg.update_lost(t_lost + 5.0, *seen) == (False, None)
    assert not cg.active


def test_cross_guard_uses_constant_velocity_prediction():
    cg = CrossGuard(CrossGuardParams(hold_s=0.5))
    t = _cg_follow(cg, 0.0, 30, v=(0.5, 0.0))                  # 本人以 0.5 m/s 往前走
    t = _cg_follow(cg, t, 3, other=560.0, target_xy=(3.0 + 0.5 * t, 0.0), v=(0.5, 0.0))
    assert cg.on_lost(t, "TARGET_LOST")
    assert cg.vel is not None and abs(cg.vel[0] - 0.5) < 0.05
    px = cg.predicted(t + 2.0)[0]
    assert abs(px - (3.0 + 0.5 * (t + 2.0))) < 0.25


def test_cross_guard_not_started_without_recent_overlap_or_for_blind():
    cg = CrossGuard()
    t = _cg_follow(cg, 0.0, 10)
    assert not cg.on_lost(t, "TARGET_LOST")                    # 從來沒有重疊
    t = _cg_follow(cg, t, 3, other=560.0)
    t = _cg_follow(cg, t, 8)                                   # 重疊結束超過 0.3 s
    assert not cg.on_lost(t, "TARGET_LOST")
    t = _cg_follow(cg, t, 3, other=560.0)
    assert not cg.on_lost(t, "BLIND_AVOID")                    # 盲繞造成的 LOST 不啟動


def test_cross_guard_duplicate_box_does_not_trigger():
    cg = CrossGuard()
    t = 0.0
    for _ in range(10):                                        # 同一個人的重複框（IoU≈1、深度相同）
        cg.observe_following(t, 1, {1: box(640), 4: box(642)}, {1: 2.4, 4: 2.45}, {1: (2.4, 0.0)})
        t += DT
    assert cg.last_overlap_t is None
    assert not cg.on_lost(t, "TARGET_LOST")


# ---------------------------------------------------------------------------- F2：狀態機
def _cross_run(config, frame, helper_score=0.86, self_score=0.9, helper_leaves=True):
    """一樣衣服交錯：幫手（14）從右邊走到本人（1）正前方 → 本人被擋 → 兩人分開。回傳逐拍 out。"""
    scorer = FakeScorer(scores={1: self_score, 14: helper_score})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    outs = []

    def step(persons, depth, bearings):
        nonlocal t
        o = sm.step(StepInput(now=t, persons=persons, depth=depth, frame=frame, bearings=bearings,
                              robot_pose=pose(t)))
        outs.append(o)
        t += DT
        return o

    for _ in range(25):                                        # 只有本人，站在 3 m 正前方
        step([make_person(track_id=1)], {1: 3.0}, {1: 0.0})
    for i in range(6):                                         # 幫手從右邊進來，框開始重疊
        cx = 900.0 - 50 * i
        step([make_person(track_id=1), make_person(track_id=14, cx=cx, w=220.0, h=520.0)],
             {1: 3.0, 14: 2.0}, {1: 0.0, 14: -math.radians(15 - 3 * i)})
    for _ in range(6):                                         # 本人被擋住，只剩幫手
        step([make_person(track_id=14, cx=640.0, w=220.0, h=520.0)], {14: 2.0}, {14: 0.0})
    for i in range(40):                                        # 幫手往左走開，本人重新出現在原地
        cx = max(120.0, 380.0 - 20 * i)
        b14 = math.radians(min(35.0, 16.0 + i))
        step([make_person(track_id=1), make_person(track_id=14, cx=cx, w=220.0, h=520.0)],
             {1: 3.0, 14: 2.0}, {1: 0.0, 14: b14})
    return sm, outs


def test_f2_blocks_identical_clothes_crossing(config, frame):
    # 旗標關閉：本人一被擋住就認了幫手
    _, base = _cross_run(config, frame)
    first = next(o for o in base if o.transition is not None and o.transition.reason.value == "REACQUIRED")
    assert first.target_id == 14
    # 開 CROSS_GUARD：保護期內不認；分開 1.5 s 後認回離推估位置最近的本人
    cfg = replace(config, cross_guard=True)
    sm, outs = _cross_run(cfg, frame)
    ev = [e for o in outs for e in o.events]
    assert any(e.startswith("CROSS_GUARD start") for e in ev)
    assert any("CROSS_GUARD separated" in e for e in ev)
    assert not any("reacquired track 14" in e for e in ev)
    re = [o for o in outs if o.transition is not None and o.transition.reason.value == "REACQUIRED"]
    assert len(re) == 1 and re[0].target_id == 1
    i_lost = next(i for i, o in enumerate(outs) if o.state is State.LOST)
    i_re = next(i for i, o in enumerate(outs) if o is re[0])
    assert (i_re - i_lost) * DT >= 1.5                         # 至少等了 hold
    # 保護期中的每一拍：對外回報要停車、reid 原因是 CROSS_GUARD、照樣有算分
    blocked = [o for o in outs[i_lost + 1:i_re] if o.reid is not None]
    assert blocked and all(o.reid.reason is ReidReasonCode.CROSS_GUARD for o in blocked)
    assert all(o.reid.candidates_scored >= 1 for o in blocked)
    assert sm.cross_guard_active is False                      # 找回後解除


def test_f2_plus_f1(config, frame):
    cfg = replace(config, cross_guard=True, reacq_evidence=True)
    _, outs = _cross_run(cfg, frame)
    re = [o for o in outs if o.transition is not None and o.transition.reason.value == "REACQUIRED"]
    assert len(re) == 1 and re[0].target_id == 1


def test_f2_duplicate_box_does_not_start_guard(config, frame):
    cfg = replace(config, cross_guard=True)
    scorer = FakeScorer(scores={1: 0.9, 4: 0.9})
    sm = FollowStateMachine(cfg, scorer=scorer)
    t = bind(sm, frame, cfg)
    for _ in range(5):                                         # track 4 是本人的重複框
        sm.step(StepInput(now=t, persons=[make_person(track_id=1), make_person(track_id=4, cx=642.0)],
                          depth={1: 3.0, 4: 3.05}, frame=frame, bearings={1: 0.0, 4: 0.0}, robot_pose=pose(t)))
        t += DT
    o = sm.step(StepInput(now=t, persons=[make_person(track_id=4, cx=642.0)], depth={4: 3.05}, frame=frame,
                          bearings={4: 0.0}, robot_pose=pose(t)))
    assert o.state is State.LOST and not any("CROSS_GUARD" in e for e in o.events)
    o = sm.step(StepInput(now=t + DT, persons=[make_person(track_id=4, cx=642.0)], depth={4: 3.05}, frame=frame,
                          bearings={4: 0.0}, robot_pose=pose(t + DT)))
    assert o.state is State.FOLLOWING and o.target_id == 4     # 照原本規則馬上找回


def test_f2_max_s_falls_back_to_plain_lost(config, frame):
    cfg = replace(config, cross_guard=True, cross_guard_max_s=2.0)
    scorer = FakeScorer(scores={1: 0.9, 14: 0.86})
    sm = FollowStateMachine(cfg, scorer=scorer)
    t = bind(sm, frame, cfg)
    for _ in range(3):
        sm.step(StepInput(now=t, persons=[make_person(track_id=1), make_person(track_id=14, cx=560.0)],
                          depth={1: 3.0, 14: 2.0}, frame=frame, bearings={1: 0.0, 14: 0.0}, robot_pose=pose(t)))
        t += DT
    t0 = t
    out = None
    while t - t0 < 2.5:                                        # 之後一直只看得到一個人（永遠不會「分開」）
        out = sm.step(StepInput(now=t, persons=[make_person(track_id=14)], depth={14: 2.0}, frame=frame,
                                bearings={14: 0.0}, robot_pose=pose(t)))
        if out.state is State.FOLLOWING:
            break
        t += DT
    assert out.state is State.FOLLOWING and 2.0 <= t - t0 < 2.3


def test_pipeline_stops_car_during_cross_guard(config):
    from follow.pipeline import FollowPipeline
    cfg = replace(config, cross_guard=True)
    pipe = FollowPipeline(cfg, scorer=FakeScorer(scores={1: 0.9, 14: 0.86}))
    frame = np.zeros((cfg.frame_height, cfg.frame_width, 3), dtype=np.uint8)
    t = 0.0
    for _ in range(cfg.bind_frames + 1):
        pipe.step(StepInput(now=t, persons=[make_person(track_id=1, gesture=True)], depth={1: 3.0},
                            frame=frame, bearings={1: 0.0}))
        t += DT
    for _ in range(4):
        pipe.step(StepInput(now=t, persons=[make_person(track_id=1), make_person(track_id=14, cx=560.0)],
                            depth={1: 3.0, 14: 2.0}, frame=frame, bearings={1: 0.0, 14: 0.0}))
        t += DT
    for _ in range(5):
        r = pipe.step(StepInput(now=t, persons=[make_person(track_id=14)], depth={14: 2.0}, frame=frame,
                                bearings={14: 0.0}))
        t += DT
        assert r.state is State.LOST and pipe.state_machine.cross_guard_active
        assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)


# ---------------------------------------------------------------------------- F3
def test_gesture_window_accumulates_over_short_gaps():
    gw = GestureWindow(window_s=1.5, hold_s=1.0, max_gap_s=0.3)
    t = 0.0
    pattern = [1] * 4 + [0] * 2 + [1] * 14                     # 中斷 2 幀（約 0.2 s）
    for ok in pattern:
        gw.update(t, 1, bool(ok))
        last = t
        t += DT
    acc = gw.accumulated(1, last)
    assert math.isclose(acc, (3 + 13) * DT, rel_tol=1e-6) and gw.ready(1, last)
    # 連續的話只要 1.0 s
    gw2 = GestureWindow()
    t = 0.0
    while not gw2.ready(1, t - DT if t else 0.0):
        gw2.update(t, 1, True)
        t += DT
    assert 1.0 <= t - DT < 1.0 + DT + 1e-9


def test_gesture_window_long_gap_resets_and_current_frame_must_hold():
    gw = GestureWindow(window_s=1.5, hold_s=1.0, max_gap_s=0.3)
    t = 0.0
    for ok in [1] * 10 + [0] * 5 + [1] * 8:                    # 中斷 5 幀＋1 ＝ 0.42 s > 0.3
        gw.update(t, 1, bool(ok))
        last = t
        t += DT
    assert math.isclose(gw.accumulated(1, last), 7 * DT, rel_tol=1e-6) and not gw.ready(1, last)
    gw.update(t, 1, False)                                     # 這一拍不成立 → 不 ready
    assert gw.accumulated(1, t) == 0.0
    gw.miss(t + DT, [])                                        # 不在畫面也算不成立
    assert not gw.ready(1, t + DT)


def _bind_steps(cfg, frame, pattern):
    sm = FollowStateMachine(cfg, scorer=FakeScorer())
    t = 0.0
    states = []
    for ok in pattern:
        p = r3_person() if ok else r3_person(conf=0.3)         # 手腕／手肘信心掉到 0.3
        states.append(sm.step(StepInput(now=t, persons=[p], depth={1: 2.3}, frame=frame)).state)
        t += DT
    return states


def test_f3_binds_through_dropouts_185816_type(frame):
    # 舉手 1.3 s，中間掉 1 幀與 3 幀
    pattern = [0] * 3 + [1] * 3 + [0] + [1] * 8 + [0] * 3 + [1] * 10
    base = Config(enroll_phase=False)
    assert State.FOLLOWING not in _bind_steps(base, frame, pattern)          # 原規則：每次中斷歸零，綁不上
    tol = replace(base, bind_tolerant=True)
    assert _bind_steps(tol, frame, pattern)[-1] is State.FOLLOWING


def test_f3_hand_down_longer_than_gap_still_resets(frame):
    tol = Config(enroll_phase=False, bind_tolerant=True)
    pattern = [1] * 9 + [0] * 6 + [1] * 9                      # 手放下約 0.5 s 再舉：兩段各 0.56 s
    assert State.FOLLOWING not in _bind_steps(tol, frame, pattern)
    # 連續舉 1.0 s 照樣綁上，和原規則同一拍
    cont = [1] * 17
    a = _bind_steps(Config(enroll_phase=False), frame, cont)
    b = _bind_steps(tol, frame, cont)
    assert a == b and a[-1] is State.FOLLOWING


def test_f3_only_applies_to_r3(config, frame):
    sm = FollowStateMachine(replace(config, bind_tolerant=True), scorer=FakeScorer())   # fixture 是 r0
    assert sm._gesture_win is None


# ---------------------------------------------------------------------------- F4
def _f4_run(config, frame, back_as=1, helper_score=0.86, dup=False):
    """這種情況：幫手（14）先和本人（1）同框，再把本人擋住，畫面上只剩幫手；之後本人以 back_as 這個 track 回來。"""
    scorer = FakeScorer(scores={1: 0.9, 14: helper_score, 30: 0.9})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    outs = []

    def step(persons, depth):
        nonlocal t
        outs.append(sm.step(StepInput(now=t, persons=persons, depth=depth, frame=frame)))
        t += DT

    for i in range(6):                                         # 同框（不重疊也算）
        if dup:
            step([make_person(track_id=1), make_person(track_id=14, cx=642.0)], {1: 3.0, 14: 3.05})
        else:
            step([make_person(track_id=1), make_person(track_id=14, cx=1000.0 - 40 * i)], {1: 3.0, 14: 2.0})
    for _ in range(6):                                         # 本人不見，只剩 14
        step([make_person(track_id=14, cx=640.0)], {14: 3.05 if dup else 2.0})
    for _ in range(6):                                         # 本人回來
        step([make_person(track_id=back_as), make_person(track_id=14, cx=200.0)], {back_as: 3.0, 14: 2.0})
    return sm, outs


def _reacquired(outs):
    return [o.target_id for o in outs if o.transition is not None and o.transition.reason.value == "REACQUIRED"]


def test_f4_blocks_helper_seen_together_193418_type(config, frame):
    assert _reacquired(_f4_run(config, frame)[1])[0] == 14                 # 旗標關閉：認了幫手
    cfg = replace(config, covisible_exclude=True)
    sm, outs = _f4_run(cfg, frame)
    assert _reacquired(outs) == [1]                                        # 幫手被跳過，本人回來才找回
    ev = [e for o in outs for e in o.events]
    assert sum("COVISIBLE_EXCLUDE skip track 14" in e for e in ev) == 1    # 每段 LOST 只寫一次
    assert sm._known_others == {14}


def test_f4_self_returning_as_new_track_is_reacquired(config, frame):
    cfg = replace(config, covisible_exclude=True)
    _, outs = _f4_run(cfg, frame, back_as=30)
    assert _reacquired(outs) == [30]


def test_f4_duplicate_box_does_not_exclude_self(config, frame):
    cfg = replace(config, covisible_exclude=True)
    sm, outs = _f4_run(cfg, frame, dup=True)                               # 14 是本人的重複框
    assert 14 not in sm._known_others or _reacquired(outs)[0] == 14
    assert _reacquired(outs)[0] == 14                                      # 本人以重複框的編號延續，照樣找回


def test_f4_cleared_on_idle_and_applies_in_search_mode(config, frame):
    cfg = replace(config, covisible_exclude=True, lost_timeout_s=0.5)
    sm, outs = _f4_run(cfg, frame, back_as=14)                             # 之後一直只有 14 → 逾時回 IDLE
    t = 100.0
    for _ in range(12):
        o = sm.step(StepInput(now=t, persons=[make_person(track_id=14)], depth={14: 2.0}, frame=frame))
        t += DT
    assert o.state is State.IDLE and sm._known_others == set()
    # 尋人模式的找回也跳過
    cfg2 = replace(config, covisible_exclude=True, follow_search=True)
    sm2 = FollowStateMachine(cfg2, scorer=FakeScorer(scores={1: 0.9, 14: 0.9}))
    t = bind(sm2, frame, cfg2)
    for _ in range(4):
        sm2.step(StepInput(now=t, persons=[make_person(track_id=1), make_person(track_id=14, cx=1000.0)],
                           depth={1: 3.0, 14: 2.0}, frame=frame))
        t += DT
    o = sm2.step(StepInput(now=t, persons=[make_person(track_id=14, cx=1000.0)], depth={14: 2.0}, frame=frame,
                           search_armed=True))
    assert o.state is State.LOST and sm2.search_active
    for _ in range(8):
        t += DT
        o = sm2.step(StepInput(now=t, persons=[make_person(track_id=14, cx=1000.0)], depth={14: 2.0}, frame=frame,
                               search_armed=True))
    assert o.state is State.LOST


def test_f4_flag_off_set_stays_empty(config, frame):
    sm, _ = _f4_run(config, frame)
    assert sm._known_others == set()


def test_f4_partial_duplicate_excludes_self_unless_contain_ratio(config, frame):
    """這種情況：本人的半身框（另一個 track 編號，IoU < 0.7）和本人同框，之後追蹤改用那個編號。
    預設會把它記成「非本人」而找不回；DUP_CONTAIN_RATIO=0.9 時不會。"""
    def run(cfg):
        sm = FollowStateMachine(cfg, scorer=FakeScorer(scores={1: 0.9, 6: 0.9}))
        t = bind(sm, frame, cfg)
        full = make_person(track_id=1, cx=640.0, w=230.0, h=680.0)
        wide = make_person(track_id=6, cx=690.0, w=340.0, h=670.0)
        for _ in range(4):
            sm.step(StepInput(now=t, persons=[full, wide], depth={1: 1.35, 6: 1.40}, frame=frame))
            t += DT
        outs = []
        for _ in range(6):
            outs.append(sm.step(StepInput(now=t, persons=[wide], depth={6: 1.40}, frame=frame)))
            t += DT
        return outs
    assert run(replace(config, covisible_exclude=True))[-1].state is State.LOST
    assert run(replace(config, covisible_exclude=True, dup_contain_ratio=0.9))[-1].state is State.FOLLOWING


# ---------------------------------------------------------------------------- F4 修補：COVISIBLE_RESET_ON_VERIFY_FAIL
def _stand_in_run(config, frame, helper_first=False, lost_by_verify=True, pass_before_fail=False):
    """站位型：本人（1）離開 → 幫手（14）站到原位被找回（跟錯）→ 本人以原編號 1 回到畫面、和幫手同框
    → 對幫手的週期核對失敗 → LOST。之後畫面上有本人與幫手。

    helper_first=True       交錯型前段：幫手先和本人同框（核對通過前就已被排除），之後本人被擋住再回來，
                            然後對本人的週期核對失敗（誤判）→ LOST。
    lost_by_verify=False    最後不是核對失敗，而是目標看不到（TARGET_LOST）。
    pass_before_fail=True   站位型，但本人進畫面之後、核對失敗之前，對幫手的週期核對先通過一次。
    """
    scorer = FakeScorer(scores={1: 0.9, 14: 0.86})
    sm = FollowStateMachine(config, scorer=scorer)
    t = bind(sm, frame, config)
    outs = []

    def step(ids, n=1):
        nonlocal t
        for _ in range(n):
            persons = [make_person(track_id=i, cx=640.0 if i == 1 else 1000.0) for i in ids]
            outs.append(sm.step(StepInput(now=t, persons=persons, depth={i: 3.0 if i == 1 else 2.0 for i in ids},
                                          frame=frame)))
            t += DT

    def until_verify(ids):
        """走到下一次週期核對真的執行（通過或失敗）的那一拍。"""
        for _ in range(60):
            step(ids)
            if outs[-1].reid is not None and outs[-1].reid.kind == "verify" and outs[-1].reid.score is not None:
                return
        raise AssertionError("verify never ran")

    if helper_first:
        step([1, 14], 4)                    # 幫手和本人同框 → 記成非本人
        until_verify([1, 14])               # 核對通過（在幫手加入名單之後）
        assert sm.state is State.FOLLOWING
        step([14], 3)                       # 本人被擋住：LOST，幫手被排除
        assert sm.state is State.LOST
        step([1, 14], 3)                    # 本人回來 → 找回本人
        assert sm.state is State.FOLLOWING and sm.target_id == 1
        if lost_by_verify:
            scorer.scores[1] = 0.5          # 對本人的核對誤判失敗
            until_verify([1, 14])
        else:
            step([14], 1)
        scorer.scores[1] = 0.9
    else:
        step([1], 3)
        step([], 2)                         # 本人離開
        step([14], 3)                       # 幫手站到原位 → 找回到幫手（跟錯）
        assert sm.state is State.FOLLOWING and sm.target_id == 14
        step([1, 14], 3)                    # 本人回來，和幫手同框 → 本人被記成非本人
        assert (1 in sm._known_others) == config.covisible_exclude
        if pass_before_fail:
            until_verify([1, 14])
            assert sm.state is State.FOLLOWING
        if lost_by_verify:
            scorer.scores[14] = 0.5         # 對幫手的週期核對失敗
            until_verify([1, 14])
        else:
            step([1], 1)                    # 幫手走掉：TARGET_LOST
    assert sm.state is State.LOST
    n0 = len(outs)
    step([1, 14], 6)
    return sm, outs, n0


def test_f4reset_default_off_and_env(monkeypatch):
    assert Config().covisible_reset_on_verify_fail is False
    monkeypatch.setenv("COVISIBLE_RESET_ON_VERIFY_FAIL", "1")
    assert Config().covisible_reset_on_verify_fail is True


def test_f4reset_stand_in_owner_recovered(config, frame):
    """站位型：跟了幫手 → 核對失敗 → 本人原編號回來。只開 F4 找不回（本人被記成非本人）；加修補可找回。"""
    f4 = replace(config, covisible_exclude=True)
    sm, outs, n0 = _stand_in_run(f4, frame)
    assert sm.state is State.LOST and 1 in sm._known_others             # 修補前：本人永遠被排除
    fix = replace(f4, covisible_reset_on_verify_fail=True)
    sm, outs, n0 = _stand_in_run(fix, frame)
    assert sm.state is State.FOLLOWING and sm.target_id == 1
    assert _reacquired(outs[n0:]) == [1]
    ev = [e for o in outs for e in o.events]
    assert sum("COVISIBLE_RESET un-exclude track 1 " in e for e in ev) == 1
    assert 1 not in sm._known_others


def test_f4reset_crossing_helper_stays_excluded(config, frame):
    """交錯型：幫手在核對通過前就已被排除 → 之後即使對本人的核對失敗，幫手仍被排除。"""
    fix = replace(config, covisible_exclude=True, covisible_reset_on_verify_fail=True)
    sm, outs, n0 = _stand_in_run(fix, frame, helper_first=True)
    assert 14 in sm._known_others
    assert _reacquired(outs[n0:]) == [1]                                   # 找回的是本人，不是 0.86 分的幫手
    assert not any("COVISIBLE_RESET" in e for o in outs for e in o.events)


def test_f4reset_only_on_verify_failed(config, frame):
    """其他跟丟原因不動名單：站位型但最後是 TARGET_LOST → 本人仍被排除（和只開 F4 相同）。"""
    fix = replace(config, covisible_exclude=True, covisible_reset_on_verify_fail=True)
    sm, outs, n0 = _stand_in_run(fix, frame, lost_by_verify=False)
    assert 1 in sm._known_others and not any("COVISIBLE_RESET" in e for o in outs for e in o.events)
    f4 = replace(config, covisible_exclude=True)
    _, outs_f4, _ = _stand_in_run(f4, frame, lost_by_verify=False)
    assert [snapshot(o) for o in outs] == [snapshot(o) for o in outs_f4]


def test_f4reset_pass_in_between_keeps_exclusion(config, frame):
    """已知限制：本人進畫面後，對幫手的核對先通過一次 → 本人算是「核對通過前加入」，之後核對失敗也不移除。"""
    fix = replace(config, covisible_exclude=True, covisible_reset_on_verify_fail=True)
    sm, outs, _ = _stand_in_run(fix, frame, pass_before_fail=True)
    assert 1 in sm._known_others and sm.state is State.LOST


def test_f4reset_flag_off_identical(config, frame):
    """修補旗標關閉：逐拍輸出與只開 F4 相同；F4 也關閉時修補旗標沒有作用。"""
    for kw in ({}, {"helper_first": True}, {"lost_by_verify": False}):
        base = replace(config, covisible_exclude=True)
        a = _stand_in_run(base, frame, **kw)[1]
        b = _stand_in_run(replace(base, covisible_reset_on_verify_fail=False), frame, **kw)[1]
        assert [snapshot(o) for o in a] == [snapshot(o) for o in b]
    off = _stand_in_run(config, frame, lost_by_verify=False)
    only_reset = _stand_in_run(replace(config, covisible_reset_on_verify_fail=True), frame, lost_by_verify=False)
    assert [snapshot(o) for o in off[1]] == [snapshot(o) for o in only_reset[1]]
    assert only_reset[0]._others_pending == set() and only_reset[0]._known_others == set()
