"""盲繞推估過時與迴圈的修正（AVOID_BLIND_SWEEP／AVOID_BLIND_UPDATE／AVOID_BLIND_CONTINUE， 補記）。
假資料，不碰 ROS。"""
import math
from dataclasses import replace

import pytest

from follow.blind import BlindAvoid
from follow.config import Config
from follow.geometry import RobotPose
from follow.local_planner import PlannerParams
from follow.types import State

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("test_layer2_for_blind_fix", Path(__file__).with_name("test_layer2.py"))
_L2 = importlib.util.module_from_spec(_spec)
sys.modules["test_layer2_for_blind_fix"] = _L2
_spec.loader.exec_module(_L2)
BOX_1M, CAM, inp, make_pipe, pts_of, scan = _L2.BOX_1M, _L2.CAM, _L2.inp, _L2.make_pipe, _L2.pts_of, _L2.scan

FLAGS = ("avoid_blind_sweep", "avoid_blind_update", "avoid_blind_continue")


def test_flags_default_off():
    c = Config()
    assert not any(getattr(c, f) for f in FLAGS)
    assert c.avoid_blind_sweep_deg == 45.0 and c.avoid_blind_vel_min_ms == 0.15


def _blind(vel=None, **kw):
    cfg = Config(follow_avoid=True, follow_avoid_blind=True, **CAM, **kw)
    b = BlindAvoid(cfg, PlannerParams.from_config(cfg))
    b.start(0.0, RobotPose(0, 0, 0, 0.0), (3.0, 0.0), vel, [], 0.10, "test")
    return cfg, b, pts_of(scan(BOX_1M))


def _to_dwell_end(cfg, b, pts, ev, t0=0.1):
    b.step(t0, RobotPose(0, 0, math.radians(61), t0), pts, False, ev)        # 轉向上限 → turn_back
    assert b.phase == "turn_back"
    assert b.step(t0 + 0.1, RobotPose(0, 0, 0, t0 + 0.1), pts, False, ev) == (0.0, 0.0)
    assert b.phase == "dwell"
    return t0 + 0.1 + cfg.avoid_blind_dwell_s + 0.01


@pytest.mark.parametrize("side", [1, -1])
def test_sweep_order_detour_side_first_then_other(side):
    cfg, b, pts = _blind(avoid_blind_sweep=True)
    b.side = side
    ev = []
    t = _to_dwell_end(cfg, b, pts, ev)
    v, w = b.step(t, RobotPose(0, 0, 0, t), pts, False, ev)                  # dwell 結束 → 掃描
    assert b.phase == "sweep" and v == 0.0 and math.copysign(1, w) == side
    a = math.radians(cfg.avoid_blind_sweep_deg)
    v, w = b.step(t + 0.1, RobotPose(0, 0, side * a, t + 0.1), pts, False, ev)  # 到了繞行側 45° → 轉另一側
    assert b.phase == "sweep" and math.copysign(1, w) == -side
    out = b.step(t + 0.2, RobotPose(0, 0, -side * a, t + 0.2), pts, False, ev)
    assert out is None and not b.active and any("after sweep" in e for e in ev)


def test_no_sweep_when_velocity_reliable_or_flag_off():
    for kw, vel in (({"avoid_blind_sweep": True}, (0.3, 0.0)), ({}, None)):
        cfg, b, pts = _blind(vel=vel, **kw)
        b.side = 1
        ev = []
        t = _to_dwell_end(cfg, b, pts, ev)
        assert b.step(t, RobotPose(0, 0, 0, t), pts, False, ev) is None
        assert any("not reacquired after dwell" in e for e in ev)


def test_update_target_replaces_prediction_and_recenters_only_off_center():
    cfg, b, pts = _blind(vel=(0.3, 0.0), avoid_blind_update=True)
    ev = []
    b.update_target(0.5, (2.0, 1.5), ev)
    assert b.p0 == (0.5, 2.0, 1.5) and b.vel is None and b.predicted(3.0) == (2.0, 1.5)
    cfg, b, pts = _blind(avoid_blind_update=True)
    t = _to_dwell_end(cfg, b, pts, ev) - cfg.avoid_blind_dwell_s
    b.update_target(t, (3.0, 0.1), ev, RobotPose(0, 0, 0, t))                 # 幾乎正前方：維持停留
    assert b.phase == "dwell"
    b.update_target(t, (2.0, 1.5), ev, RobotPose(0, 0, 0, t))                 # 左前 37°：重新置中
    assert b.phase == "turn_back" and any("re-center" in e for e in ev)


def _pipe_blind(**flags):
    pipe, scorer, odo, rng = make_pipe(BOX_1M, max_linear_ms=0.10, **flags)
    scorer.scores[1] = 0.86
    t = 0.0
    for _ in range(15):
        pipe.step(inp(t, [(1, 3.0, 0.0)], pipe.config))
        t += 1 / 15
        if pipe.blind.active:
            break
    assert pipe.blind.active
    return pipe, scorer, odo, rng, t


def test_pipeline_updates_prediction_from_candidate_seen_during_blind():
    for flag, expect in ((True, True), (False, False)):
        pipe, scorer, odo, rng, t = _pipe_blind(avoid_blind_update=flag)
        cfg = pipe.config
        pipe.step(inp(t, [], cfg))
        t += 1 / 15
        scorer.scores[7] = 0.65                                             # 候選人（≥ SEARCH_CENTER_MIN_SCORE）
        before = pipe.blind.p0
        pipe.step(inp(t, [(7, 2.0, 1.0)], cfg))
        moved = pipe.blind.active and pipe.blind.p0 != before
        assert moved is expect
        if expect:
            assert pipe.blind.p0[1:] == pytest.approx((2.0, 1.0), abs=0.05)


@pytest.mark.parametrize("flag", [True, False])
def test_search_first_direction_uses_detour_side(flag):
    pipe, scorer, odo, rng, t = _pipe_blind(avoid_blind_sweep=flag)
    cfg = pipe.config
    pipe.blind.side = 1                                                      # 盲繞往左繞
    pipe._last_target_bearing = math.radians(-22.8)                          # 最後方位在右
    rng["r"] = scan([])
    pipe.blind.vel = (0.3, 0.0)                                              # 不掃描，直接結束
    for _ in range(15 * 20):
        r = pipe.step(inp(t, [], cfg))
        t += 1 / 15
        if pipe.search.active:
            break
    assert pipe.search.active
    assert pipe.search.direction == (1 if flag else -1)
    starts = [e for e in r.events if e.startswith("SEARCH start")]
    assert starts and (("blind detour side" in starts[0]) is flag)


def _reacquire(pipe, scorer, rng, t, score=0.86):
    cfg = pipe.config
    pipe.step(inp(t, [], cfg))                                               # 離開畫面 → 允許找回
    t += 1 / 15
    rng["r"] = scan([])
    for _ in range(4):
        r = pipe.step(inp(t, [(1, 2.5, 0.0)], cfg))
        t += 1 / 15
    return r, t


@pytest.mark.parametrize("flag", [True, False])
def test_reacquire_then_no_admissible_continues_same_side(flag):
    pipe, scorer, odo, rng, t = _pipe_blind(avoid_blind_continue=flag, avoid_commit=3)
    pipe.blind.side = -1
    r, t = _reacquire(pipe, scorer, rng, t)
    assert r.state is State.FOLLOWING and pipe.blind_log[-1][2] == "reacquired"
    assert (pipe._avoid_event is not None) is flag
    rng["r"] = scan(BOX_1M)                                                  # 又被箱子擋住
    evs = []
    for _ in range(10):
        r = pipe.step(inp(t, [(1, 3.0, 0.0)], pipe.config))
        evs += r.events
        t += 1 / 15
        if pipe.blind.active:
            break
    assert pipe.blind.active
    assert pipe.blind.continued is flag
    assert any(e.startswith("BLIND continue") for e in evs) is flag
    if flag:
        assert pipe.blind.forced_side == -1
        assert pipe.blind_stats["continued"] == 1


def test_avoid_event_ends_after_clear_frames():
    pipe, scorer, odo, rng, t = _pipe_blind(avoid_blind_continue=True, avoid_commit=3)
    pipe.blind.side = 1
    r, t = _reacquire(pipe, scorer, rng, t)
    evs = []
    for _ in range(6):
        r = pipe.step(inp(t, [(1, 2.5, 0.0)], pipe.config))
        evs += r.events
        t += 1 / 15
    assert pipe._avoid_event is None and any("AVOID event end: passed" in e for e in evs)


@pytest.mark.parametrize("case", ["low_score", "ambiguous", "too_far"])
def test_reacquire_criteria_unchanged_with_all_flags(case):
    flags = {f: True for f in FLAGS}
    pipe, scorer, odo, rng, t = _pipe_blind(**flags)
    cfg = pipe.config
    pipe.step(inp(t, [], cfg))
    t += 1 / 15
    people = [(1, 2.5, 0.0)]
    if case == "low_score":
        scorer.scores[1] = 0.799
    elif case == "ambiguous":
        scorer.scores[1], scorer.scores[9] = 0.82, 0.78
        people.append((9, 2.5, 0.8))
    else:
        people = [(1, 4.2, 0.0)]
    for _ in range(6):
        r = pipe.step(inp(t, people, cfg))
        t += 1 / 15
    assert r.state is State.LOST
    assert cfg.reid_reacquire_th == 0.80 and cfg.search_reacq_frames == 3
    assert cfg.reacquire_ambiguity_margin == Config().reacquire_ambiguity_margin


def test_flags_off_same_commands_as_explicit_off():
    """新旗標全關（預設）與明確設 False 的逐拍指令相同，且不產生新事件。"""
    outs = []
    for kw in ({}, {f: False for f in FLAGS}):
        pipe, scorer, odo, rng, t = _pipe_blind(**kw)
        seq = []
        for k in range(60):
            people = [] if k < 30 else [(1, 2.5, 0.0)]
            if k == 20:
                rng["r"] = scan([])
            r = pipe.step(inp(t, people, pipe.config))
            seq.append((r.state.value, round(r.command.linear_x, 9), round(r.command.angular_z, 9), tuple(r.events)))
            t += 1 / 15
        assert not any("BLIND continue" in e or "sweep" in e or "re-center" in e or "detour side" in e
                       for s in seq for e in s[3])
        outs.append(seq)
    assert outs[0] == outs[1]


def test_continuation_dropped_when_person_walks_to_other_side():
    pipe, scorer, odo, rng, t = _pipe_blind(avoid_blind_continue=True, avoid_commit=3)
    pipe.blind.side = -1                                                     # 第一次往右繞
    r, t = _reacquire(pipe, scorer, rng, t)
    assert pipe._avoid_event is not None
    rng["r"] = scan(BOX_1M)
    evs = []
    for _ in range(20):                                                      # 人已經往左移 0.4 m
        r = pipe.step(inp(t, [(1, 3.0, 0.4)], pipe.config))
        evs += r.events
        t += 1 / 15
        if pipe.blind.active:
            break
    assert pipe.blind.active and not pipe.blind.continued
    assert any("other side" in e for e in evs)


def test_continuation_kept_when_person_on_same_side():
    pipe, scorer, odo, rng, t = _pipe_blind(avoid_blind_continue=True, avoid_commit=3)
    pipe.blind.side = 1                                                      # 往左繞，人也在左
    r, t = _reacquire(pipe, scorer, rng, t)
    rng["r"] = scan(BOX_1M)
    for _ in range(20):
        r = pipe.step(inp(t, [(1, 3.0, 0.4)], pipe.config))
        t += 1 / 15
        if pipe.blind.active:
            break
    assert pipe.blind.active and pipe.blind.continued and pipe.blind.forced_side == 1
