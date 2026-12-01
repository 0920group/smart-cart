"""LOG_REID_DEBUG（預設關閉）：per_frame 多記這一幀算過的 ReID 最高、次高分數與 track、次佳差距是否成立。
只記錄已經算的分數、不多算、不影響決策。"""
from dataclasses import replace

import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.depth import DepthSampler
from follow.pipeline import FollowPipeline
from follow.runner import CSV_FIELDS, run
from follow.state_machine import REID_DEBUG_FIELDS, FollowStateMachine
from follow.types import State, StepInput
from test_runner import FakePerception, FakeSource

DT = 0.1


@pytest.fixture
def dcfg(config):
    return replace(config, log_reid_debug=True)


def bind(sm, frame, cfg, t=0.0):
    for _ in range(cfg.bind_frames + 1):
        sm.step(StepInput(now=t, persons=[make_person(track_id=1, gesture=True)], depth={1: 2.0}, frame=frame))
        t += DT
    return t


def two(frame, t, ids=(7, 8)):
    return StepInput(now=t, persons=[make_person(track_id=ids[0], cx=400.0), make_person(track_id=ids[1], cx=900.0)],
                     depth={ids[0]: 2.0, ids[1]: 2.2}, frame=frame)


def test_default_off_and_env(monkeypatch):
    assert Config().log_reid_debug is False
    monkeypatch.setenv("LOG_REID_DEBUG", "1")
    assert Config().log_reid_debug is True


def test_reacquire_frame_records_top1_top2_and_margin(dcfg, frame):
    sm = FollowStateMachine(dcfg, scorer=FakeScorer(scores={1: 0.95, 7: 0.77, 8: 0.74}))
    t = bind(sm, frame, dcfg)
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))          # LOST
    sm.step(two(frame, t + DT))
    row = sm.reid_debug_row()
    assert set(row) == set(REID_DEBUG_FIELDS)
    assert row["reid_dbg_n"] == 2 and row["reid_top1_track"] == 7 and row["reid_top2_track"] == 8
    assert float(row["reid_top1"]) == pytest.approx(0.77) and float(row["reid_top2"]) == pytest.approx(0.74)
    assert row["reid_margin_ok"] == 0                                    # 0.03 < 0.05
    sm.scorer.scores[8] = 0.60
    sm.step(two(frame, t + 2 * DT))
    assert sm.reid_debug_row()["reid_margin_ok"] == 1


def test_single_candidate_margin_ok_and_blank_second(dcfg, frame):
    sm = FollowStateMachine(dcfg, scorer=FakeScorer(scores={1: 0.95, 7: 0.70}))
    t = bind(sm, frame, dcfg)
    sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))
    sm.step(StepInput(now=t + DT, persons=[make_person(track_id=7)], depth={7: 2.0}, frame=frame))
    row = sm.reid_debug_row()
    assert row["reid_dbg_n"] == 1 and row["reid_top2"] == "" and row["reid_top2_track"] == "" and row["reid_margin_ok"] == 1


def test_tick_without_scoring_is_blank(dcfg, frame):
    sm = FollowStateMachine(dcfg, scorer=FakeScorer(scores={1: 0.95}))
    sm.step(StepInput(now=0.0, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))   # IDLE：不計分
    assert all(v == "" for v in sm.reid_debug_row().values())


def test_flag_does_not_change_decisions(config, dcfg, frame):
    """同一串輸入，開與關的狀態、目標、事件、ReID 診斷完全相同。"""
    def seq(cfg):
        sm = FollowStateMachine(cfg, scorer=FakeScorer(scores={1: 0.95, 7: 0.86, 8: 0.83}))
        t = bind(sm, frame, cfg)
        outs = [sm.step(StepInput(now=t, persons=[], depth={}, frame=frame))]
        for k in range(1, 8):
            outs.append(sm.step(two(frame, t + k * DT)))
        return [(o.state, o.target_id, tuple(o.events), o.reid) for o in outs]
    assert seq(config) == seq(dcfg)
    assert FollowStateMachine(config)._reid_scores is None


@pytest.mark.parametrize("on", [False, True])
def test_runner_adds_columns_only_when_on(config, on):
    cfg = replace(config, log_reid_debug=on)
    n = 120                     # 30 fps × 4 s：綁定後超過 verify_interval_s 1.5 s，至少有一次核對計分
    persons = [[make_person(track_id=1, gesture=True)] for _ in range(n)]
    pipe = FollowPipeline(config=cfg, scorer=FakeScorer(scores={1: 0.95}), depth=DepthSampler(cfg))
    rows = run(FakeSource(n, 2.0), FakePerception(persons), pipe.depth, pipe, pipe.state_machine.scorer, cfg)
    keys = set(rows[-1])
    if on:
        assert set(REID_DEBUG_FIELDS) <= keys
        assert any(r["reid_dbg_n"] != "" for r in rows)
    else:
        assert keys == set(CSV_FIELDS)
