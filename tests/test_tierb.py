"""條件 B 影子模式（TIERB_SHADOW， 提案）：判定邏輯與「旗標開關時原有輸出逐筆相同」。假資料，不碰 ROS。"""
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from follow.config import Config
from follow.tierb import TIERB_FIELDS, TierB, TierBParams
from follow.types import State

_spec = importlib.util.spec_from_file_location("test_layer2_for_tierb", Path(__file__).with_name("test_layer2.py"))
_L2 = importlib.util.module_from_spec(_spec)
sys.modules["test_layer2_for_tierb"] = _L2
_spec.loader.exec_module(_L2)

DT = 1 / 15


def _follow(tb, t0=0.0, n=20, pos=(2.0, 0.0), vel=(0.0, 0.0)):
    t = t0
    for k in range(n):
        tb.update(t, True, (pos[0] + vel[0] * k * DT, pos[1] + vel[1] * k * DT), {})
        t += DT
    return t


def test_defaults_and_config():
    c = Config()
    assert c.tierb_shadow is False
    p = TierBParams.from_config(c)
    assert (p.window_s, p.score_th, p.r0, p.vmax, p.rmax, p.frames, p.excl_margin_m) == (5.0, 0.75, 0.4, 1.0, 1.2, 5, 0.5)
    assert c.reid_reacquire_th == 0.80 and c.reid_verify_th == 0.75     # 條件 A 與核對門檻不動


def test_accepts_after_n_frames_inside_radius():
    tb = TierB(TierBParams())
    t = _follow(tb)
    rows = []
    for k in range(6):
        rows.append(tb.update(t, False, None, {7: (0.76, (2.1, 0.1), 2.1)}))
        t += DT
    assert [r["tierb_streak"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert [r["tierb_would_accept"] for r in rows] == [0, 0, 0, 0, 1, 1]
    assert rows[0]["tierb_window"] == 1 and rows[0]["tierb_candidate"] == 7 and rows[0]["tierb_exclusive"] == 1


@pytest.mark.parametrize("score,ok", [(0.749, False), (0.75, True), (None, False)])
def test_score_threshold(score, ok):
    tb = TierB(TierBParams(frames=1))
    t = _follow(tb)
    r = tb.update(t, False, None, {7: (score, (2.0, 0.0), 2.0)})
    assert bool(r["tierb_would_accept"]) is ok


def test_radius_grows_and_caps():
    tb = TierB(TierBParams())
    assert tb.radius(0.0) == pytest.approx(0.4)
    assert tb.radius(0.5) == pytest.approx(0.9)
    assert tb.radius(3.0) == pytest.approx(1.2)
    tb2 = TierB(TierBParams(frames=1))
    t = _follow(tb2)
    t_lost = tb2.hist[-1][0] if tb2.hist else t
    r0 = tb2.update(t, False, None, {7: (0.9, (2.8, 0.0), 2.8)})          # 0.8 m 外，r 約 0.47
    assert r0["tierb_would_accept"] == 0
    r1 = tb2.update(t_lost + 1.0, False, None, {7: (0.9, (2.8, 0.0), 2.8)})  # 1 s 後 r = 1.2
    assert r1["tierb_would_accept"] == 1


def test_window_expires():
    tb = TierB(TierBParams(frames=1))
    t = _follow(tb)
    r = tb.update(t + 5.2, False, None, {7: (0.95, (2.0, 0.0), 2.0)})
    assert r["tierb_window"] == 0 and r["tierb_would_accept"] == ""


def test_prediction_uses_velocity():
    tb = TierB(TierBParams(frames=1, r0=0.3, vmax=0.0, rmax=0.3))
    t = _follow(tb, n=20, pos=(2.0, 0.0), vel=(0.0, 0.6))              # 往左 0.6 m/s
    t_lost, y_last = t - DT, 0.6 * 19 * DT
    r = tb.update(t_lost + 1.0, False, None, {7: (0.9, (2.0, y_last + 0.6), 2.2)})   # 推估 1 s 後再往左 0.6 m
    assert r["tierb_would_accept"] == 1
    r = tb.update(t_lost + 1.0 + DT, False, None, {7: (0.9, (2.0, y_last), 2.1)})    # 停在原地 → 超出 r
    assert r["tierb_would_accept"] == 0


def test_exclusive_rules():
    tb = TierB(TierBParams(frames=1))
    t = _follow(tb)
    assert tb.update(t, False, None, {7: (0.9, (2.0, 0.0), 2.0), 8: (0.5, (2.1, 0.2), 2.1)})["tierb_exclusive"] == 0   # 兩人在 r 內
    assert tb.update(t, False, None, {7: (0.9, (2.0, 0.0), 2.0), 8: (0.5, (2.0, 0.8), 2.0)})["tierb_exclusive"] == 0   # r+0.5 內有人
    assert tb.update(t, False, None, {7: (0.9, (2.0, 0.0), 2.0), 8: (0.5, (2.0, 1.5), 2.0)})["tierb_exclusive"] == 1
    assert tb.update(t, False, None, {7: (0.9, (2.0, 0.0), 2.0), 8: (0.5, None, None)})["tierb_exclusive"] == 0         # 位置未知
    assert tb.update(t, False, None, {7: (0.9, (2.0, 0.0), 2.0), 8: (0.5, None, None)})["tierb_would_accept"] == 0


def test_streak_resets_on_candidate_change_and_on_follow():
    tb = TierB(TierBParams())
    t = _follow(tb)
    for _ in range(3):
        tb.update(t, False, None, {7: (0.8, (2.0, 0.0), 2.0)})
        t += DT
    r = tb.update(t, False, None, {9: (0.8, (2.0, 0.0), 2.0)})
    assert r["tierb_streak"] == 1
    r = tb.update(t + DT, True, (2.0, 0.0), {})
    assert r["tierb_window"] == 0 and tb.streak == {}


def _scripted(flag: bool, score: float):
    pipe, scorer, odo, rng = _L2.make_pipe([], tierb_shadow=flag, verify_interval_s=1e6, follow_search=False,
                                           log_reid_debug=True)
    cfg = pipe.config
    scorer.scores[1] = 0.86
    t, out = 0.0, []
    for k in range(90):
        if k < 30:
            people = [(1, 2.0, 0.0)]
        elif k < 40:
            people = []                                     # 本人消失 → LOST
        else:
            people = [(5, 2.1, 0.1)]                        # 新 track 出現在本人附近
            scorer.scores[5] = score
        r = pipe.step(_L2.inp(t, people, cfg))
        out.append((r.state.value, r.target_id, round(r.command.linear_x, 9), round(r.command.angular_z, 9),
                    tuple(r.events), str(r.diagnostics.transition)))
        t += DT
    return pipe, out


@pytest.mark.parametrize("score", [0.77, 0.85, 0.6])
def test_shadow_flag_does_not_change_any_output(score):
    p_off, off = _scripted(False, score)
    p_on, on = _scripted(True, score)
    assert off == on
    assert p_off.tierb is None and p_on.tierb is not None
    if score == 0.77:                                       # 條件 B 會認、條件 A 不會：狀態仍是 LOST
        assert p_on.tierb.accepts > 0 and on[-1][0] == State.LOST.value
    if score == 0.6:
        assert p_on.tierb.accepts == 0


def test_tierb_row_fields():
    p_on, _ = _scripted(True, 0.77)
    assert set(p_on.tierb_row()) == set(TIERB_FIELDS)


@pytest.mark.parametrize("dist,ok", [(0.59, False), (0.6, True), (4.0, True), (4.01, False), (None, False)])
def test_distance_range_same_as_condition_a(dist, ok):
    tb = TierB(TierBParams(frames=1))
    t = _follow(tb)
    r = tb.update(t, False, None, {7: (0.9, (2.0, 0.0), dist)})
    assert bool(r["tierb_would_accept"]) is ok


def test_distance_range_reads_condition_a_config():
    c = replace(Config(), search_reacq_min_m=0.8, search_reacq_max_m=3.5)
    p = TierBParams.from_config(c)
    assert (p.dist_min_m, p.dist_max_m) == (0.8, 3.5)
    d = TierBParams.from_config(Config())
    assert (d.dist_min_m, d.dist_max_m) == (Config().search_reacq_min_m, Config().search_reacq_max_m)


@pytest.mark.parametrize("reason,opens", [("TARGET_LOST", True), ("BLIND_AVOID", True), (None, True),
                                          ("VERIFY_FAILED", False), ("VERIFY_DEFERRED_TIMEOUT", False),
                                          ("GUARD_SUSPICIOUS", False)])
def test_window_opens_only_for_target_lost_blind_or_occlusion(reason, opens):
    tb = TierB(TierBParams(frames=1))
    t = _follow(tb)
    r = tb.update(t, False, None, {1: (0.9, (2.0, 0.0), 2.0)}, lost_reason=reason)
    assert r["tierb_window"] == (1 if opens else 0)
    r = tb.update(t + DT, False, None, {1: (0.9, (2.0, 0.0), 2.0)})      # 之後幾拍沒有轉換：維持
    assert bool(r["tierb_would_accept"]) is opens
    tb.update(t + 2 * DT, True, (2.0, 0.0), {})                          # 再看到本人：解除
    assert tb.blocked is False


def test_occlusion_then_verify_failed_closes_window():
    tb = TierB(TierBParams(frames=3))
    t = _follow(tb)
    tb.update(t, False, None, {1: (0.9, (2.0, 0.0), 2.0)})               # 跟隨中短暫被遮擋：開窗
    r = tb.update(t + DT, False, None, {1: (0.9, (2.0, 0.0), 2.0)}, lost_reason="VERIFY_FAILED")
    assert r["tierb_window"] == 0
    r = tb.update(t + 2 * DT, False, None, {1: (0.9, (2.0, 0.0), 2.0)})
    assert r["tierb_window"] == 0 and r["tierb_would_accept"] == ""


def _scripted_verify_fail(flag: bool):
    pipe, scorer, odo, rng = _L2.make_pipe([], tierb_shadow=flag, verify_interval_s=0.5, follow_search=False,
                                           log_reid_debug=True)
    cfg = pipe.config
    t, out, reasons = 0.0, [], []
    for k in range(90):
        scorer.scores[1] = 0.86 if k < 30 else (0.70 if k < 40 else 0.77)
        r = pipe.step(_L2.inp(t, [(1, 2.0, 0.0)], cfg))
        tr = r.diagnostics.transition
        if tr is not None:
            reasons.append(tr.reason.value)
        out.append((r.state.value, r.target_id, round(r.command.linear_x, 9), round(r.command.angular_z, 9),
                    tuple(r.events), str(tr)))
        t += DT
    return pipe, out, reasons


def test_verify_failed_lost_does_not_open_window_and_outputs_unchanged():
    p_off, off, _ = _scripted_verify_fail(False)
    p_on, on, reasons = _scripted_verify_fail(True)
    assert off == on
    assert "VERIFY_FAILED" in reasons
    assert p_on.tierb.accepts == 0                     # 本人分數 0.77 連續很多幀，但這次失去是核對失敗：不認
