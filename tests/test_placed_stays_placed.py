"""已放好的商品沒碰手就被判離開籃框的修正。

A：PLACED 的商品看起來出框，但最近 placed_leave_contact_frames 幀內沒碰到籃框內的手 → 維持 PLACED。
C：已加入購物車的商品最後一次看到時在籃框外，之後消失超過 grace → 送取出提示，不要求碰過手。
兩者在 Placement 的預設都是關閉（0／False），舊設定檔照舊；config.yaml 開啟。
"""

from dataclasses import replace

import recognition.placement_fsm as fsm
import test_placement_fsm as pf
from recognition.placement_fsm import Zone
from test_placement_fsm import obs, run_obs
from test_removal_prompt import (FLOOR_A, OUT, GRACE, grabbed_and_gone, hand_on,
                                 placed, product_map, prompts, take_out)  # noqa: F401

ON = replace(pf.PARAMS, placed_leave_contact_frames=30, vanish_outside_prompt=True)


def placed_state(params):
    st = fsm.PlacementState()
    run_obs(st, obs(contact=0.5), 5, params)                       # 手拿著
    run_obs(st, obs(contact=0.0), params.release_frames + 5, params)  # 放手、靜止 → PLACED
    assert st.zone is Zone.PLACED
    return st


# ── A：FSM ───────────────────────────────────────────────────────────────────

def test_a_placed_item_leaving_without_contact_stays_placed():
    st = placed_state(ON)
    run_obs(st, obs(contact=0.0), 40, ON)                          # 靜置超過 30 幀沒碰手
    ev = fsm.step(st, obs(rim=0.2, contact=0.0), ON)                # 看起來出框（被擋住）
    assert st.zone is Zone.PLACED
    assert ev == fsm.STAYED
    assert fsm.step(st, obs(rim=0.2, contact=0.0), ON) is None, "同一次只回報一次"


def test_a_placed_item_leaving_with_contact_still_leaves():
    st = placed_state(ON)
    run_obs(st, obs(contact=0.5), 3, ON)                           # 手抓住
    ev = fsm.step(st, obs(rim=0.2, contact=0.5), ON)
    assert ev == fsm.LEFT and st.zone is Zone.OUTSIDE


def test_a_stayed_then_back_inside_then_out_reports_again():
    st = placed_state(ON)
    run_obs(st, obs(contact=0.0), 40, ON)
    assert fsm.step(st, obs(rim=0.2), ON) == fsm.STAYED
    run_obs(st, obs(rim=1.0), 5, ON)
    assert fsm.step(st, obs(rim=0.2), ON) == fsm.STAYED


def test_a_off_keeps_old_behaviour():
    st = placed_state(pf.PARAMS)
    run_obs(st, obs(contact=0.0), 40, pf.PARAMS)
    assert fsm.step(st, obs(rim=0.2), pf.PARAMS) == fsm.LEFT
    assert st.zone is Zone.OUTSIDE


def test_a_does_not_touch_held():
    """放了又拿回（HELD → OUTSIDE）照舊。"""
    st = fsm.PlacementState()
    run_obs(st, obs(contact=0.5), 5, ON)
    assert st.zone is Zone.HELD
    assert fsm.step(st, obs(rim=0.2, contact=0.0), ON) == fsm.ABANDONED


# ── A＋C：管線 ────────────────────────────────────────────────────────────────

def pipeline(monkeypatch, params=ON):
    p = pf.make_pipeline(monkeypatch)
    p.configure_placement(params, pf.ROI)
    return p


def test_occluded_placed_item_is_not_prompted_and_stays(monkeypatch):
    """放下一件時前一件被擋住、看起來出框 → 不提示，之後拿走才問。"""
    p = pipeline(monkeypatch)
    placed(p)
    pf.run(p, 20, [(1, "milk", OUT)])                               # 沒碰手出框（被擋住）
    assert prompts(p) == []
    assert p._tracks[1].zone is Zone.PLACED
    assert p.control_events["placed_stayed_without_contact"] == 1


def test_c_item_last_seen_outside_then_gone_is_prompted(monkeypatch):
    """放在籃旁（籃外的手不算接觸）再拿走：最後在籃外、消失 → 提示，不要求碰手。"""
    p = pipeline(monkeypatch)
    placed(p)
    pf.run(p, 20, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, GRACE + 5, [])
    [m] = prompts(p)
    assert m["label"] == "milk" and m["track_id"] == 1
    assert p.control_events["removal_vanished_outside"] == 1


def test_c_prompted_once(monkeypatch):
    p = pipeline(monkeypatch)
    placed(p)
    pf.run(p, 20, [(1, "milk", OUT)])
    pf.run(p, GRACE * 3, [])
    assert len(prompts(p)) == 1


def test_c_vanished_inside_without_contact_still_not_prompted(monkeypatch):
    """籃內偵測閃掉、被擋住：照舊不提示。"""
    p = pipeline(monkeypatch)
    placed(p)
    pf.run(p, GRACE + 60, [])
    assert prompts(p) == []


def test_c_not_added_item_outside_gone_not_prompted(monkeypatch):
    p = pipeline(monkeypatch)
    pf.bring_in(p, 1, "milk", FLOOR_A, held=40)
    pf.run(p, 10, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, GRACE + 10, [])
    assert pf.sent(p) == [] and prompts(p) == []


def test_normal_take_out_still_prompts_once(monkeypatch):
    p = pipeline(monkeypatch)
    placed(p)
    take_out(p)
    pf.run(p, GRACE + 10, [])
    assert len(prompts(p)) == 1


def test_grabbed_and_gone_inside_still_prompts(monkeypatch):
    p = pipeline(monkeypatch)
    placed(p)
    grabbed_and_gone(p)
    pf.run(p, GRACE + 2, [])
    assert len(prompts(p)) == 1


def test_occluded_then_back_is_not_prompted(monkeypatch):
    """被擋住看起來出框、又完整出現：什麼都不問。"""
    p = pipeline(monkeypatch)
    placed(p)
    pf.run(p, 20, [(1, "milk", OUT)])
    pf.run(p, 30, [(1, "milk", FLOOR_A)])
    assert prompts(p) == []


def test_config_defaults_off_and_yaml_on():
    from recognition.config import Config, Placement
    assert Placement().placed_leave_contact_frames == 0
    assert Placement().vanish_outside_prompt is False
    pl = Config.load().placement
    assert pl.placed_leave_contact_frames == 30 and pl.vanish_outside_prompt is True


# ── C 的兩個限制────────

# 跨在籃框左緣：mask 約 1/4 在籃框內（rim_ratio 約 0.27），A 會判「擠出一半、維持放好」
HALF = (250, 440, 370, 560)
EXTRA = 60


def test_half_box_is_partly_outside(monkeypatch):
    p = pipeline(monkeypatch)
    placed(p)
    pf.run(p, 20, [(1, "milk", HALF)])
    r = p._tracks[1].last_rim_ratio
    assert 0.1 < r < ON.rim_inside_min and p._tracks[1].last_seen_outside


def test_rim_max_squeezed_half_out_then_occluded_not_prompted(monkeypatch):
    """擠出一半（A 維持放好）後被擋住消失 → 限制 rim 之後不提示。"""
    p = pipeline(monkeypatch, replace(ON, vanish_outside_rim_max=0.1))
    placed(p)
    pf.run(p, 20, [(1, "milk", HALF)])
    assert p.control_events["placed_stayed_without_contact"] == 1
    pf.run(p, GRACE + 60, [])
    assert prompts(p) == []


def test_without_limits_squeezed_half_out_then_gone_is_prompted(monkeypatch):
    """沒有限制：同一個情況會提示，這就是 看到的。"""
    p = pipeline(monkeypatch)
    placed(p)
    pf.run(p, 20, [(1, "milk", HALF)])
    pf.run(p, GRACE + 5, [])
    assert len(prompts(p)) == 1


def test_rim_max_fully_outside_still_prompted(monkeypatch):
    """R04 的情況：整件在籃外再拿走，照樣提示。"""
    p = pipeline(monkeypatch, replace(ON, vanish_outside_rim_max=0.1))
    placed(p)
    pf.run(p, 20, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, GRACE + 5, [])
    assert len(prompts(p)) == 1
    assert p.control_events["removal_vanished_outside"] == 1


def test_extra_frames_delay_outside_only_prompt(monkeypatch):
    p = pipeline(monkeypatch, replace(ON, vanish_outside_extra_frames=EXTRA))
    placed(p)
    pf.run(p, 20, [(1, "milk", OUT)])
    pf.run(p, GRACE + 5, [])
    assert prompts(p) == [], "還在多等的期間"
    pf.run(p, EXTRA, [])
    assert len(prompts(p)) == 1


def test_extra_frames_reappear_nearby_not_prompted(monkeypatch):
    """多等的期間在原位置附近換 ID 出現（例如 1–2 秒內回來）：不提示。"""
    p = pipeline(monkeypatch, replace(ON, vanish_outside_extra_frames=EXTRA))
    placed(p)
    pf.run(p, 20, [(1, "milk", OUT)])
    pf.run(p, GRACE + 10, [])
    pf.run(p, 10, [(2, "milk", OUT)])
    pf.run(p, EXTRA + 10, [(2, "milk", OUT)])
    assert prompts(p) == []


def test_extra_frames_do_not_delay_normal_grab(monkeypatch):
    """碰過手的一般消失照舊 grace 就提示，不多等。"""
    p = pipeline(monkeypatch, replace(ON, vanish_outside_extra_frames=EXTRA))
    placed(p)
    grabbed_and_gone(p)
    pf.run(p, GRACE + 2, [])
    assert len(prompts(p)) == 1


def test_limit_defaults_keep_old_c():
    from recognition.config import Config, Placement
    assert Placement().vanish_outside_rim_max == 1.0
    assert Placement().vanish_outside_extra_frames == 0
    pl = Config.load().placement
    assert pl.vanish_outside_rim_max == 0.1 and pl.vanish_outside_extra_frames == 60
