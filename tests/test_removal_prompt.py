"""取出提示：視覺端什麼時候送 ai_possible_removal、什麼時候不送。

沿用 test_placement_fsm 的腳本化偵測。`remove`
情境：放好、加入後，再把它拿出籃子 → 加入一次，並出現取出提示。
"""

import pytest

import test_placement_fsm as pf
from test_cart_control import FakeRecorder

OUT, FLOOR_A, FLOOR_B, hand_on = pf.OUT, pf.FLOOR_A, pf.FLOOR_B, pf.hand_on


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(pf.main, "PRODUCT_MAP", pf.PRODUCT_MAP)


def prompts(p, event="ai_possible_removal"):
    return [m for e, m in p.sio.events if e == event]


def placed(p, tid=1, product="milk", box=FLOOR_A):
    """拿進籃子、放下、等到加入，再靜置到手的接觸超過 removal_contact_frames。"""
    pf.bring_in(p, tid, product, box)
    pf.run(p, 50, [(tid, product, box)])
    assert pf.sent(p).count(product) >= 1


def take_out(p, tid=1, product="milk", box=FLOOR_A):
    pf.run(p, 5, [(tid, product, box)], [hand_on(box)])          # 手抓住
    pf.run(p, 5, [(tid, product, OUT)], [hand_on(OUT)])          # 拿出籃框


def test_remove_is_added_once_and_prompted_once(monkeypatch):
    rec = FakeRecorder()
    p = pf.make_pipeline(monkeypatch, recorder=rec)
    placed(p)
    take_out(p)
    pf.run(p, 30, [(1, "milk", OUT)], [hand_on(OUT)])
    assert pf.sent(p) == ["milk"], "不自動扣、也不再加"
    [m] = prompts(p)
    assert (m["label"], m["db_key"], m["track_id"]) == ("milk", "milk", 1)
    assert m["event_id"] and m["ts"]
    assert [r["prompt"] for r in rec.prompts] == ["removal"]
    assert p.control_events["removal"] == 1


def test_rearrange_inside_basket_is_not_prompted(monkeypatch):
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    pf.run(p, 10, [(1, "milk", FLOOR_B)], [hand_on(FLOOR_B)])    # 撥到另一邊
    pf.run(p, 30, [(1, "milk", FLOOR_B)])
    assert prompts(p) == []


def test_leaving_rim_without_hand_is_not_prompted(monkeypatch):
    """偵測抖動、籃子被推動：沒碰到手就離開籃框，不提示。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    pf.run(p, 3, [(1, "milk", OUT)])
    assert prompts(p) == []
    assert p.control_events["left_without_contact"] == 1


def test_not_added_item_is_not_prompted(monkeypatch):
    """還沒加入購物車就拿出來（place_takeback），沒有東西可以扣。"""
    p = pf.make_pipeline(monkeypatch)
    pf.bring_in(p, 1, "milk", FLOOR_A, held=40)
    take_out(p)
    assert pf.sent(p) == [] and prompts(p) == []


def test_deduplicated_track_is_not_prompted(monkeypatch):
    """被去重擋下的軌跡沒有被收錢，拿出來也不提示。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    pf.run(p, 3, [], [hand_on(FLOOR_A)])
    pf.run(p, 10, [(2, "milk", FLOOR_A)], [hand_on(FLOOR_A)])    # 籃內出生、被去重
    pf.run(p, 50, [(2, "milk", FLOOR_A)])
    assert pf.sent(p) == ["milk"]
    take_out(p, tid=2)
    assert prompts(p) == []


def test_taken_out_and_put_back_cancels_prompt(monkeypatch):
    rec = FakeRecorder()
    p = pf.make_pipeline(monkeypatch, recorder=rec)
    placed(p)
    take_out(p)
    [m] = prompts(p)
    pf.run(p, 5, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 30, [(1, "milk", FLOOR_A)])
    [c] = prompts(p, "ai_possible_removal_cancel")
    assert c["ref_event_id"] == m["event_id"]
    assert pf.sent(p) == ["milk"], "放回來不再加一次"
    assert [r["prompt"] for r in rec.prompts] == ["removal", "removal_cancel"]


def test_one_prompt_per_take_out(monkeypatch):
    """提示還沒收回時，同一條軌跡在籃外晃動不重複送。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    take_out(p)
    pf.run(p, 20, [(1, "milk", OUT)], [hand_on(OUT)])
    assert len(prompts(p)) == 1


def test_second_take_out_after_put_back_prompts_again(monkeypatch):
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    take_out(p)
    pf.run(p, 5, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 30, [(1, "milk", FLOOR_A)])
    take_out(p)
    assert len(prompts(p)) == 2


def test_offline_prompt_is_dropped_and_counted(monkeypatch):
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    p.sio.connected = False
    take_out(p)
    assert prompts(p) == []
    assert p.control_events["prompt_dropped_offline"] == 1
    assert len(p._pending) == 0, "提示不進加入購物車的重送佇列"


def test_placement_off_never_prompts(monkeypatch):
    p = pf.make_pipeline(monkeypatch, enabled=False)
    pf.bring_in(p, 1, "milk", FLOOR_A)
    pf.run(p, 30, [(1, "milk", FLOOR_A)])
    take_out(p)
    pf.run(p, 20, [(1, "milk", OUT)], [hand_on(OUT)])
    assert prompts(p) == []
    assert [e for e, _ in p.sio.events if e != "ai_detected_product"] == []


def test_prompts_csv_is_written(tmp_path, monkeypatch):
    from instrumentation import Recorder
    import csv
    rec = Recorder(str(tmp_path))
    p = pf.make_pipeline(monkeypatch, recorder=rec)
    placed(p)
    take_out(p)
    rec.close()
    rows = list(csv.DictReader(open(tmp_path / "prompts.csv", encoding="utf-8")))
    assert [(r["prompt"], r["label"], r["sent_ok"]) for r in rows] == [("removal", "milk", "1")]


def test_config_removal_contact_frames():
    from recognition.config import Config
    assert Config.load().placement.removal_contact_frames == 30


# ── 第二種觸發：碰到手之後消失───────────────────────────
# 商品被握住時 YOLO 偵測不到，軌跡直接消失、不會離開籃框

GRACE = pf.PARAMS.removal_grace_frames


def grabbed_and_gone(p, hand_frames=10, box=FLOOR_A):
    """手抓住（看得到商品）→ 商品被握住偵測不到、只剩手 → 手離開，畫面空了。"""
    pf.run(p, 5, [(1, "milk", box)], [hand_on(box)])
    pf.run(p, hand_frames, [], [hand_on(box)])


def test_vanished_after_contact_is_prompted_after_hand_leaves(monkeypatch):
    rec = FakeRecorder()
    p = pf.make_pipeline(monkeypatch, recorder=rec)
    placed(p)
    grabbed_and_gone(p)
    assert prompts(p) == [], "手還在籃框內：可能只是擋住"
    pf.run(p, GRACE - 1, [])
    assert prompts(p) == [], "手離開後還要等一下"
    pf.run(p, 2, [])
    [m] = prompts(p)
    assert m["label"] == "milk" and m["track_id"] == 1
    assert p.control_events["removal_vanished"] == 1
    assert pf.sent(p) == ["milk"]


def test_vanished_then_same_id_back_is_not_prompted(monkeypatch):
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    grabbed_and_gone(p)
    pf.run(p, 5, [])
    pf.run(p, GRACE + 10, [(1, "milk", FLOOR_A)])
    assert prompts(p) == []


def test_vanished_then_new_id_at_same_place_is_not_prompted(monkeypatch):
    """撥動時換 ID：新軌跡出現在原位置附近，算商品還在。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    grabbed_and_gone(p)
    shifted = (FLOOR_A[0] + 20, FLOOR_A[1], FLOOR_A[2] + 20, FLOOR_A[3])
    pf.run(p, GRACE + 30, [(2, "milk", shifted)])
    assert prompts(p) == []
    assert p.control_events["vanished_reappeared"] == 1
    assert pf.sent(p) == ["milk"], "新 ID 在籃內出生，被去重擋下"


def test_vanished_then_new_id_far_away_is_prompted(monkeypatch):
    """撥到很遠的地方又換 ID：分不出是同一件，偏向提示（不提示的話顧客會被收錢）。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    grabbed_and_gone(p)
    pf.run(p, GRACE + 5, [(2, "milk", FLOOR_B)])
    assert len(prompts(p)) == 1


def test_vanished_without_contact_is_not_prompted(monkeypatch):
    """沒碰到手就不見（偵測閃掉、被別的商品擋住）。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    pf.run(p, GRACE + 60, [])
    assert prompts(p) == []


def test_hand_lingering_longer_than_forget_window_still_prompts(monkeypatch):
    """手在籃子裡待超過 90 幀，軌跡已被淘汰，手離開後仍要提示。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    grabbed_and_gone(p, hand_frames=120)
    assert 1 not in p._tracks, "前提：軌跡已被 IDTracker 淘汰"
    assert prompts(p) == []
    pf.run(p, GRACE + 2, [])
    assert len(prompts(p)) == 1


def test_hand_outside_rim_does_not_delay_prompt(monkeypatch):
    """籃框外的手（旁觀者）不算「手還在籃子裡」。"""
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    grabbed_and_gone(p)
    pf.run(p, GRACE + 2, [], [(1150, 600, 1270, 710)])
    assert len(prompts(p)) == 1


def test_vanished_not_added_item_is_not_prompted(monkeypatch):
    p = pf.make_pipeline(monkeypatch)
    pf.bring_in(p, 1, "milk", FLOOR_A, held=40)       # 還拿在手上，沒有加入
    pf.run(p, 10, [], [hand_on(FLOOR_A)])
    pf.run(p, GRACE + 10, [])
    assert pf.sent(p) == [] and prompts(p) == []


def test_vanished_is_prompted_once(monkeypatch):
    p = pf.make_pipeline(monkeypatch)
    placed(p)
    grabbed_and_gone(p)
    pf.run(p, GRACE * 3, [])
    assert len(prompts(p)) == 1


def test_vanished_placement_off_never_prompts(monkeypatch):
    p = pf.make_pipeline(monkeypatch, enabled=False)
    pf.bring_in(p, 1, "milk", FLOOR_A)
    pf.run(p, 50, [(1, "milk", FLOOR_A)])
    grabbed_and_gone(p)
    pf.run(p, GRACE * 2, [])
    assert prompts(p) == []
