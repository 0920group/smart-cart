"""手動加入的商品也要偵測取出。

做法：門檻調到 1 以上讓每次取樣都棄權，就是資料庫認不出來的商品。
"""

import pytest

import test_placement_fsm as pf

OUT, FLOOR_A, hand_on = pf.OUT, pf.FLOOR_A, pf.hand_on


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(pf.main, "PRODUCT_MAP", pf.PRODUCT_MAP)


def prompts(p, event):
    return [m for e, m in p.sio.events if e == event]


def gave_up_in_basket(monkeypatch, **kw):
    """一件認不出來的商品放在籃子裡，已經跳出無法辨識提示。回傳 (pipeline, event_id)。"""
    p = pf.make_pipeline(monkeypatch, **kw)
    p.threshold = 1.01
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 5, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 80, [(1, "milk", FLOOR_A)])
    [m] = prompts(p, "ai_unrecognized_item")
    return p, m["event_id"]


def take_out(p):
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 10, [(1, "milk", OUT)], [hand_on(OUT)])


def test_manual_item_taken_out_gets_removal_prompt_with_chosen_product(monkeypatch):
    p, eid = gave_up_in_basket(monkeypatch)
    p.note_manual_add(eid, "water")
    pf.run(p, 2, [(1, "milk", FLOOR_A)])
    assert p._tracks[1].manual_added and p.control_events["manual_add_bound"] == 1
    take_out(p)
    [m] = prompts(p, "ai_possible_removal")
    assert m["db_key"] == "water", "提示的是顧客選的商品，不是檢索猜的"


def test_without_manual_add_there_is_no_removal_prompt(monkeypatch):
    """對照：只提示過、顧客沒加入，購物車裡沒有這件，拿出來不能問要不要扣。"""
    p, _ = gave_up_in_basket(monkeypatch)
    take_out(p)
    assert prompts(p, "ai_possible_removal") == []


def test_manual_item_vanishing_after_hand_contact_gets_prompt(monkeypatch):
    """握住時常偵測不到、軌跡直接消失，要走消失路徑。"""
    p, eid = gave_up_in_basket(monkeypatch)
    p.note_manual_add(eid, "water")
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, pf.PARAMS.removal_grace_frames + 3, [])
    [m] = prompts(p, "ai_possible_removal")
    assert m["db_key"] == "water"


def test_taken_out_and_put_back_is_not_added_again(monkeypatch):
    """手動加入的燕麥奶之後又被自動加入。同一條軌跡放回來不能再加。"""
    p, eid = gave_up_in_basket(monkeypatch)
    p.note_manual_add(eid, "milk")
    pf.run(p, 2, [(1, "milk", FLOOR_A)])
    p.threshold = 0.70                    # 這次認得出來
    take_out(p)
    [m] = prompts(p, "ai_possible_removal")
    pf.run(p, 5, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, pf.PARAMS.release_frames + 40, [(1, "milk", FLOOR_A)])
    assert pf.sent(p) == []
    [c] = prompts(p, "ai_possible_removal_cancel")
    assert c["ref_event_id"] == m["event_id"]


def test_appearance_change_in_basket_does_not_add_again(monkeypatch):
    """手動加入的商品在籃子裡翻面：外觀變很多也不能當成 ID 交換。"""
    p, eid = gave_up_in_basket(monkeypatch, verify_every=10)
    p.note_manual_add(eid, "milk")
    pf.run(p, 2, [(1, "milk", FLOOR_A)])
    p.threshold = 0.70
    swaps = p.control_events["swap_after_settle"]
    pf.run(p, 60, [(1, "water", FLOOR_A)])
    assert pf.sent(p) == []
    assert p.control_events["swap_after_settle"] == swaps
    assert p.control_events["manual_appearance_changed"] >= 1
    assert p._tracks[1].manual_added


def test_new_product_after_manual_item_left_is_still_charged(monkeypatch):
    """手動加入的拿走、同一個 ID 換成別的商品放進來：新商品要收錢。"""
    p, eid = gave_up_in_basket(monkeypatch, verify_every=10)
    p.note_manual_add(eid, "milk")
    pf.run(p, 2, [(1, "milk", FLOOR_A)])
    p.threshold = 0.70
    take_out(p)
    pf.run(p, 30, [(1, "water", OUT)], [hand_on(OUT)])
    pf.run(p, 30, [(1, "water", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, pf.PARAMS.release_frames + 40, [(1, "water", FLOOR_A)])
    assert pf.sent(p) == ["water"]


@pytest.mark.parametrize("event_id,db_key", [("no_such_event", "water"), (None, "not_in_map")])
def test_unbindable_manual_add_is_ignored_and_counted(monkeypatch, event_id, db_key):
    p, eid = gave_up_in_basket(monkeypatch)
    p.note_manual_add(event_id or eid, db_key)
    pf.run(p, 2, [(1, "milk", FLOOR_A)])
    assert not p._tracks[1].manual_added and p._tracks[1].gave_up
    assert p.control_events["manual_add_unbound"] == 1


def test_manual_add_after_track_forgotten_is_harmless(monkeypatch):
    p, eid = gave_up_in_basket(monkeypatch, forget_after_frames=10)
    pf.run(p, 20, [])
    p.note_manual_add(eid, "water")
    pf.run(p, 2, [])
    assert p.control_events["manual_add_unbound"] == 1


# ── 手動加入的外觀例外拿掉（部署設定 manual_keep_on_change: false）────

from dataclasses import replace  # noqa: E402


def manual_in_basket_gated(monkeypatch):
    """同款件數判斷開著、拿掉例外：一件認不出來的牛奶手動加入、放在籃子裡。"""
    p, eid = gave_up_in_basket(monkeypatch, verify_every=10)
    p.configure_placement(replace(pf.PARAMS, visible_count_gate=True, covisible_frames=5,
                                  manual_keep_on_change=False), pf.ROI)
    p.note_manual_add(eid, "milk")
    pf.run(p, 2, [(1, "milk", FLOOR_A)])
    p.cart_ledger.replace({"milk": 1, "water": 1})     # 水也是先前手動加入、在購物車裡
    return p


def test_manual_track_moving_onto_another_item_drops_the_label(monkeypatch):
    """手動加入牛奶糖的那條軌跡換到水上，拿水時跳牛奶糖。拿掉例外後要重新辨識，
    認出是購物車裡已有的水 → 不重加；拿走時提示的是水，不是手動加入的那件。"""
    p = manual_in_basket_gated(monkeypatch)
    p.threshold = 0.70
    pf.run(p, 60, [(1, "water", FLOOR_A)])
    assert p.control_events["swap_after_settle"] == 1
    assert pf.sent(p) == [], "水已在購物車、看得到的沒有比較多，不重加"
    take_out(p)
    pf.run(p, 40, [(1, "water", OUT)], [hand_on(OUT)])
    assert [m["db_key"] for m in prompts(p, "ai_possible_removal")] == ["water"]


def test_manual_item_flipped_and_unrecognized_is_not_asked_again(monkeypatch):
    """翻面後外觀大變、又認不出來：用它接手的那件（牛奶）比對購物車，不再跳無法辨識。"""
    p = manual_in_basket_gated(monkeypatch)
    pf.run(p, 80, [(1, "water", FLOOR_A)])             # 門檻 1.01：還是認不出來
    assert p.control_events["swap_after_settle"] == 1
    assert len(prompts(p, "ai_unrecognized_item")) == 1, "只有最初那一次"
    assert pf.sent(p) == []


def test_manual_keep_on_change_deployed_off():
    from recognition.config import Config, Placement
    assert Placement().manual_keep_on_change is True
    assert Config.load().placement.manual_keep_on_change is False
