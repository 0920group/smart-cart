"""同款件數不超過畫面上同時看到的件數。

一包牛奶糖翻 5 次，購物車變 5 件。軌跡一斷或被判成 ID 交換，新的軌跡就當成
新商品，去重又比不過翻面後的外觀。這裡的新軌跡刻意用 dedup_window=0 排除去重，只看件數
判斷本身；沒有開判斷的對照組要看得到多算，測試才有意義。
"""

from dataclasses import replace

import pytest

import test_placement_fsm as pf
from recognition.config import Config
from recognition.visible_count import (CartLedger, VisibleStreak, count_objects, gate_holds,
                                       should_release)

OUT, FLOOR_A, FLOOR_B, hand_on = pf.OUT, pf.FLOOR_A, pf.FLOOR_B, pf.hand_on
SETTLE = pf.PARAMS.release_frames + 25
COVISIBLE = 5


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(pf.main, "PRODUCT_MAP", pf.PRODUCT_MAP)


def make(monkeypatch, gate=True, dedup_window=0.0):
    p = pf.make_pipeline(monkeypatch, dedup_window=dedup_window)
    p.configure_placement(replace(pf.PARAMS, visible_count_gate=gate, covisible_frames=COVISIBLE),
                          pf.ROI)
    return p


def add(p, tid=1, product="milk", box=FLOOR_A):
    pf.bring_in(p, tid, product, box)
    pf.run(p, SETTLE, [(tid, product, box)])


def appear_inside(p, tid, product="milk", box=FLOOR_A, others=()):
    """手遮住之後出現的新軌跡（籃內出生），others 是同時看得到的其他商品。"""
    objs = list(others) + [(tid, product, box)]
    pf.run(p, 3, objs, [hand_on(box)])
    pf.run(p, SETTLE, objs)


def take_out(p, tid=1, product="milk", box=FLOOR_A):
    pf.run(p, 3, [(tid, product, box)], [hand_on(box)])
    pf.run(p, 10, [(tid, product, OUT)], [hand_on(OUT)])


def prompts(p, event):
    return [m for e, m in p.sio.events if e == event]


def backend_counts(p, **counts):
    """後端已經處理完：送出中的都有結果了，副本換成後端說的數字。"""
    p.cart_ledger._inflight.clear()
    p.cart_ledger.replace(counts)


# ── 純函式 ───────────────────────────────────────────────────────────────────

def test_ledger_counts_backend_plus_unanswered_emits():
    led = CartLedger()
    led.replace({"milk": 2, "water": 0})
    led.note_emit("e1", "milk")
    assert led.count("milk") == 3 and led.count("water") == 0
    led.resolve("e1")
    assert led.count("milk") == 2


def test_ledger_replace_keeps_unanswered_emits():
    led = CartLedger()
    led.note_emit("e1", "milk")
    led.replace({})
    assert led.count("milk") == 1, "後端的通知可能比這筆送出早，不能蓋掉"


def test_ledger_resolve_unknown_event_is_harmless():
    led = CartLedger()
    led.resolve("nope")
    assert led.count("milk") == 0


@pytest.mark.parametrize("boxes,expected", [
    ([], 0),
    ([(0, 0, 10, 10)], 1),
    ([(0, 0, 10, 10), (100, 0, 110, 10)], 2),
    ([(0, 0, 10, 10), (1, 1, 9, 9)], 1),              # 小框包在大框裡，IoU 低但是同一件
    ([(0, 0, 10, 10), (9, 0, 19, 10)], 2),            # 只碰到邊
])
def test_count_objects(boxes, expected):
    assert count_objects(boxes, 0.5) == expected


def test_streak_needs_consecutive_frames():
    s = VisibleStreak(3)
    for _ in range(2):
        s.update({"milk": 2})
    assert s.stable("milk") == 0
    s.update({"milk": 2})
    assert s.stable("milk") == 2


def test_streak_keeps_lower_count_when_higher_breaks():
    s = VisibleStreak(2)
    s.update({"milk": 2})
    s.update({"milk": 1})
    s.update({"milk": 1})
    assert s.stable("milk") == 1
    s.update({"milk": 2})
    assert s.stable("milk") == 1, "第 2 件才剛出現"


def test_streak_resets_when_label_disappears():
    s = VisibleStreak(1)
    s.update({"milk": 1})
    s.update({})
    assert s.stable("milk") == 0


@pytest.mark.parametrize("counted,visible,holds", [
    (0, 0, False), (0, 1, False), (1, 1, True), (1, 0, True), (1, 2, False), (2, 2, True),
])
def test_gate_holds(counted, visible, holds):
    assert gate_holds(counted, visible) is holds


@pytest.mark.parametrize("counted,visible,release", [
    (0, 1, False),      # 確認取出但商品還在：不加回
    (1, 1, False), (1, 2, True), (0, 2, True), (2, 2, False),
])
def test_should_release(counted, visible, release):
    assert should_release(counted, visible) is release


# ── 翻面、斷軌 ───────────────────────────────────────────────────────────────

def test_control_without_gate_new_track_is_charged_again(monkeypatch):
    """對照：沒有件數判斷時會多算。"""
    p = make(monkeypatch, gate=False)
    add(p)
    appear_inside(p, 2)
    assert pf.sent(p) == ["milk", "milk"]


def test_new_track_for_same_item_is_not_charged_again(monkeypatch):
    p = make(monkeypatch)
    add(p)
    appear_inside(p, 2)
    assert pf.sent(p) == ["milk"]
    assert p._tracks[2].count_suppressed and p.control_events["visible_count_suppressed"] == 1


def test_many_new_tracks_stay_at_one(monkeypatch):
    p = make(monkeypatch)
    add(p)
    for tid in range(2, 7):
        appear_inside(p, tid)
    assert pf.sent(p) == ["milk"]


def test_suppressed_track_is_logged(monkeypatch):
    p = make(monkeypatch)
    p.rec = pf.FakeRecorder()
    add(p)
    appear_inside(p, 2)
    reasons = [r["suppress_reason"] for r in p.rec.emits if r["suppressed"]]
    assert "visible_count" in reasons


def test_different_product_is_still_added(monkeypatch):
    p = make(monkeypatch)
    add(p)
    appear_inside(p, 2, product="water", box=FLOOR_B, others=[(1, "milk", FLOOR_A)])
    assert pf.sent(p) == ["milk", "water"]


# ── 真的有兩件 ───────────────────────────────────────────────────────────────

def test_second_item_while_first_visible_is_added(monkeypatch):
    p = make(monkeypatch)
    add(p)
    first = (1, "milk", FLOOR_A)
    pf.run(p, 5, [first, (2, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 25, [first, (2, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    pf.run(p, SETTLE, [first, (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk", "milk"]


def test_second_item_with_first_hidden_is_added_when_both_seen(monkeypatch):
    p = make(monkeypatch)
    add(p)
    appear_inside(p, 2, box=FLOOR_B)
    assert pf.sent(p) == ["milk"], "第一件被遮住，只看得到一件"
    pf.run(p, COVISIBLE + 2, [(1, "milk", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk", "milk"]
    assert p.control_events["visible_count_released"] == 1


def test_stacked_second_item_stays_uncharged(monkeypatch):
    """代價：下面那件一直看不到就少收。"""
    p = make(monkeypatch)
    add(p)
    appear_inside(p, 2)
    pf.run(p, 100, [(2, "milk", FLOOR_A)])
    assert pf.sent(p) == ["milk"]


def test_brief_covisibility_is_not_two_items(monkeypatch):
    p = make(monkeypatch)
    add(p)
    appear_inside(p, 2, box=FLOOR_B)
    pf.run(p, COVISIBLE - 2, [(1, "milk", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk"]


def test_split_box_is_not_two_items(monkeypatch):
    """同一件被拆成兩個高度重疊的框。"""
    p = make(monkeypatch)
    add(p)
    x1, y1, x2, y2 = FLOOR_A
    inner = (x1 + 10, y1 + 10, x2 - 10, y2 - 10)
    pf.run(p, SETTLE * 2, [(1, "milk", FLOOR_A), (2, "milk", inner)])
    assert pf.sent(p) == ["milk"]


def test_same_product_held_outside_rim_is_not_counted(monkeypatch):
    """第二件還拿在籃外，已經投票有標籤，但還沒放進來，不能當成籃子裡有兩件。"""
    p = make(monkeypatch)
    add(p)
    appear_inside(p, 3)
    assert p._tracks[3].count_suppressed
    pf.run(p, 25, [(3, "milk", FLOOR_A), (2, "milk", OUT)], [hand_on(OUT)])
    assert p._tracks[2].pending_label == "milk" and p._tracks[2].zone is pf.Zone.OUTSIDE
    assert pf.sent(p) == ["milk"]


def test_dedup_release_needs_stable_covisibility(monkeypatch):
    """去重擋下的軌跡同框也要連續幾幀才補送，一閃而過的拆框不能收第二次錢。"""
    p = make(monkeypatch, dedup_window=20.0)
    add(p)
    appear_inside(p, 2, box=FLOOR_B)
    assert p._tracks[2].suppressed_by is not None, "前提：被去重擋下"
    pf.run(p, COVISIBLE - 2, [(1, "milk", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk"]
    pf.run(p, COVISIBLE + 2, [(1, "milk", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk", "milk"]


def test_third_item_needs_three_visible(monkeypatch):
    p = make(monkeypatch)
    add(p)
    backend_counts(p, milk=2)
    appear_inside(p, 2, box=FLOOR_B, others=[(1, "milk", FLOOR_A)])
    pf.run(p, 30, [(1, "milk", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk"], "看得到 2 件、購物車也是 2 件"


# ── 取出提示 ─────────────────────────────────────────────────────────────────

def test_suppressed_track_gets_removal_prompt(monkeypatch):
    p = make(monkeypatch)
    add(p)
    appear_inside(p, 2)
    take_out(p, tid=2)
    [m] = prompts(p, "ai_possible_removal")
    assert m["db_key"] == "milk"


def test_put_back_as_new_track_cancels_open_prompt(monkeypatch):
    """放回來變成新軌跡時收回取出提示。"""
    p = make(monkeypatch)
    add(p)
    take_out(p)
    [prompt] = prompts(p, "ai_possible_removal")
    appear_inside(p, 2)
    assert pf.sent(p) == ["milk"]
    [cancel] = prompts(p, "ai_possible_removal_cancel")
    assert cancel["ref_event_id"] == prompt["event_id"]


def test_put_back_cancels_the_open_prompt_not_an_answered_one(monkeypatch):
    """視覺端不知道提示答了沒。答過的舊 id 還在清單裡時，要收回的是剛跳出來、還開著的那個。"""
    p = make(monkeypatch)
    add(p)
    p._open_removals["milk"] = ["answered-earlier"]
    take_out(p)
    [prompt] = prompts(p, "ai_possible_removal")
    appear_inside(p, 2)
    [cancel] = prompts(p, "ai_possible_removal_cancel")
    assert cancel["ref_event_id"] == prompt["event_id"]


def test_answered_prompt_is_forgotten_when_cart_has_none_left(monkeypatch):
    """取出確認、結帳、換顧客後購物車沒有這款，舊提示沒有東西可以收回。"""
    p = make(monkeypatch)
    add(p)
    take_out(p)
    assert p._open_removals["milk"]
    backend_counts(p)
    # 空畫面不會走到件數判斷；新軌跡定論要好幾幀，第一幀看到東西時清掉就來得及
    pf.run(p, 1, [(2, "milk", FLOOR_A)])
    assert not p._open_removals.get("milk")


def test_open_prompt_is_kept_while_cart_still_has_it(monkeypatch):
    p = make(monkeypatch)
    add(p)
    take_out(p)
    [prompt] = prompts(p, "ai_possible_removal")
    backend_counts(p, milk=1)
    pf.run(p, 1, [(2, "milk", FLOOR_A)])
    assert p._open_removals["milk"] == [prompt["event_id"]]


def test_control_without_gate_put_back_is_charged_and_not_cancelled(monkeypatch):
    p = make(monkeypatch, gate=False)
    add(p)
    take_out(p)
    appear_inside(p, 2)
    assert pf.sent(p) == ["milk", "milk"]
    assert prompts(p, "ai_possible_removal_cancel") == []


def test_prompt_is_cancelled_only_once(monkeypatch):
    p = make(monkeypatch)
    add(p)
    take_out(p)
    appear_inside(p, 2)
    appear_inside(p, 3)
    assert len(prompts(p, "ai_possible_removal_cancel")) == 1


def test_track_whose_prompt_was_cancelled_by_new_track_prompts_again(monkeypatch):
    """
    新軌跡被件數判斷擋下、收回了原軌跡的提示。原軌跡之後放回、再拿出來，還是要提示，
    而且放下時不能對已收回的提示再送一次收回。
    """
    p = make(monkeypatch)
    add(p)
    take_out(p)
    appear_inside(p, 2)
    assert len(prompts(p, "ai_possible_removal_cancel")) == 1
    pf.run(p, 30, [])
    pf.bring_in(p, 1, "milk", FLOOR_A)
    pf.run(p, SETTLE, [(1, "milk", FLOOR_A)])
    assert len(prompts(p, "ai_possible_removal_cancel")) == 1
    take_out(p)
    assert len(prompts(p, "ai_possible_removal")) == 2


def test_new_track_does_not_cancel_while_taken_out_item_is_visible_outside(monkeypatch):
    """
    牛奶拿在籃外、取出提示開著，籃內出現一條被認成牛奶的新軌跡。
    它不可能是放回來的那一件，不能收回提示，否則拿出去的照樣收錢。新軌跡本身也不加入。
    """
    p = make(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 10, [(1, "milk", OUT)], [hand_on(OUT)])
    [prompt] = prompts(p, "ai_possible_removal")
    objs = [(1, "milk", OUT), (2, "milk", FLOOR_B)]
    pf.run(p, 3, objs, [hand_on(FLOOR_B)])
    pf.run(p, SETTLE, objs)
    assert prompts(p, "ai_possible_removal_cancel") == []
    assert pf.sent(p) == ["milk"]
    assert p._open_removals["milk"] == [prompt["event_id"]]


def test_new_track_cancels_once_taken_out_item_is_no_longer_seen(monkeypatch):
    """籃外那件看不到了（真的放回來變成新軌跡），照樣收回。"""
    p = make(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 10, [(1, "milk", OUT)], [hand_on(OUT)])
    [prompt] = prompts(p, "ai_possible_removal")
    appear_inside(p, 2, box=FLOOR_B)
    [cancel] = prompts(p, "ai_possible_removal_cancel")
    assert cancel["ref_event_id"] == prompt["event_id"]


def test_same_track_put_back_cancels_once(monkeypatch):
    p = make(monkeypatch)
    add(p)
    take_out(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, SETTLE, [(1, "milk", FLOOR_A)])
    appear_inside(p, 2)
    assert len(prompts(p, "ai_possible_removal_cancel")) == 1
    assert pf.sent(p) == ["milk"]


def test_hand_grab_does_not_reset_track_and_prompt_still_fires(monkeypatch):
    """橘子、檸檬：手握著時外觀劇變，軌跡被重設，拿出去就沒有取出提示。"""
    p = make(monkeypatch)
    p.verify_every = 5
    add(p)
    pf.run(p, 15, [(1, "water", FLOOR_A)], [hand_on(FLOOR_A)])
    assert p.control_events["swap_after_settle"] == 0
    pf.run(p, 10, [(1, "water", OUT)], [hand_on(OUT)])
    [m] = prompts(p, "ai_possible_removal")
    assert m["db_key"] == "milk"


def test_control_without_gate_hand_grab_loses_the_prompt(monkeypatch):
    p = make(monkeypatch, gate=False)
    p.verify_every = 5
    add(p)
    pf.run(p, 15, [(1, "water", FLOOR_A)], [hand_on(FLOOR_A)])
    assert p.control_events["swap_after_settle"] == 1
    pf.run(p, 10, [(1, "water", OUT)], [hand_on(OUT)])
    assert prompts(p, "ai_possible_removal") == []


def test_real_swap_after_hand_leaves_is_still_charged(monkeypatch):
    """手離開之後才確認外觀：真的換成別的商品，還是要收到錢。"""
    p = make(monkeypatch)
    p.verify_every = 5
    add(p)
    pf.run(p, 5, [(1, "water", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 60, [(1, "water", FLOOR_A)])
    assert pf.sent(p) == ["milk", "water"]


# ── 認不出來 ─────────────────────────────────────────────────────────────────

def test_gave_up_on_item_already_in_cart_does_not_ask_again(monkeypatch):
    """青蘋果：放回來又跳手動加入，照著加就變 2 個。"""
    p = make(monkeypatch)
    add(p)
    take_out(p)
    p.threshold = 1.01
    appear_inside(p, 2)
    pf.run(p, 60, [(2, "milk", FLOOR_A)])
    assert prompts(p, "ai_unrecognized_item") == []
    assert len(prompts(p, "ai_possible_removal_cancel")) == 1
    assert p._tracks[2].count_suppressed and p._tracks[2].emitted and not p._tracks[2].gave_up


def test_control_without_gate_gave_up_asks_again(monkeypatch):
    p = make(monkeypatch, gate=False)
    add(p)
    p.threshold = 1.01
    appear_inside(p, 2)
    pf.run(p, 60, [(2, "milk", FLOOR_A)])
    assert len(prompts(p, "ai_unrecognized_item")) == 1


def test_gave_up_with_empty_cart_still_prompts(monkeypatch):
    p = make(monkeypatch)
    p.threshold = 1.01
    add(p)
    assert pf.sent(p) == []
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    assert len(prompts(p, "ai_unrecognized_item")) == 1


def test_gave_up_on_other_product_still_prompts(monkeypatch):
    p = make(monkeypatch)
    add(p)
    p.threshold = 1.01
    first = (1, "milk", FLOOR_A)
    appear_inside(p, 2, product="water", box=FLOOR_B, others=[first])
    pf.run(p, 60, [first, (2, "water", FLOOR_B)])
    assert [m["top_label"] for m in prompts(p, "ai_unrecognized_item")] == ["water"]


def test_gave_up_second_visible_item_still_prompts(monkeypatch):
    """第一件還看得到，第二件最像同款但認不出來：真的多一件，要問顧客。"""
    p = make(monkeypatch)
    add(p)
    p.threshold = 1.01
    first = (1, "milk", FLOOR_A)
    appear_inside(p, 2, box=FLOOR_B, others=[first])
    pf.run(p, 60, [first, (2, "milk", FLOOR_B)])
    assert len(prompts(p, "ai_unrecognized_item")) == 1


# ── 和後端同步 ───────────────────────────────────────────────────────────────

def test_confirmed_removal_lets_same_product_be_added_again(monkeypatch):
    p = make(monkeypatch)
    add(p)
    take_out(p)
    backend_counts(p)
    appear_inside(p, 2)
    assert pf.sent(p) == ["milk", "milk"]


def test_item_deleted_from_cart_is_not_added_back_on_same_track(monkeypatch):
    """確認取出或刪掉商品，但東西還在籃子裡，不自動加回。"""
    p = make(monkeypatch)
    add(p)
    appear_inside(p, 2)
    backend_counts(p)
    pf.run(p, 60, [(2, "milk", FLOOR_A)])
    assert pf.sent(p) == ["milk"]


def test_next_customer_starts_empty(monkeypatch):
    p = make(monkeypatch)
    add(p)
    backend_counts(p)
    pf.run(p, 5, [])
    add(p, tid=2)
    assert pf.sent(p) == ["milk", "milk"]


def test_preexisting_cart_item_blocks_add(monkeypatch):
    """手動從其他入口加過的，也算進購物車。"""
    p = make(monkeypatch)
    backend_counts(p, milk=1)
    add(p)
    assert pf.sent(p) == []


def test_expired_signal_is_no_longer_counted(monkeypatch):
    p = make(monkeypatch)
    p.cart_ledger.note_emit("e", "milk")
    p._pending.append((0.0, {"event_id": "e", "emit_ts": 0.0, "display_name": "x"}))
    p._expire_pending()
    assert p.cart_ledger.count("milk") == 0


def test_replay_keeps_counting_after_retry_age(monkeypatch):
    """replay 沒有後端，送出都在佇列裡，過期不代表這一段沒加入。"""
    p = make(monkeypatch)
    p.ledger_local_only = True
    p.cart_ledger.note_emit("e", "milk")
    p._pending.append((0.0, {"event_id": "e", "emit_ts": 0.0, "display_name": "x"}))
    p._expire_pending()
    assert p.cart_ledger.count("milk") == 1


def test_reset_clears_ledger(monkeypatch):
    p = make(monkeypatch)
    add(p)
    p.reset_cart_ledger()
    assert p.cart_ledger.count("milk") == 0
    assert p._visible.stable("milk") == 0
    assert p._open_removals == {}


def test_offline_emit_is_counted(monkeypatch):
    p = make(monkeypatch)
    p.sio = pf.FakeSio(connected=False)
    add(p)
    appear_inside(p, 2)
    assert p.cart_ledger.count("milk") == 1
    assert p._tracks[2].count_suppressed


# ── 設定 ─────────────────────────────────────────────────────────────────────

def test_gate_off_when_placement_inactive(monkeypatch):
    p = pf.make_pipeline(monkeypatch, enabled=False)
    assert not p._count_gate_on


def test_old_config_without_the_key_stays_off(tmp_path):
    from recognition.config import Placement
    assert Placement().visible_count_gate is False


def test_deployed_config_turns_gate_on_and_env_overrides(monkeypatch):
    monkeypatch.delenv("RECOG_VISIBLE_COUNT", raising=False)
    assert Config.load().placement.visible_count_gate is True
    monkeypatch.setenv("RECOG_VISIBLE_COUNT", "0")
    assert Config.load().placement.visible_count_gate is False


def test_manifest_records_gate(monkeypatch):
    p = make(monkeypatch)
    assert p.placement_info["visible_count_gate"] is True
    assert p.placement_info["covisible_frames"] == COVISIBLE


# ── 發現的取出提示問題 ──────────────────────────────────────────

def swap_to_successor(p, successor=2, product="milk", box=FLOOR_A):
    """手碰著的時候軌跡斷掉，新軌跡在原位接手，還來不及定論。"""
    pf.run(p, 3, [(1, "milk", box)], [hand_on(box)])
    pf.run(p, 3, [(successor, product, box)], [hand_on(box)])


def test_successor_taken_out_before_settling_prompts(monkeypatch):
    """問題一：接手的軌跡還沒定論就被拿走，商品留在購物車裡沒有人問。"""
    p = make(monkeypatch)
    add(p)
    swap_to_successor(p)
    assert prompts(p, "ai_possible_removal") == []
    pf.run(p, 5, [(2, "milk", OUT)], [hand_on(OUT)])
    [m] = prompts(p, "ai_possible_removal")
    assert m["db_key"] == "milk"
    assert pf.sent(p) == ["milk"], "只提示，不動購物車"


def test_successor_that_gave_up_taken_out_prompts(monkeypatch):
    """實際情況：軌跡 13 已經放棄，放棄的軌跡離開籃框原本什麼都不做。"""
    p = make(monkeypatch)
    add(p)
    swap_to_successor(p)
    p._tracks[2].gave_up = True
    pf.run(p, 5, [(2, "milk", OUT)], [hand_on(OUT)])
    assert len(prompts(p, "ai_possible_removal")) == 1


def test_successor_vanishing_in_hand_prompts(monkeypatch):
    p = make(monkeypatch)
    add(p)
    swap_to_successor(p)
    pf.run(p, pf.PARAMS.removal_grace_frames + 5, [])
    [m] = prompts(p, "ai_possible_removal")
    assert m["db_key"] == "milk", "提示要寫出是哪個商品"


def test_inheritance_passes_through_a_second_successor(monkeypatch):
    p = make(monkeypatch)
    add(p)
    swap_to_successor(p)
    pf.run(p, 3, [(3, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 5, [(3, "milk", OUT)], [hand_on(OUT)])
    assert len(prompts(p, "ai_possible_removal")) == 1


def test_successor_staying_in_basket_stays_one_without_prompt(monkeypatch):
    p = make(monkeypatch)
    add(p)
    swap_to_successor(p)
    pf.run(p, SETTLE, [(2, "milk", FLOOR_A)])
    assert pf.sent(p) == ["milk"]
    assert prompts(p, "ai_possible_removal") == []


def test_track_reset_by_swap_still_asks_about_the_item_in_cart(monkeypatch):
    """定論後被判 ID 交換，軌跡重來；還沒有新定論就被拿走，問的是原本購物車裡那件。"""
    p = make(monkeypatch)
    add(p)
    p.verify_every = 1
    while p._tracks[1].emitted:
        pf.run(p, 1, [(1, "water", FLOOR_A)])
    pf.run(p, 2, [(1, "water", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 5, [(1, "water", OUT)], [hand_on(OUT)])
    [m] = prompts(p, "ai_possible_removal")
    assert m["db_key"] == "milk"
    assert pf.sent(p) == ["milk"]


def test_successor_of_other_product_is_charged_as_itself(monkeypatch):
    """原位換了別的商品：要收新商品的錢，拿出來問的也是新商品。"""
    p = make(monkeypatch)
    add(p)
    swap_to_successor(p, product="water")
    pf.run(p, SETTLE, [(2, "water", FLOOR_A)])
    assert pf.sent(p) == ["milk", "water"]
    take_out(p, tid=2, product="water")
    assert [m["db_key"] for m in prompts(p, "ai_possible_removal")] == ["water"]


def test_successor_prompts_nothing_when_cart_no_longer_has_it(monkeypatch):
    p = make(monkeypatch)
    add(p)
    swap_to_successor(p)
    backend_counts(p)
    pf.run(p, 5, [(2, "milk", OUT)], [hand_on(OUT)])
    assert prompts(p, "ai_possible_removal") == []


def test_control_without_gate_successor_gets_no_prompt(monkeypatch):
    p = make(monkeypatch, gate=False)
    add(p)
    swap_to_successor(p)
    pf.run(p, 5, [(2, "milk", OUT)], [hand_on(OUT)])
    assert prompts(p, "ai_possible_removal") == []


def test_vanished_track_does_not_prompt_when_cart_is_all_visible(monkeypatch):
    """問題二：新軌跡在別的位置接手了，舊軌跡等待期滿不該再問。"""
    p = make(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 3, [(2, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    pf.run(p, SETTLE + pf.PARAMS.removal_grace_frames, [(2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk"]
    assert prompts(p, "ai_possible_removal") == []


def test_vanished_track_prompts_when_one_of_two_is_gone(monkeypatch):
    """購物車 2 件、只看得到 1 件：真的少了一件，要問。"""
    p = make(monkeypatch)
    add(p)
    backend_counts(p, milk=2)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 3, [(2, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    pf.run(p, SETTLE + pf.PARAMS.removal_grace_frames, [(2, "milk", FLOOR_B)])
    assert len(prompts(p, "ai_possible_removal")) == 1


def test_vanished_track_prompts_after_empty_frames(monkeypatch):
    """空畫面要把連續看到的件數歸零，否則拿走之後還以為看得到，就不提示了。"""
    p = make(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, pf.PARAMS.removal_grace_frames + 5, [])
    assert len(prompts(p, "ai_possible_removal")) == 1


def test_dedup_suppressed_track_prompts_when_taken_out(monkeypatch):
    """問題三：被去重擋下的是購物車裡的那一件，拿出來要問。"""
    p = make(monkeypatch, dedup_window=20.0)
    add(p)
    appear_inside(p, 2)
    assert p._tracks[2].suppressed_by is not None, "這個測試要走去重，不是件數判斷"
    take_out(p, tid=2)
    assert len(prompts(p, "ai_possible_removal")) == 1
    assert pf.sent(p) == ["milk"]


def test_dedup_suppressed_track_vanishing_prompts(monkeypatch):
    p = make(monkeypatch, dedup_window=20.0)
    add(p)
    appear_inside(p, 2)
    assert p._tracks[2].suppressed_by is not None
    pf.run(p, 3, [(2, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, pf.PARAMS.removal_grace_frames + 5, [])
    assert len(prompts(p, "ai_possible_removal")) == 1


def test_dedup_suppressed_track_silent_when_cart_has_none(monkeypatch):
    p = make(monkeypatch, dedup_window=20.0)
    add(p)
    appear_inside(p, 2)
    backend_counts(p)
    take_out(p, tid=2)
    assert prompts(p, "ai_possible_removal") == []


def test_control_without_gate_dedup_suppressed_track_stays_silent(monkeypatch):
    p = make(monkeypatch, gate=False, dedup_window=20.0)
    add(p)
    appear_inside(p, 2)
    assert p._tracks[2].suppressed_by is not None
    take_out(p, tid=2)
    assert prompts(p, "ai_possible_removal") == []


def test_item_left_in_basket_after_checkout_does_not_ask_next_customer(monkeypatch):
    """問題四：上一位結帳後才拿出來，新顧客的購物車沒有這款，按確認只會 404。"""
    p = make(monkeypatch)
    add(p)
    backend_counts(p)
    take_out(p)
    assert prompts(p, "ai_possible_removal") == []


def test_item_vanishing_after_checkout_does_not_ask_next_customer(monkeypatch):
    p = make(monkeypatch)
    add(p)
    backend_counts(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, pf.PARAMS.removal_grace_frames + 5, [])
    assert prompts(p, "ai_possible_removal") == []


def test_control_without_gate_item_left_after_checkout_still_prompts(monkeypatch):
    p = make(monkeypatch, gate=False)
    add(p)
    take_out(p)
    assert len(prompts(p, "ai_possible_removal")) == 1


# ── 購物車變少不是「看得到的變多」 ───────────────────────────────

def two_in_basket_second_suppressed(p):
    add(p)
    backend_counts(p, milk=2)
    appear_inside(p, 2, box=FLOOR_B, others=[(1, "milk", FLOOR_A)])
    assert p._tracks[2].count_suppressed
    assert pf.sent(p) == ["milk"]


BOTH = [(1, "milk", FLOOR_A), (2, "milk", FLOOR_B)]


def test_checkout_does_not_release_suppressed_track(monkeypatch):
    """問題六：結帳把購物車清成 0，籃內還有 2 件。補送會算到下一位顧客頭上（訂單 8）。"""
    p = make(monkeypatch)
    two_in_basket_second_suppressed(p)
    backend_counts(p)
    pf.run(p, COVISIBLE + 5, BOTH)
    assert pf.sent(p) == ["milk"]


def test_removal_does_not_release_suppressed_track(monkeypatch):
    """顧客刪掉一件、兩件都還在籃內：不加回去（README 第 7 節第 1 點）。"""
    p = make(monkeypatch)
    two_in_basket_second_suppressed(p)
    backend_counts(p, milk=1)
    pf.run(p, COVISIBLE + 5, BOTH)
    assert pf.sent(p) == ["milk"]


def test_cart_growing_does_not_cancel_release(monkeypatch):
    """後端回報變多（剛加入的寫進去了）不算變少：被擋下的第二件照樣補送。"""
    p = make(monkeypatch)
    add(p)
    backend_counts(p, milk=1)
    appear_inside(p, 2, box=FLOOR_B, others=[(1, "milk", FLOOR_A)])
    assert pf.sent(p) == ["milk", "milk"]


def test_ledger_reports_decreases_once():
    ledger = CartLedger()
    ledger.replace({"milk": 2, "water": 1})
    assert ledger.pop_decreased() == set()
    ledger.replace({"milk": 1, "water": 1})
    assert ledger.pop_decreased() == {"milk"}
    assert ledger.pop_decreased() == set()
    ledger.replace({})
    assert ledger.pop_decreased() == {"milk", "water"}


def test_ledger_inflight_resolve_is_not_a_decrease():
    ledger = CartLedger()
    ledger.note_emit("e", "milk")
    ledger.replace({"milk": 1})
    ledger.resolve("e")
    assert ledger.pop_decreased() == set()


def test_cart_counts_handler_registered_before_connecting():
    """問題五：後端一連上就送購物車內容，連線後才註冊會漏掉，重啟時籃內的商品又加一次。"""
    source = open(pf.main.__file__, encoding="utf-8").read()
    assert source.index('@sio.on("cart_counts")') < source.index("sio.connect(")


# ── 補送只算可信的框 ─────────────────────────────────────────────────
# 「同時看到 2 件，補送」多加 4 次，都不是真的兩件：手上拿著、被投成同款
# 的商品；ID 交換後標籤留在別的商品上、外觀確認還沒抓到；放棄後吸收來的標籤。

def make_trusted(monkeypatch, trusted=True, **kw):
    p = make(monkeypatch, **kw)
    p.configure_placement(replace(p.placement, count_release_trusted=trusted), pf.ROI)
    return p


def hidden_then_second(p):
    """第一件放好；被遮住時第二條同款軌跡在 B 出現 → 被件數判斷擋下。"""
    add(p)
    appear_inside(p, 2, box=FLOOR_B)
    assert pf.sent(p) == ["milk"] and p._tracks[2].count_suppressed, "前提：第二條被擋下"


def test_trusted_real_second_item_is_still_added(monkeypatch):
    """真的兩件：等兩件都在碰手後確認過外觀，照樣補送（比以前晚一點）。"""
    p = make_trusted(monkeypatch)
    hidden_then_second(p)
    pf.run(p, 150, [(1, "milk", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk", "milk"]
    assert p.control_events["visible_count_released"] == 1


@pytest.mark.parametrize("trusted,expected", [(False, ["milk", "milk"]), (True, ["milk"])])
def test_item_in_hand_is_not_counted_for_release(monkeypatch, trusted, expected):
    """手上拿著、已經被投成同款的商品，不能當成籃子裡的第二件。"""
    p = make_trusted(monkeypatch, trusted=trusted)
    hidden_then_second(p)
    held = (3, "milk", FLOOR_A)
    pf.run(p, 5, [(2, "milk", FLOOR_B), (3, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 60, [(2, "milk", FLOOR_B), held], [hand_on(FLOOR_A)])
    assert p._tracks[3].zone is not pf.Zone.PLACED and p._tracks[3].pending_label == "milk"
    assert pf.sent(p) == expected


@pytest.mark.parametrize("trusted,expected", [(False, ["milk", "milk", "water"]),
                                              (True, ["milk", "water"])])
def test_label_left_on_swapped_item_is_not_counted_for_release(monkeypatch, trusted, expected):
    """碰手時 ID 換到另一件（水）上，外觀確認延後，標籤還掛著牛奶就被算成第二件。"""
    p = make_trusted(monkeypatch, trusted=trusted)
    hidden_then_second(p)
    second = (2, "milk", FLOOR_B)
    pf.run(p, 3, [(1, "milk", FLOOR_A), second], [hand_on(FLOOR_A)])
    pf.run(p, 3, [(1, "water", FLOOR_A), second], [hand_on(FLOOR_A)])
    pf.run(p, 150, [(1, "water", FLOOR_A), second])
    assert p.control_events["swap_after_settle"] == 1
    assert pf.sent(p) == expected


def test_absorbed_label_is_not_counted_for_release(monkeypatch):
    """放棄後吸收來的標籤不是自己認出來的，補送不算它，它自己也不補送。"""
    p = make_trusted(monkeypatch)
    add(p)
    take_out(p)
    p.threshold = 1.01
    appear_inside(p, 2)
    st = p._tracks[2]
    assert st.absorbed and st.zone is pf.Zone.PLACED, "前提：放棄後被吸收、已放好"
    assert not p._trusted_for_release(st)
    st.absorbed = False
    pf.run(p, 60, [(2, "milk", FLOOR_A)])
    assert p._trusted_for_release(p._tracks[2]), "對照：同一條軌跡不是吸收來的就算"


def test_trusted_rule_ignores_confirmation_when_verify_is_off(monkeypatch):
    p = make_trusted(monkeypatch)
    p.verify_every = 0
    hidden_then_second(p)
    pf.run(p, COVISIBLE + 2, [(1, "milk", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk", "milk"]


def test_trusted_release_off_by_default_and_on_in_deployed_config():
    from recognition.config import Placement
    assert Placement().count_release_trusted is False
    assert Config.load().placement.count_release_trusted is True


def test_manifest_records_trusted_release(monkeypatch):
    assert make_trusted(monkeypatch).placement_info["count_release_trusted"] is True


def test_release_rechecks_each_box_before_adding(monkeypatch):
    """[157] 掛著豆漿、框的是牛奶（換位置時 ID 交換，外觀確認沒抓到）。
    補送前重新辨識每個框，只有一件真的是這一款就不補送。"""
    p = make_trusted(monkeypatch)
    hidden_then_second(p)
    pf.run(p, 100, [(1, "milk", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk", "milk"], "前提：真的兩件照樣補送"

    p = make_trusted(monkeypatch)
    hidden_then_second(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)])          # 第一件確認過外觀、沒碰手
    p.verify_every = 10_000                       # 外觀確認來不及抓到下面的交換
    pf.run(p, 60, [(1, "water", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk", "water"], "牛奶不多加；認錯的那條提早確認外觀，水照一般流程加入"
    assert p.control_events["release_recheck_failed"] >= 1
    assert p.control_events["swap_after_settle"] == 1


def test_untrusted_control_releases_on_stale_label(monkeypatch):
    p = make_trusted(monkeypatch, trusted=False)
    hidden_then_second(p)
    p.verify_every = 10_000
    pf.run(p, 60, [(1, "water", FLOOR_A), (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk", "milk"], "對照：不重新確認就會補送"


# ── 拿起來換位置不提示────────────────────────────────────────────

DELAY = 40


def make_delay(monkeypatch):
    p = make(monkeypatch)
    p.configure_placement(replace(p.placement, removal_left_delay_frames=DELAY), pf.ROI)
    return p


def test_taken_out_prompts_after_the_delay(monkeypatch):
    p = make_delay(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    assert prompts(p, "ai_possible_removal") == [], "還在等，看是不是換位置"
    pf.run(p, DELAY + 5, [(1, "milk", OUT)], [hand_on(OUT)])
    [m] = prompts(p, "ai_possible_removal")
    assert m["db_key"] == "milk"


def test_lifted_and_put_back_same_track_does_not_prompt(monkeypatch):
    """米漿拿起來（出框）換到另一邊放下。"""
    p = make_delay(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 5, [(1, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    pf.run(p, 60, [(1, "milk", FLOOR_B)])
    assert prompts(p, "ai_possible_removal") == []
    assert p.control_events["left_put_back"] + p.control_events["left_all_visible"] == 1
    assert pf.sent(p) == ["milk"]


def test_lifted_and_put_back_as_new_track_does_not_prompt(monkeypatch):
    """放回時換了新 ID：同款購物車的件數都看得到，當成換位置。"""
    p = make_delay(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 3, [(2, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    pf.run(p, 60, [(2, "milk", FLOOR_B)])
    assert prompts(p, "ai_possible_removal") == []
    assert pf.sent(p) == ["milk"]


def test_one_of_two_taken_out_still_prompts(monkeypatch):
    """同款兩件拿走一件：看得到的比購物車少，照樣提示。"""
    p = make_delay(monkeypatch)
    add(p)
    backend_counts(p, milk=2)
    first = (1, "milk", FLOOR_A)
    pf.run(p, 3, [first], [hand_on(FLOOR_A)])
    pf.run(p, DELAY + 10, [(1, "milk", OUT)], [hand_on(OUT)])
    assert len(prompts(p, "ai_possible_removal")) == 1


def test_left_delay_default_is_off_and_deployed_on():
    from recognition.config import Placement
    assert Placement().removal_left_delay_frames == 0
    assert Config.load().placement.removal_left_delay_frames > 0


# ── 「原位置又出現」要外觀像──────────────────────────────────────

def make_reappear(monkeypatch, check=True):
    p = make(monkeypatch)
    p.configure_placement(replace(p.placement, reappear_check_appearance=check), pf.ROI)
    return p


def vanish_then(p, successor):
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 5, [], [hand_on(FLOOR_A)])               # 握住時偵測不到，軌跡消失
    pf.run(p, 80, [successor])


@pytest.mark.parametrize("check,expected", [(True, 1), (False, 0)])
def test_other_product_at_the_old_spot_is_not_a_reappearance(monkeypatch, check, expected):
    """水被拿走，後面的米漿換新 ID、框和水重疊，被當成水又出現 → 沒提示。"""
    p = make_reappear(monkeypatch, check)
    vanish_then(p, (2, "water", FLOOR_A))
    assert len(prompts(p, "ai_possible_removal")) == expected
    if check:
        assert p.control_events["reappear_rejected_appearance"] == 1


def test_same_product_at_the_old_spot_is_still_a_reappearance(monkeypatch):
    p = make_reappear(monkeypatch)
    vanish_then(p, (2, "milk", FLOOR_A))
    assert prompts(p, "ai_possible_removal") == []
    assert p.control_events["vanished_reappeared"] == 1
    assert pf.sent(p) == ["milk"]


def test_reappear_check_default_off_and_deployed_on():
    from recognition.config import Placement
    assert Placement().reappear_check_appearance is False
    assert Config.load().placement.reappear_check_appearance is True


def test_no_prompt_while_hand_still_over_basket(monkeypatch):
    """手掃過籃子，豆漿被推出籃框、換了新 ID；手還在上方時 1.5 秒就到期，
    新 ID 還沒投完票、看得到 0 件 → 誤跳。改成手離開後再等 removal_grace_frames 才判斷。"""
    p = make_delay(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 3, [(1, "milk", OUT)], [hand_on(FLOOR_A)])       # 被推出籃框，手還在籃子上方
    pf.run(p, DELAY + 20, [], [hand_on(FLOOR_B)])               # 手停在籃子上方超過延後時間
    assert prompts(p, "ai_possible_removal") == [], "手還在籃子上方，不判斷"
    pf.run(p, 60, [(2, "milk", FLOOR_A)])                        # 手離開，豆漿以新 ID 出現
    assert prompts(p, "ai_possible_removal") == []
    assert pf.sent(p) == ["milk"]


def test_taken_out_prompts_after_hand_leaves(monkeypatch):
    """真的拿走：手帶著商品離開籃子之後才提示（晚約 removal_grace_frames）。"""
    p = make_delay(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, DELAY + 10, [(1, "milk", OUT)], [hand_on(FLOOR_B)])
    assert prompts(p, "ai_possible_removal") == []
    pf.run(p, pf.PARAMS.removal_grace_frames + 5, [(1, "milk", OUT)])
    assert len(prompts(p, "ai_possible_removal")) == 1


# ── 新軌跡要加第二件前也重新確認─────────────────

@pytest.mark.parametrize("trusted,expected", [(True, ["milk", "water"]), (False, ["milk", "milk"])])
def test_new_track_with_stale_second_label_is_not_added(monkeypatch, trusted, expected):
    """撥動時軌跡 1 跳到別件（水）上、標籤還掛著牛奶；被撥到旁邊的牛奶換了新 ID 3。
    只看標籤會以為有 2 件牛奶而加入；重新辨識每個框後只有 1 件。認錯的軌跡 1 提早做外觀確認，
    發現是水，照一般流程加入水（籃子裡真的有一瓶水）。"""
    p = make_trusted(monkeypatch, trusted=trusted)
    add(p)
    p.verify_every = 10_000                                   # 外觀確認來不及抓到交換
    stale = (1, "water", FLOOR_A)
    pf.run(p, 3, [stale])
    appear_inside(p, 3, product="milk", box=FLOOR_B, others=[stale])
    pf.run(p, 20, [stale, (3, "milk", FLOOR_B)])
    assert pf.sent(p) == expected
    if trusted:
        assert p.control_events["add_recheck_failed"] >= 1


def test_real_second_unit_with_first_visible_is_still_added(monkeypatch):
    p = make_trusted(monkeypatch)
    add(p)
    first = (1, "milk", FLOOR_A)
    pf.run(p, 5, [first, (2, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 25, [first, (2, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    pf.run(p, SETTLE, [first, (2, "milk", FLOOR_B)])
    assert pf.sent(p) == ["milk", "milk"]


# ── 出框取出提示送出前看仔細一點─────────────────

def make_careful(monkeypatch, **kw):
    p = make(monkeypatch)
    p.configure_placement(replace(p.placement, removal_left_delay_frames=DELAY, **kw), pf.ROI)
    return p


@pytest.mark.parametrize("now,expected", [(True, 0), (False, 1)])
def test_left_check_counts_labels_seen_this_frame(monkeypatch, now, expected):
    """米漿換新 ID 已經認出來，但連續幀數還沒累積夠，就被當成看不到。"""
    p = make_careful(monkeypatch, left_check_now_visible=now, covisible_frames=200)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 3, [(2, "milk", FLOOR_B)], [hand_on(FLOOR_B)])     # 換新 ID 放回籃內
    pf.run(p, DELAY + pf.PARAMS.removal_grace_frames + 10, [(2, "milk", FLOOR_B)])
    assert len(prompts(p, "ai_possible_removal")) == expected


@pytest.mark.parametrize("wait,now,expected", [(60, True, 0), (0, False, 1)])
def test_left_waits_for_new_track_still_voting(monkeypatch, wait, now, expected):
    """豆漿被擠出框、換新 ID，新 ID 還在投票就判「看得到 0 件」。先等它投完；投完那一幀
    連續幀數還沒累積，要和「這一幀有標籤就算」一起開（部署設定兩個都開）。"""
    p = make_careful(monkeypatch, left_wait_voting_frames=wait, left_check_now_visible=now)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, DELAY + pf.PARAMS.removal_grace_frames - 2, [])    # 手離開、到期前一刻
    p.min_samples_to_emit = 15                                    # 新 ID 投票比較久
    pf.run(p, 80, [(2, "milk", FLOOR_B)])                         # 到期時新 ID 還在投票
    assert len(prompts(p, "ai_possible_removal")) == expected


@pytest.mark.parametrize("on,expected", [(True, 1), (False, 0)])
def test_inherited_item_vanishing_outside_prompts(monkeypatch, on, expected):
    """水拿到籃旁時軌跡被重設、只接手了水；拿走（在籃外消失）也要問。"""
    p = make(monkeypatch)
    p.configure_placement(replace(p.placement, vanish_outside_prompt=True, vanish_outside_rim_max=0.1,
                                  vanish_outside_inherited=on), pf.ROI)
    add(p)
    st = p._tracks[1]
    p._tracks[1] = pf.main._TrackState(first_seen_frame=st.last_seen_frame,
                                       last_seen_frame=st.last_seen_frame,
                                       last_verified_frame=st.last_seen_frame, inherited_label="milk")
    p.threshold = 1.01                                            # 重設後一直認不出來
    pf.run(p, 20, [(1, "milk", OUT)])                             # 在籃旁（籃框外）
    pf.run(p, 120, [])                                            # 拿走
    assert [m["db_key"] for m in prompts(p, "ai_possible_removal")] == ["milk"] * expected


# ── 取出提示開著時重新辨識，看得到就收回─────────────

RECHECK = 10


def make_recheck(monkeypatch, frames=RECHECK):
    p = make_trusted(monkeypatch)
    p.configure_placement(replace(p.placement, removal_recheck_frames=frames), pf.ROI)
    return p


def milk_prompt_then_swapped_label(p):
    """牛奶、水各一件放好；牛奶被拿出籃框又消失 → 取出提示。之後水的軌跡 2 的框裡其實是
    牛奶（換位置時 ID 交換），外觀確認來不及抓到，標籤還掛著水。"""
    add(p)
    add(p, tid=2, product="water", box=FLOOR_B)
    p.verify_every = 10_000
    take_out(p)
    pf.run(p, pf.PARAMS.removal_grace_frames + 10, [(2, "water", FLOOR_B)])
    assert len(prompts(p, "ai_possible_removal")) == 1, "前提：牛奶的取出提示"
    pf.run(p, 3 * RECHECK, [(2, "milk", FLOOR_B)])


@pytest.mark.parametrize("frames,expected", [(RECHECK, 1), (0, 0)])
def test_open_removal_cancelled_when_recheck_sees_it(monkeypatch, frames, expected):
    p = make_recheck(monkeypatch, frames)
    milk_prompt_then_swapped_label(p)
    assert len(prompts(p, "ai_possible_removal_cancel")) == expected
    if frames:
        assert p.control_events["removal_recheck_cancel"] == 1
        assert p._tracks[2].settled_label == "water", "只收回提示，不改軌跡標籤"


def test_recheck_needs_consecutive_hits(monkeypatch):
    p = make_recheck(monkeypatch)
    add(p)
    add(p, tid=2, product="water", box=FLOOR_B)
    p.verify_every = 10_000
    take_out(p)
    pf.run(p, pf.PARAMS.removal_grace_frames + 10, [(2, "water", FLOOR_B)])
    pf.run(p, RECHECK - 1, [(2, "milk", FLOOR_B)])            # 只夠一次重新辨識
    pf.run(p, 3 * RECHECK, [(2, "water", FLOOR_B)])
    assert prompts(p, "ai_possible_removal_cancel") == []


def test_recheck_does_not_cancel_real_removal(monkeypatch):
    """真的拿走：籃內沒有任何框重新辨識成牛奶，提示不收回。"""
    p = make_recheck(monkeypatch)
    add(p)
    add(p, tid=2, product="water", box=FLOOR_B)
    take_out(p)
    pf.run(p, pf.PARAMS.removal_grace_frames + 10 + 5 * RECHECK, [(2, "water", FLOOR_B)])
    assert len(prompts(p, "ai_possible_removal")) == 1
    assert prompts(p, "ai_possible_removal_cancel") == []


def test_recheck_keeps_prompt_while_owner_visible_outside(monkeypatch):
    """拿出去的牛奶還在籃外看得到：籃內有框被認成牛奶也不收回（取出提示的保護）。"""
    p = make_recheck(monkeypatch)
    add(p)
    add(p, tid=2, product="water", box=FLOOR_B)
    p.verify_every = 10_000
    take_out(p)
    pf.run(p, pf.PARAMS.removal_grace_frames + 10, [(1, "milk", OUT), (2, "water", FLOOR_B)])
    assert len(prompts(p, "ai_possible_removal")) == 1
    pf.run(p, 5 * RECHECK, [(1, "milk", OUT), (2, "milk", FLOOR_B)])
    assert prompts(p, "ai_possible_removal_cancel") == []


def test_recheck_off_by_default_on_in_deployed_config():
    # 程式預設關；部署設定在 replay 驗證後打開
    from recognition.config import Placement
    assert Placement().removal_recheck_frames == 0
    assert Config.load().placement.removal_recheck_frames == 15
