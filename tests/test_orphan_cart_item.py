"""接手購物車商品的軌跡定論成別的商品，原商品掛回待認領。

情境：軌跡 [10] 送出米漿 → 定論後外觀劇變 → 同一條 [10] 送出水 → 又被判劇變、認成牛奶（件數擋下）。
水在購物車裡從此沒有軌跡代表，拿走時沒有提示、也沒有 [removal-skip]。
"""

from dataclasses import replace

import pytest

import test_placement_fsm as pf
from test_removal_prompt import prompts
from test_swap_removal_lab2 import LAB, open_removals
from test_visible_count import SETTLE, add

OUT, FLOOR_A, FLOOR_B, hand_on = pf.OUT, pf.FLOOR_A, pf.FLOOR_B, pf.hand_on
GRACE = pf.PARAMS.removal_grace_frames
ON = replace(LAB, orphan_prompt=True)
# B1 原本的行為：同款看不到就提示，不看件數有沒有少（下面三個測試的牛奶從頭到尾沒有自己的軌跡）
ANY = replace(ON, orphan_need_drop=False)


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(pf.main, "PRODUCT_MAP", pf.PRODUCT_MAP)


def lab(monkeypatch, params=ON):
    p = pf.make_pipeline(monkeypatch, dedup_window=0.0)
    p.configure_placement(params, pf.ROI)
    p.verify_every = 5
    return p


def taken_over(p):
    """牛奶的軌跡 1 被換到水上：手碰一下、離開後外觀確認判 ID 交換，軌跡 1 定論成水並送出。"""
    add(p)
    pf.run(p, 5, [(1, "water", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 60, [(1, "water", FLOOR_A)])
    assert pf.sent(p) == ["milk", "water"], "前提：接手的軌跡定論成水"


def removal_labels(p):
    return [m["label"] for m in prompts(p)]


def test_taken_over_item_is_unclaimed_without_prompt_until_a_hand_comes(monkeypatch, capsys):
    p = lab(monkeypatch)
    taken_over(p)
    pf.run(p, GRACE * 2, [(1, "water", FLOOR_A)])
    assert prompts(p) == [], "之後沒有手進籃框，牛奶不可能被拿走"
    assert p.control_events["orphan_unclaimed"] == 1
    assert "[orphan] [1] 接手 milk 的軌跡定論成 water" in capsys.readouterr().out


def test_unclaimed_item_taken_out_prompts(monkeypatch):
    """沒有軌跡代表的牛奶被拿走（手進來、離開），送牛奶的取出提示。"""
    p = lab(monkeypatch, ANY)
    taken_over(p)
    pf.run(p, 10, [(1, "water", FLOOR_A)], [hand_on(FLOOR_B)])
    pf.run(p, GRACE - 1, [(1, "water", FLOOR_A)])
    assert prompts(p) == [], "手離開後要等 grace"
    pf.run(p, 5, [(1, "water", FLOOR_A)])
    assert removal_labels(p) == ["milk"]
    assert pf.sent(p) == ["milk", "water"], "只提示，不動購物車"


def test_unclaimed_prompted_once(monkeypatch):
    p = lab(monkeypatch, ANY)
    taken_over(p)
    for _ in range(3):
        pf.run(p, 10, [(1, "water", FLOOR_A)], [hand_on(FLOOR_B)])
        pf.run(p, GRACE + 5, [(1, "water", FLOOR_A)])
    assert removal_labels(p) == ["milk"]


def test_unclaimed_item_seen_again_is_claimed_without_prompt(monkeypatch, capsys):
    """牛奶其實還在，只是換到新軌跡：新軌跡認回牛奶（件數擋下），認領完成，不提示。"""
    p = lab(monkeypatch)
    taken_over(p)
    both = [(1, "water", FLOOR_A), (3, "milk", FLOOR_B)]
    pf.run(p, 3, both, [hand_on(FLOOR_B)])
    pf.run(p, SETTLE + GRACE, both)
    assert pf.sent(p) == ["milk", "water"], "不多加"
    assert prompts(p) == []
    assert p._unclaimed == []
    assert "認領完成" in capsys.readouterr().out


def test_prompt_cancelled_when_item_reappears(monkeypatch):
    """誤送（牛奶只是被擋住）：之後新軌跡認回牛奶，照既有流程收回提示。"""
    p = lab(monkeypatch, ANY)
    taken_over(p)
    pf.run(p, 10, [(1, "water", FLOOR_A)], [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 5, [(1, "water", FLOOR_A)])
    assert removal_labels(p) == ["milk"]
    both = [(1, "water", FLOOR_A), (3, "milk", FLOOR_B)]
    pf.run(p, 3, both, [hand_on(FLOOR_B)])
    pf.run(p, SETTLE, both)
    assert open_removals(p) == []
    assert len(prompts(p, "ai_possible_removal_cancel")) == 1


def test_unlabeled_item_in_basket_holds_the_prompt(monkeypatch):
    """籃內還有認不出來的東西（可能就是那件）時先不送。"""
    p = lab(monkeypatch)
    taken_over(p)
    p.threshold = 1.01                      # 新軌跡永遠投不出定論、最像的也不是購物車裡的
    both = [(1, "water", FLOOR_A), (3, "juice", FLOOR_B)]
    pf.run(p, 10, both, [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 5, both)
    assert removal_labels(p) == []
    assert [u.label for u in p._unclaimed] == ["milk"], "還在等，不是被丟掉"
    pf.run(p, 10, [(1, "water", FLOOR_A)], [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 5, [(1, "water", FLOOR_A)])
    assert removal_labels(p) == ["milk"], "認不出來的東西被拿走之後照樣提示"


def test_same_label_seen_but_not_yet_stable_holds_the_prompt(monkeypatch):
    """新軌跡剛被件數判斷認回牛奶、「穩定看到」還沒成立的那幾幀，不送（之後認領完成）。"""
    p = lab(monkeypatch)
    taken_over(p)
    p.threshold = 1.01                      # 投不出定論，放棄後被「最像購物車裡的 milk」認回
    both = [(1, "water", FLOOR_A), (3, "milk", FLOOR_B)]
    pf.run(p, 10, both, [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 30, both)
    assert removal_labels(p) == []
    assert p._unclaimed == []


def test_cart_without_the_item_drops_it(monkeypatch):
    """取出確認、結帳後購物車沒有牛奶了：不再提示。"""
    p = lab(monkeypatch)
    taken_over(p)
    p.cart_ledger._inflight.clear()
    p.cart_ledger.replace({"water": 1})
    pf.run(p, 10, [(1, "water", FLOOR_A)], [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 5, [(1, "water", FLOOR_A)])
    assert prompts(p) == []
    assert p._unclaimed == []


def test_successor_settling_on_same_label_is_not_unclaimed(monkeypatch):
    """接手的軌跡認回同款：本來就有代表，不掛待認領。"""
    p = lab(monkeypatch)
    add(p)
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 3, [(2, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, SETTLE, [(2, "milk", FLOOR_A)])
    assert p.control_events["orphan_unclaimed"] == 0
    assert p._unclaimed == []


def test_off_keeps_old_behaviour(monkeypatch):
    """orphan_prompt 關閉（舊設定檔）：照舊，牛奶被拿走沒有提示。"""
    p = lab(monkeypatch, LAB)
    taken_over(p)
    pf.run(p, 10, [(1, "water", FLOOR_A)], [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 5, [(1, "water", FLOOR_A)])
    assert prompts(p) == []
    assert p._unclaimed == []


def test_config_orphan_prompt_default_off_yaml_on():
    from recognition.config import Config, Placement
    assert Placement().orphan_prompt is False
    assert Config.load().placement.orphan_prompt is True


# ── B1b：看得到的件數有少才提示──────────────────

def with_unlabeled(p):
    """牛奶實際上還在 FLOOR_B，軌跡 3 認不出來（就像認不出來的水：放棄、無法辨識）。"""
    p.threshold = 1.01
    both = [(1, "water", FLOOR_A), (3, "juice", FLOOR_B)]
    pf.run(p, 10, both, [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 30, both)
    assert removal_labels(p) == []


def test_item_with_no_track_at_all_is_held(monkeypatch, capsys):
    """牛奶從頭到尾沒有自己的軌跡：手進出後看得到的件數沒有少，分不出被擋住還是拿走，不提示。"""
    p = lab(monkeypatch)
    taken_over(p)
    pf.run(p, 10, [(1, "water", FLOOR_A)], [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 30, [(1, "water", FLOOR_A)])
    assert prompts(p) == []
    assert p.control_events["orphan_held_no_drop"] == 1
    assert "件數沒有少（1 → 1、已提示 0）" in capsys.readouterr().out
    assert [u.label for u in p._unclaimed] == ["milk"]


def test_visible_drop_prompts_after_counts_settle(monkeypatch):
    """認不出來的那件被拿走，看得到的 2 → 1，沒有別的提示解釋，送牛奶的取出提示。"""
    p = lab(monkeypatch)
    taken_over(p)
    with_unlabeled(p)
    pf.run(p, 10, [(1, "water", FLOOR_A)], [hand_on(FLOOR_B)])
    pf.run(p, GRACE + ON.covisible_frames - 2, [(1, "water", FLOOR_A)])
    assert prompts(p) == [], "手離開後等 grace，再等件數穩定"
    pf.run(p, 5, [(1, "water", FLOOR_A)])
    assert removal_labels(p) == ["milk"]


def test_placing_something_over_it_is_not_a_removal(monkeypatch):
    """放牛奶糖蓋住水。手進出後看得到的件數沒有少（2 → 2），不提示。"""
    p = lab(monkeypatch)
    taken_over(p)
    with_unlabeled(p)
    p.threshold = 0.0
    covered = [(1, "water", FLOOR_A), (4, "juice", FLOOR_B)]    # 軌跡 3 被新放的果汁蓋住（新軌跡、認得出來）
    pf.run(p, 10, covered, [hand_on(FLOOR_B)])
    pf.run(p, SETTLE + GRACE + 30, covered)
    assert removal_labels(p) == []


def test_drop_explained_by_another_prompt_is_held(monkeypatch):
    """R02：拿走水（有它自己的提示），鮮奶早就被擋住。少的那一件已經有提示，不再替鮮奶送。"""
    p = lab(monkeypatch)
    taken_over(p)
    pf.run(p, 3, [(1, "water", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 10, [(1, "water", OUT)], [hand_on(OUT)])
    pf.run(p, GRACE + 30, [])
    assert removal_labels(p) == ["water"]


def test_second_inheritance_hands_the_first_back(monkeypatch, capsys):
    """還沒定論的軌跡接手了水，又接手鮮奶；水不能被蓋掉，掛回待認領。"""
    p = lab(monkeypatch)
    add(p)
    st = pf.main._TrackState(inherited_label="milk")
    p._hand_back_inherited(st, "milk", 7, 100)
    assert p._unclaimed == [], "同款：不用掛"
    p._hand_back_inherited(st, "water", 7, 100)
    assert [u.label for u in p._unclaimed] == ["milk"]
    assert "接手 milk 的軌跡又接手 water" in capsys.readouterr().out
    done = pf.main._TrackState(inherited_label="milk", emitted=True)
    p._hand_back_inherited(done, "water", 7, 100)
    assert len(p._unclaimed) == 1, "已定論的由 _check_unclaimed 處理"


def test_config_orphan_need_drop_default_on():
    from recognition.config import Config, Placement
    assert Placement().orphan_need_drop is True
    # 部署設定關閉（會擋掉真的取出），程式預設維持開啟
    assert Config.load().placement.orphan_need_drop is False
