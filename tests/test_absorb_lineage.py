"""牛奶糖被當成水。

放棄辨識時，「最像購物車裡的那一款」有兩個來源，都可能是前一件留下來的：
- 路 A：還沒定論就換號（票數重置），原始最高分 top_raw 沒清。先框到水（0.80）再換到牛奶糖，
  放棄時最像的還是水（B3 [133]；C7 無法辨識提示預選多喝水 ×3）
- 路 B：定論成水（自動加入）的軌跡換到牛奶糖身上，inherited_label=水。牛奶糖認不出來
  放棄時照接手的標籤當成水吸收（B3 [113]、C7 [303]、D1 [373]）→ 少收牛奶糖，
  而且它被算成「看得到的水」，真的水拿走不提示

修法：1 換號時 top_raw 一起重置；3 接手的標籤只有在接手的那件是
手動加入（或手動加入的延續）時才拿來吸收。
"""

from dataclasses import replace

import pytest

import test_placement_fsm as pf
from test_removal_prompt import prompts
from test_visible_count import add

FLOOR_A, OUT, hand_on = pf.FLOOR_A, pf.OUT, pf.hand_on
REAL_PRODUCT_MAP = pf.main.PRODUCT_MAP          # fixture 換掉之前的真正商品表


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(pf.main, "PRODUCT_MAP", pf.PRODUCT_MAP)


def gated(monkeypatch):
    """部署設定：件數判斷開、手動加入的外觀例外關。"""
    p = pf.make_pipeline(monkeypatch, verify_every=10)
    p.configure_placement(replace(pf.PARAMS, visible_count_gate=True, covisible_frames=5,
                                  manual_keep_on_change=False), pf.ROI)
    return p


def unrecognized(p):
    return prompts(p, "ai_unrecognized_item")


# ── 路 B：接手已定論的商品 ────────────────────────────────────────────────────

def test_auto_added_item_taken_over_by_unrecognized_one_is_not_absorbed(monkeypatch):
    """自動加入的水，軌跡換到認不出來的另一件（juice 代表牛奶糖）上：要跳無法辨識，
    不能當成水吸收。吸收的話少收牛奶糖，它還會被算成看得到的水。"""
    p = gated(monkeypatch)
    add(p, 1, "water")
    assert pf.sent(p) == ["water"]
    p.cart_ledger.replace({"water": 1})
    p.threshold = 1.01                                   # 牛奶糖認不出來
    pf.run(p, 80, [(1, "juice", FLOOR_A)])
    assert p.control_events["swap_after_settle"] == 1
    st = p._tracks[1]
    assert st.inherited_label == "water" and not st.inherited_manual
    assert not st.absorbed, "不能用接手的水吸收"
    assert p.control_events["visible_count_absorbed"] == 0
    assert len(unrecognized(p)) == 1
    assert pf.sent(p) == ["water"]


def test_manual_item_flipped_into_unrelated_look_is_still_absorbed(monkeypatch):
    """手動加入的商品翻面後長得不像任何購物車裡的東西（top_raw 是 water、不在購物車）：
    接手的是手動加入的那件，照舊吸收、不再問一次。"""
    from test_manual_removal import gave_up_in_basket
    p, eid = gave_up_in_basket(monkeypatch, verify_every=10)
    p.configure_placement(replace(pf.PARAMS, visible_count_gate=True, covisible_frames=5,
                                  manual_keep_on_change=False), pf.ROI)
    p.note_manual_add(eid, "milk")
    pf.run(p, 2, [(1, "milk", FLOOR_A)])
    p.cart_ledger.replace({"milk": 1})
    assert p._tracks[1].manual_lineage
    pf.run(p, 80, [(1, "water", FLOOR_A)])               # 門檻 1.01：還是認不出來
    assert p.control_events["swap_after_settle"] == 1
    st = p._tracks[1]
    assert st.inherited_manual
    assert st.absorbed and st.settled_label == "milk"
    assert st.manual_lineage, "吸收來的標籤仍是手動加入那件，下次再被接手也照樣吸收"
    assert len(unrecognized(p)) == 1, "只有最初那一次"
    assert pf.sent(p) == []


def test_absorbed_via_top_raw_does_not_inherit_manual_lineage(monkeypatch):
    """用自己認出來的最像（top_raw）吸收的，不算手動加入的延續。"""
    p = gated(monkeypatch)
    add(p, 1, "water")
    p.cart_ledger.replace({"water": 1})
    p.threshold = 1.01
    pf.run(p, 5, [], [hand_on(FLOOR_A)])                 # 水被手擋住、斷軌
    pf.run(p, 80, [(2, "water", FLOOR_A)])               # 新軌跡：最像水、但沒過門檻
    st = p._tracks[2]
    assert st.absorbed and st.settled_label == "water"
    assert not st.manual_lineage


# ── 路 A：還沒定論就換號 ──────────────────────────────────────────────────────

def test_top_raw_resets_on_swap_before_settle(monkeypatch):
    """新軌跡先框到水（購物車裡有、但看不到），還沒定論就換到另一件（juice）。
    以前 top_raw 留著水 → 放棄時被當成水吸收、無法辨識提示也預選水。"""
    p = gated(monkeypatch)
    p.cart_ledger.replace({"water": 1})
    p.threshold = 1.01
    pf.bring_in(p, 2, "water", FLOOR_A)
    pf.run(p, 6, [(2, "water", FLOOR_A)])
    assert p._tracks[2].top_raw[0] == "water", "前提：先框到水"
    pf.run(p, 80, [(2, "juice", FLOOR_A)])
    st = p._tracks[2]
    assert st.top_raw[0] == "juice"
    assert not st.absorbed
    assert p.control_events["visible_count_absorbed"] == 0
    [m] = unrecognized(p)
    assert "water" not in (m.get("db_key"), m.get("top_label"), m.get("top_db_key"))


# ── 剛手動加入的同款，認不出來時當成那一件 ───────────────────────────

def _manual_then_second_track(monkeypatch, window, gap=0):
    """track 1 認不出來 → 手動加入 milk（綁在 1 上，1 仍看得到）。之後另一條軌跡 2 出現，
    最像的也是 milk、一樣認不出來：D1 重測 1 同一件牛奶糖換號後的樣子（看得到的 milk 已經
    有 1 件，件數判斷不會吸收）。"""
    from test_manual_removal import gave_up_in_basket
    p, eid = gave_up_in_basket(monkeypatch, verify_every=10)
    p.configure_placement(replace(pf.PARAMS, visible_count_gate=True, covisible_frames=5,
                                  manual_keep_on_change=False, count_release_trusted=True,
                                  manual_recent_absorb_frames=window), pf.ROI)
    p.note_manual_add(eid, "milk")
    pf.run(p, 2, [(1, "milk", FLOOR_A)])
    p.cart_ledger.replace({"milk": 1})
    if gap:
        pf.run(p, gap, [(1, "milk", FLOOR_A)])
    pf.run(p, 5, [(1, "milk", FLOOR_A), (2, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 5, [(1, "milk", FLOOR_A), (2, "milk", pf.FLOOR_B)], [hand_on(pf.FLOOR_B)])
    pf.run(p, 80, [(1, "milk", FLOOR_A), (2, "milk", pf.FLOOR_B)])
    return p


def test_recent_manual_label_absorbs_second_track(monkeypatch):
    p = _manual_then_second_track(monkeypatch, window=900)
    st = p._tracks[2]
    assert st.absorbed and st.settled_label == "milk"
    assert st.manual_lineage, "當成手動加入的那件，之後再換號也照樣吸收"
    assert p.control_events["manual_recent_absorbed"] == 1
    assert len(unrecognized(p)) == 1, "只有最初那一次，不再請顧客加第二次"
    assert pf.sent(p) == [], "吸收來的標籤不算可信的框，兩件同框也不補送（部署 count_release_trusted）"


def test_recent_manual_absorb_off_prompts_again(monkeypatch):
    """對照（舊行為）：關閉時第二條軌跡再跳一次無法辨識提示。"""
    p = _manual_then_second_track(monkeypatch, window=0)
    assert not p._tracks[2].absorbed
    assert p.control_events["manual_recent_absorbed"] == 0
    assert len(unrecognized(p)) == 2


def test_recent_manual_absorb_expires(monkeypatch):
    """手動加入超過視窗之後放進來的同款，照常提示（真的第二件才收得到錢）。"""
    p = _manual_then_second_track(monkeypatch, window=30, gap=60)
    assert not p._tracks[2].absorbed
    assert len(unrecognized(p)) == 2


def test_manual_recent_absorb_defaults():
    from recognition.config import Config, Placement
    assert Placement().manual_recent_absorb_frames == 0, "程式預設關閉"
    assert Config.load().placement.manual_recent_absorb_frames == 900, "部署設定 30 秒"


# ── 互相認錯的兩款牛奶糖 ───────────────────────────

def _manual_then_lookalike(monkeypatch, groups):
    """手動加入 milk，同一件換號後最像的變成 juice（milk 代表鐵觀音、juice 代表原味）。"""
    from test_manual_removal import gave_up_in_basket
    p, eid = gave_up_in_basket(monkeypatch, verify_every=10)
    p.configure_placement(replace(pf.PARAMS, visible_count_gate=True, covisible_frames=5,
                                  manual_keep_on_change=False, count_release_trusted=True,
                                  manual_recent_absorb_frames=900,
                                  manual_recent_groups=groups), pf.ROI)
    p.note_manual_add(eid, "milk")
    pf.run(p, 2, [(1, "milk", FLOOR_A)])
    p.cart_ledger.replace({"milk": 1})
    pf.run(p, 5, [(1, "milk", FLOOR_A), (2, "juice", OUT)], [hand_on(OUT)])
    pf.run(p, 5, [(1, "milk", FLOOR_A), (2, "juice", pf.FLOOR_B)], [hand_on(pf.FLOOR_B)])
    pf.run(p, 80, [(1, "milk", FLOOR_A), (2, "juice", pf.FLOOR_B)])
    return p


def test_recent_manual_group_absorbs_lookalike(monkeypatch):
    p = _manual_then_lookalike(monkeypatch, (("milk", "juice"),))
    st = p._tracks[2]
    assert st.top_raw[0] == "juice", "前提：最像的是另一款"
    assert st.absorbed and st.settled_label == "milk", "當成手動加入的那款，不是最像的那款"
    assert st.manual_lineage
    assert p.control_events["manual_recent_absorbed"] == 1
    assert len(unrecognized(p)) == 1
    assert pf.sent(p) == []


@pytest.mark.parametrize("groups", [(), (("milk", "water"),)])
def test_recent_manual_lookalike_outside_group_still_prompts(monkeypatch, groups):
    """對照：沒設定、或不在同一組，照常提示（B2 的現況）。"""
    p = _manual_then_lookalike(monkeypatch, groups)
    assert not p._tracks[2].absorbed
    assert p.control_events["manual_recent_absorbed"] == 0
    assert len(unrecognized(p)) == 2


def test_manual_recent_groups_config():
    from recognition.config import Config, Placement
    assert Placement().manual_recent_groups == (), "程式預設關閉"
    groups = Config.load().placement.manual_recent_groups
    assert groups == (("Morinaga Milk Caramel Tieguanyin Tea Flavor", "Morinaga Milk Caramel"),)
    assert all(x in REAL_PRODUCT_MAP for g in groups for x in g), "標籤打錯會靜默失效"
