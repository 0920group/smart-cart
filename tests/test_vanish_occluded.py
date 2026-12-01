"""碰手後消失的商品，被別件擋住時不送取出提示。

例如水平躺在牛奶和米漿後面被擋住、放牛奶糖蓋住水，都會跳取出提示。
被擋住和被拿走，單看「看不到了」分不出來。

- 甲 vanish_occluded_cover：消失那件最後的框被籃內其他商品的框蓋住夠多 → 當成被擋住
- 乙 vanish_need_drop：這次伸手後看得到的件數沒有變少 → 當成被擋住
"""

from dataclasses import replace

import pytest

import test_placement_fsm as pf
from test_removal_prompt import prompts
from test_swap_removal_lab2 import LAB
from test_visible_count import SETTLE, add  # noqa: F401

OUT, FLOOR_A, FLOOR_B, hand_on = pf.OUT, pf.FLOOR_A, pf.FLOOR_B, pf.hand_on
GRACE = pf.PARAMS.removal_grace_frames
COVER_A = (505, 435, 625, 565)          # 新放的水幾乎整個蓋住 A（蓋住 0.96）
BESIDE_A = (584, 440, 704, 560)         # 緊貼 A 的右邊（蓋住 A 0.30）
# 部署設定的取出提示部分（待認領不看件數；又出現要外觀像）
BASE = replace(LAB, orphan_prompt=True, orphan_need_drop=False, reappear_check_appearance=True)
KOU = replace(BASE, vanish_occluded_cover=0.5)
YI = replace(BASE, vanish_need_drop=True)
BOTH = replace(BASE, vanish_occluded_cover=0.5, vanish_need_drop=True)


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(pf.main, "PRODUCT_MAP", pf.PRODUCT_MAP)


def lab(monkeypatch, params):
    p = pf.make_pipeline(monkeypatch, dedup_window=0.0)
    p.configure_placement(params, pf.ROI)
    return p


def two_items(p, juice_box=FLOOR_B):
    add(p, 1, "milk", FLOOR_A)
    milk = (1, "milk", FLOOR_A)
    pf.run(p, 5, [milk, (2, "juice", OUT)], [hand_on(OUT)])
    pf.run(p, 25, [milk, (2, "juice", juice_box)], [hand_on(juice_box)])
    pf.run(p, SETTLE + GRACE, [milk, (2, "juice", juice_box)])
    assert pf.sent(p) == ["milk", "juice"], "前提：兩件都加入"
    assert prompts(p) == [], "前提：放第二件時牛奶沒被當成取出"


def cover_milk_with_water(p, juice_box=FLOOR_B):
    """放一瓶水，蓋住牛奶，牛奶從此偵測不到。"""
    juice = (2, "juice", juice_box)
    pf.run(p, 5, [(1, "milk", FLOOR_A), juice, (3, "water", OUT)], [hand_on(OUT)])
    pf.run(p, 25, [juice, (3, "water", COVER_A)], [hand_on(COVER_A)])
    pf.run(p, SETTLE + GRACE * 2, [juice, (3, "water", COVER_A)])


def take_milk(p, juice_box=FLOOR_B):
    juice = (2, "juice", juice_box)
    pf.run(p, 3, [(1, "milk", FLOOR_A), juice], [hand_on(FLOOR_A)])
    pf.run(p, 5, [juice], [hand_on(FLOOR_A)])
    pf.run(p, GRACE * 2, [juice])


def removal_labels(p):
    return [m["label"] for m in prompts(p)]


def test_control_covered_item_is_prompted_without_kou_yi(monkeypatch):
    """對照組：兩個都關（現在的行為），被蓋住的牛奶跳取出提示。"""
    p = lab(monkeypatch, BASE)
    two_items(p)
    cover_milk_with_water(p)
    assert pf.sent(p) == ["milk", "juice", "water"]
    assert removal_labels(p) == ["milk"]


@pytest.mark.parametrize("params", [KOU, YI, BOTH], ids=["甲", "乙", "甲乙"])
def test_covered_item_is_not_prompted(monkeypatch, capsys, params):
    p = lab(monkeypatch, params)
    two_items(p)
    cover_milk_with_water(p)
    assert pf.sent(p) == ["milk", "juice", "water"], "新放的水照樣加入"
    assert removal_labels(p) == []
    out = capsys.readouterr().out
    assert "當成被擋住，不提示" in out
    assert "[removal-check] [1] milk" in out


@pytest.mark.parametrize("params", [BASE, KOU, YI, BOTH], ids=["關", "甲", "乙", "甲乙"])
def test_taking_item_out_is_prompted(monkeypatch, params):
    p = lab(monkeypatch, params)
    two_items(p)
    take_milk(p)
    assert removal_labels(p) == ["milk"]


@pytest.mark.parametrize("params", [KOU, BOTH], ids=["甲", "甲乙"])
def test_taking_item_next_to_another_is_prompted(monkeypatch, params):
    """旁邊緊貼的商品框蓋住 0.30，沒到 0.5，照樣提示。"""
    p = lab(monkeypatch, params)
    two_items(p, juice_box=BESIDE_A)
    take_milk(p, juice_box=BESIDE_A)
    assert removal_labels(p) == ["milk"]


def test_yi_waits_for_the_count_to_settle(monkeypatch):
    """乙要等伸手後件數穩定（covisible_frames）才判斷，提示比沒開時晚。"""
    def frames_to_prompt(params):
        p = lab(monkeypatch, params)
        two_items(p)
        juice = (2, "juice", FLOOR_B)
        pf.run(p, 3, [(1, "milk", FLOOR_A), juice], [hand_on(FLOOR_A)])
        pf.run(p, 5, [juice], [hand_on(FLOOR_A)])
        for n in range(1, GRACE * 3):
            pf.run(p, 1, [juice])
            if prompts(p):
                return n
        return None

    base, yi = frames_to_prompt(BASE), frames_to_prompt(YI)
    assert base is not None and yi is not None
    assert yi - base == LAB.covisible_frames


def test_yi_cost_take_and_place_in_one_visit_is_not_prompted(monkeypatch):
    """乙的代價：同一次伸手拿走一件、又放一件到別的地方，件數不變，不提示。甲不受影響。"""
    def run(params):
        p = lab(monkeypatch, params)
        two_items(p)
        juice = (2, "juice", FLOOR_B)
        pf.run(p, 3, [(1, "milk", FLOOR_A), juice], [hand_on(FLOOR_A)])
        pf.run(p, 5, [juice, (3, "water", OUT)], [hand_on(FLOOR_A)])
        pf.run(p, 25, [juice, (3, "water", pf.FLOOR_C)], [hand_on(pf.FLOOR_C)])
        pf.run(p, SETTLE + GRACE * 2, [juice, (3, "water", pf.FLOOR_C)])
        return removal_labels(p)

    assert run(YI) == []
    assert run(KOU) == ["milk"]


def test_cover_ratio_counts_union_and_ignores_outside(monkeypatch):
    p = lab(monkeypatch, BASE)
    a = pf.main._TrackState()
    a.last_xyxy = pf.np.array([0, 0, 100, 100], float)
    v = pf.main._Vanished(9, a, 10, a.last_xyxy, {})
    for tid, box in ((1, (0, 0, 60, 100)), (2, (40, 0, 100, 50)), (3, (0, 0, 100, 100))):
        st = pf.main._TrackState()
        st.last_xyxy = pf.np.array(box, float)
        st.last_seen_frame = 11
        st.place.zone = pf.Zone.PLACED
        p._tracks[tid] = st
    p._tracks[3].place.zone = pf.Zone.OUTSIDE
    cover, parts = p._vanish_cover(v, {1, 2, 3})
    assert cover == pytest.approx(0.8)          # 0.6 + 0.5 − 重疊 0.3
    assert [t for t, _ in parts] == [1, 2], "籃外的不算"
    assert p._vanish_cover(v, set()) == (0.0, [])


def test_config_defaults_off():
    from recognition.config import Config, Placement
    assert Placement().vanish_occluded_cover == 0.0
    assert Placement().vanish_need_drop is False
    # 部署設定開甲 0.7，乙不用
    deployed = Config.load().placement
    assert deployed.vanish_occluded_cover == 0.7
    assert deployed.vanish_need_drop is False
