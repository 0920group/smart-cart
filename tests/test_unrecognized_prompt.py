"""無法辨識提示：PLACED 的軌跡投票放棄時，請顧客手動加入。

沿用 test_placement_fsm 的腳本化偵測。「認不出來」用門檻調到 1 以上來做：每次取樣
都棄權，嘗試用完就放棄——和資料庫外的商品在真實系統裡的樣子一樣。
"""

import pytest

import test_placement_fsm as pf
from test_cart_control import FakeRecorder

OUT, FLOOR_A, HOVER, hand_on = pf.OUT, pf.FLOOR_A, pf.HOVER, pf.hand_on


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(pf.main, "PRODUCT_MAP", pf.PRODUCT_MAP)


def unknown_pipeline(monkeypatch, **kw):
    p = pf.make_pipeline(monkeypatch, **kw)
    p.threshold = 1.01
    return p


def prompts(p, event="ai_unrecognized_item"):
    return [m for e, m in p.sio.events if e == event]


def test_unknown_placed_item_is_prompted_once_and_not_added(monkeypatch):
    rec = FakeRecorder()
    p = unknown_pipeline(monkeypatch, recorder=rec)
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 5, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 80, [(1, "milk", FLOOR_A)])
    assert pf.sent(p) == []
    [m] = prompts(p)
    assert m["reason"] == "low_similarity"
    assert (m["top_label"], m["top_db_key"]) == ("milk", "milk"), "最高分的那次當參考"
    assert m["top_score"] > 0.9 and m["track_id"] == 1
    assert [r["prompt"] for r in rec.prompts] == ["unrecognized"]
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    assert len(prompts(p)) == 1, "每條軌跡最多一次"


def test_hover_unknown_is_not_prompted(monkeypatch):
    p = unknown_pipeline(monkeypatch)
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 90, [(1, "milk", HOVER)], [hand_on(HOVER)])
    assert p._tracks[1].gave_up, "前提：在籃子上方就放棄了"
    pf.run(p, 10, [(1, "milk", OUT)], [hand_on(OUT)])
    assert prompts(p) == []


def test_outside_unknown_is_not_prompted(monkeypatch):
    p = unknown_pipeline(monkeypatch)
    pf.run(p, 120, [(1, "milk", OUT)], [hand_on(OUT)])
    assert p._tracks[1].gave_up
    assert prompts(p) == []


def test_gave_up_while_held_is_prompted_when_placed(monkeypatch):
    p = unknown_pipeline(monkeypatch)
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 70, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    assert p._tracks[1].gave_up and p._tracks[1].zone is pf.Zone.HELD
    assert prompts(p) == []
    pf.run(p, pf.PARAMS.release_frames + 3, [(1, "milk", FLOOR_A)])
    assert p._tracks[1].zone is pf.Zone.PLACED
    assert len(prompts(p)) == 1


def test_recognised_later_revokes_prompt(monkeypatch):
    """外觀確認發現換了物體、重新辨識成功並加入：收回提示，免得顧客再手動加一次。"""
    rec = FakeRecorder()
    p = unknown_pipeline(monkeypatch, recorder=rec, verify_every=10)
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 5, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 80, [(1, "milk", FLOOR_A)])
    [m] = prompts(p)
    p.threshold = 0.70
    pf.run(p, 80, [(1, "water", FLOOR_A)])
    assert pf.sent(p) == ["water"]
    [c] = prompts(p, "ai_unrecognized_item_cancel")
    assert c["ref_event_id"] == m["event_id"]
    assert [r["prompt"] for r in rec.prompts] == ["unrecognized", "unrecognized_cancel"]


def test_same_id_reset_by_verification_is_not_prompted_again(monkeypatch):
    """放棄的軌跡外觀確認後被重設、又放棄（迴圈），同一個 ID 只提示一次。"""
    p = unknown_pipeline(monkeypatch, verify_every=10)
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 5, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 80, [(1, "milk", FLOOR_A)])
    pf.run(p, 120, [(1, "water", FLOOR_A)])
    assert p.control_events["swap_after_settle"] >= 1
    assert p.control_events["gave_up"] >= 2
    assert len(prompts(p)) == 1


def test_recognised_item_is_not_prompted(monkeypatch):
    p = pf.make_pipeline(monkeypatch)
    pf.bring_in(p, 1, "milk", FLOOR_A)
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    assert pf.sent(p) == ["milk"] and prompts(p) == []


def test_placement_off_never_prompts(monkeypatch):
    p = unknown_pipeline(monkeypatch, enabled=False)
    pf.run(p, 120, [(1, "milk", FLOOR_A)])
    assert p._tracks[1].gave_up
    assert prompts(p) == []


def test_forgotten_track_frees_its_entry(monkeypatch):
    p = unknown_pipeline(monkeypatch, forget_after_frames=10)
    pf.run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, 5, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 80, [(1, "milk", FLOOR_A)])
    assert 1 in p._unrecognized
    pf.run(p, 20, [])
    assert 1 not in p._unrecognized
