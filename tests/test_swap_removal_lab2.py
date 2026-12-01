"""兩種取出提示失效的情境，寫成腳本化測試。

設定和實際部署相同（A+C、件數判斷開）。修法：
甲1＝收回提示時把已消失的發出者標成處理完；乙1＝消失後 vanish_hand_frames 幀內手碰到它最後的框，算碰過手。

機制甲：放下一件時旁邊已加入的商品被擋住消失 →
誤送取出提示 → 新軌跡被件數判斷認回同款 → 收回提示 → **同一幀又重送一次**，之後不再收回。
真正取出時，這個提示還開著（dashboard 同 key 不再開新的）。

機制乙：手伸進來拿的那一刻商品就偵測不到，手和商品沒有任何一幀
重疊，軌跡消失前「沒碰到手」→ `[removal-skip]`，不提示。
"""

from dataclasses import replace

import pytest

import test_placement_fsm as pf
from test_removal_prompt import prompts
from test_visible_count import COVISIBLE, SETTLE, add

OUT, FLOOR_A, FLOOR_B, hand_on = pf.OUT, pf.FLOOR_A, pf.FLOOR_B, pf.hand_on
GRACE = pf.PARAMS.removal_grace_frames
LAB = replace(pf.PARAMS, visible_count_gate=True, covisible_frames=COVISIBLE,
              placed_leave_contact_frames=30, vanish_outside_prompt=True,
              vanish_outside_rim_max=0.1, vanish_outside_extra_frames=60,
              vanish_hand_frames=30)


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(pf.main, "PRODUCT_MAP", pf.PRODUCT_MAP)


def lab(monkeypatch, params=LAB):
    p = pf.make_pipeline(monkeypatch, dedup_window=0.0)
    p.configure_placement(params, pf.ROI)
    return p


def open_removals(p):
    """送出、還沒被收回的取出提示。"""
    sent = [m["event_id"] for m in prompts(p)]
    cancelled = {m.get("ref_event_id") for m in prompts(p, "ai_possible_removal_cancel")}
    return [e for e in sent if e not in cancelled]


def false_vanish(p):
    """放下一件時手碰到旁邊的牛奶，牛奶被擋住偵測不到；手離開、過了 grace → 誤送提示。"""
    pf.run(p, 3, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 5, [], [hand_on(FLOOR_A)])
    pf.run(p, GRACE + 2, [])
    assert len(prompts(p)) == 1, "前提：誤送了一次"


# ── 機制甲 ───────────────────────────────────────────────────────────────────

def absorbed_successor(p):
    """同一瓶牛奶以新軌跡在別處出現，投票放棄，件數判斷「最像購物車裡的 milk」認回（replay 的 [33]）。"""
    p.threshold = 1.01
    pf.run(p, 3, [(3, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    pf.run(p, SETTLE + 30, [(3, "milk", FLOOR_B)])
    p.threshold = 0.5


def test_premise_new_track_is_absorbed_and_cancels(monkeypatch):
    """前提：同一瓶牛奶以新軌跡在別處出現，件數判斷認回同款並收回提示。"""
    p = lab(monkeypatch)
    add(p)
    false_vanish(p)
    absorbed_successor(p)
    assert len(prompts(p, "ai_possible_removal_cancel")) >= 1
    assert pf.sent(p) == ["milk"], "沒有多加"


def test_cancelled_vanish_prompt_is_not_resent(monkeypatch):
    p = lab(monkeypatch)
    add(p)
    false_vanish(p)
    absorbed_successor(p)
    assert open_removals(p) == [], "牛奶還在籃子裡，不該有開著的取出提示"


def test_real_take_out_after_cancel_gets_its_own_prompt(monkeypatch):
    """vision 取出時有送新提示，但重送的舊提示還開著；dashboard 以 removal:<商品> 為 key，不開新的。"""
    p = lab(monkeypatch)
    add(p)
    false_vanish(p)
    absorbed_successor(p)
    before = len(prompts(p))
    pf.run(p, 3, [(3, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    pf.run(p, 10, [(3, "milk", OUT)], [hand_on(OUT)])
    pf.run(p, GRACE + 10, [])
    assert len(prompts(p)) == before + 1, "取出的那一刻要有新提示"
    assert open_removals(p) == [prompts(p)[-1]["event_id"]], "開著的只能是這次取出的提示"


# ── 機制乙 ───────────────────────────────────────────────────────────────────

def test_grab_without_overlap_frame_prompts(monkeypatch, capsys):
    p = lab(monkeypatch)
    add(p)
    pf.run(p, 60, [(1, "milk", FLOOR_A)])          # 靜置，離上次碰手很久
    pf.run(p, 10, [], [hand_on(FLOOR_A)])          # 手一到就偵測不到（握住）
    pf.run(p, GRACE + 10, [])
    assert "[removal-skip]" not in capsys.readouterr().out
    assert len(prompts(p)) == 1


def test_control_grab_with_overlap_frame_prompts(monkeypatch):
    """對照：只要有一幀手和商品重疊，同樣的動作就會提示。"""
    p = lab(monkeypatch)
    add(p)
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    pf.run(p, 1, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    pf.run(p, 10, [], [hand_on(FLOOR_A)])
    pf.run(p, GRACE + 10, [])
    assert len(prompts(p)) == 1


def test_hand_passing_occluded_item_that_comes_back_not_prompted(monkeypatch):
    """修機制乙時不能破壞的：手擋住、商品又回來 → 不提示。"""
    p = lab(monkeypatch)
    add(p)
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    pf.run(p, 10, [], [hand_on(FLOOR_A)])
    pf.run(p, GRACE + 10, [(1, "milk", FLOOR_A)])
    assert prompts(p) == []


def test_b1_off_keeps_old_behaviour(monkeypatch, capsys):
    """vanish_hand_frames=0（舊設定檔）：照舊 removal-skip，不提示。"""
    p = lab(monkeypatch, replace(LAB, vanish_hand_frames=0))
    add(p)
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    pf.run(p, 10, [], [hand_on(FLOOR_A)])
    pf.run(p, GRACE + 10, [])
    assert prompts(p) == []
    assert "[removal-skip]" in capsys.readouterr().out


def test_b1_hand_far_from_last_box_does_not_count(monkeypatch):
    """手在籃內別的位置（拿別的東西），沒碰到消失商品的框：不算碰手，照舊不提示。"""
    p = lab(monkeypatch)
    add(p)
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    pf.run(p, 10, [], [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 10, [])
    assert prompts(p) == []


def test_b1_hand_after_window_does_not_count(monkeypatch):
    """消失超過 vanish_hand_frames 才有手經過：不算。"""
    p = lab(monkeypatch)
    add(p)
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    pf.run(p, LAB.vanish_hand_frames + 5, [])
    pf.run(p, 10, [], [hand_on(FLOOR_A)])
    pf.run(p, GRACE + 10, [])
    assert prompts(p) == []


def test_b1_successor_near_last_box_not_prompted(monkeypatch):
    """手拿起來又放回附近，換了 ID：原位置附近有新軌跡，不提示。"""
    p = lab(monkeypatch)
    add(p)
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    pf.run(p, 10, [], [hand_on(FLOOR_A)])
    shifted = (FLOOR_A[0] + 20, FLOOR_A[1], FLOOR_A[2] + 20, FLOOR_A[3])
    pf.run(p, GRACE + 30, [(2, "milk", shifted)])
    assert prompts(p) == []
    assert pf.sent(p) == ["milk"]


def test_b1_prompted_once(monkeypatch):
    p = lab(monkeypatch)
    add(p)
    pf.run(p, 60, [(1, "milk", FLOOR_A)])
    pf.run(p, 10, [], [hand_on(FLOOR_A)])
    pf.run(p, GRACE * 4, [])
    assert len(prompts(p)) == 1
    assert p.control_events["vanish_hand_contact"] == 1


def test_a1_cancel_of_visible_owner_still_lets_it_prompt_later(monkeypatch):
    """甲1 不能擋住之後的消失：收回後商品被拿走（新的一次消失），照樣提示。"""
    p = lab(monkeypatch)
    add(p)
    false_vanish(p)
    absorbed_successor(p)
    assert open_removals(p) == []
    pf.run(p, 5, [(3, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    pf.run(p, 10, [], [hand_on(FLOOR_B)])
    pf.run(p, GRACE + 10, [])
    assert len(open_removals(p)) == 1


def test_config_vanish_hand_frames_default_off_yaml_on(tmp_path):
    from recognition.config import Config, ConfigError, Placement
    assert Placement().vanish_hand_frames == 0
    assert Config.load().placement.vanish_hand_frames == 30
    import yaml
    from pathlib import Path
    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    raw["placement"]["vanish_hand_frames"] = -1
    c = tmp_path / "c.yaml"
    c.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match="vanish_hand_frames"):
        Config.load(c)
