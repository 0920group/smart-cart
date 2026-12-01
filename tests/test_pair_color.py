"""米漿、豆漿的顏色輔助判斷。顏色用合成的色塊，不靠實際照片。"""

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import test_placement_fsm as pf
from recognition.config import Config
from recognition.pair_color import PairColor, decide, warm_fraction

CFG = PairColor(enabled=True)
TAN_BGR = (120, 180, 220)       # 米橘色（H 約 15、S 約 115、V 220）
WHITE_BGR = (235, 240, 240)
SKIN_BGR = (110, 150, 210)      # 皮膚色相也落在米橘範圍
GREEN_BGR = (90, 170, 80)


def patch(color, h=60, w=40):
    return np.full((h, w, 3), color, np.uint8)


def test_tan_color_is_in_the_warm_range():
    h, s, v = cv2.cvtColor(patch(TAN_BGR, 1, 1), cv2.COLOR_BGR2HSV)[0, 0]
    assert CFG.hue_range[0] <= h <= CFG.hue_range[1] and s >= CFG.sat_min and v >= CFG.val_min


def test_warm_fraction_counts_only_object_pixels():
    img = patch(WHITE_BGR)
    img[:, :20] = TAN_BGR
    obj = np.zeros(img.shape[:2], bool)
    obj[:, :20] = True
    assert warm_fraction(img, obj, None, CFG) == pytest.approx(1.0)
    obj[:, :] = True
    assert warm_fraction(img, obj, None, CFG) == pytest.approx(0.5)


def test_hand_pixels_are_excluded():
    img = patch(WHITE_BGR)
    img[:, :20] = SKIN_BGR
    obj = np.ones(img.shape[:2], bool)
    hand = np.zeros_like(obj)
    hand[:, :20] = True
    assert warm_fraction(img, obj, None, CFG) > 0.4, "前提：皮膚會被算成米橘色"
    assert warm_fraction(img, obj, hand, CFG) == pytest.approx(0.0)


def test_too_few_pixels_is_unknown():
    img = patch(TAN_BGR, 10, 10)
    assert warm_fraction(img, np.ones((10, 10), bool), None, CFG) is None


@pytest.mark.parametrize("frac,expected", [(None, None), (0.9, "rice milk"), (CFG.warm_min, "rice milk"),
                                           (0.35, None), (CFG.cool_max, "soy milk"), (0.0, "soy milk")])
def test_decide(frac, expected):
    assert decide(frac, CFG) == expected


def test_applies_when_top_is_either_of_the_pair():
    """放回的米漿第一名豆漿、第二名是別的商品，也要看顏色。"""
    assert CFG.applies("rice milk", "soy milk") and CFG.applies("soy milk", "rice milk")
    assert CFG.applies("soy milk", "milk") and CFG.applies("rice milk", None)
    assert not CFG.applies("milk", "soy milk")
    assert not PairColor().applies("rice milk", "soy milk"), "預設關閉"


# ── 接進取樣流程 ─────────────────────────────────────────────────────────────

def vote(monkeypatch, color, label="soy milk", rival="rice milk", hand=None, enabled=True):
    p = pf.make_pipeline(monkeypatch)
    p.pair_color = replace(CFG, enabled=enabled)
    frame = np.full((200, 200, 3), WHITE_BGR, np.uint8)
    frame[50:150, 50:150] = color
    mask = np.zeros((200, 200), bool)
    mask[50:150, 50:150] = True
    tracked = SimpleNamespace(xyxy=np.array([[40, 40, 160, 160]], float), mask=np.array([mask]))
    stats = {"rival_label": rival, "rival_similarity": 0.80,
             "pair_scores": {label: 0.85, ({"rice milk", "soy milk"} - {label} or {"x"}).pop(): 0.78}}
    out = p._pair_color_vote(label, 0.85, stats, frame, tracked, 0, hand)
    return out, stats, p


def test_color_agrees_keeps_the_vote(monkeypatch):
    (label, score, abstain), _, _ = vote(monkeypatch, WHITE_BGR, label="soy milk")
    assert (label, score, abstain) == ("soy milk", 0.85, False)


def test_color_disagrees_flips_to_the_other_with_its_score(monkeypatch):
    """米橘色的米漿被檢索成豆漿。改投米漿，分數用米漿自己的。"""
    (label, score, abstain), stats, p = vote(monkeypatch, TAN_BGR, label="soy milk")
    assert (label, score, abstain) == ("rice milk", 0.78, False)
    assert p.control_events["pair_color_flip"] == 1
    assert stats["pair_color"] > CFG.warm_min


def test_unclear_color_abstains(monkeypatch):
    """米橘色只佔三成多（逆光、只看到側面）：落在兩個門檻中間，這一票不投。"""
    p = pf.make_pipeline(monkeypatch)
    p.pair_color = CFG
    frame = np.full((200, 200, 3), WHITE_BGR, np.uint8)
    frame[50:150, 50:85] = TAN_BGR          # 物件 100 欄裡的 35 欄
    mask = np.zeros((200, 200), bool)
    mask[50:150, 50:150] = True
    tracked = SimpleNamespace(xyxy=np.array([[40, 40, 160, 160]], float), mask=np.array([mask]))
    stats = {"rival_label": "soy milk", "rival_similarity": 0.80,
             "pair_scores": {"rice milk": 0.85, "soy milk": 0.80}}
    label, score, abstain = p._pair_color_vote("rice milk", 0.85, stats, frame, tracked, 0, None)
    assert stats["pair_color"] == pytest.approx(0.35)
    assert abstain and label == "rice milk"
    assert p.control_events["pair_color_abstain"] == 1


def test_hand_over_the_carton_is_not_counted(monkeypatch):
    """手握著白色的豆漿：皮膚不能把它算成米漿。"""
    hand = np.zeros((200, 200), bool)
    hand[50:150, 50:150] = True
    (label, _, abstain), _, _ = vote(monkeypatch, SKIN_BGR, label="soy milk", hand=[hand])
    assert abstain and label == "soy milk", "整件都是手 → 像素不夠，不投票"


def test_flip_without_partner_in_results_is_not_accepted(monkeypatch):
    """另一款不在檢索結果裡：分數 0，過不了門檻，等於這一票不投。"""
    p = pf.make_pipeline(monkeypatch)
    p.pair_color = CFG
    frame = np.full((200, 200, 3), TAN_BGR, np.uint8)
    tracked = SimpleNamespace(xyxy=np.array([[40, 40, 160, 160]], float),
                              mask=np.array([np.ones((200, 200), bool)]))
    stats = {"rival_label": "milk", "rival_similarity": 0.7, "pair_scores": {"soy milk": 0.85}}
    label, score, abstain = p._pair_color_vote("soy milk", 0.85, stats, frame, tracked, 0, None)
    assert label == "rice milk" and score == 0.0 and score < p.threshold


def test_other_products_are_untouched(monkeypatch):
    (label, score, abstain), stats, _ = vote(monkeypatch, TAN_BGR, label="milk", rival="soy milk")
    assert (label, score, abstain) == ("milk", 0.85, False) and "pair_color" not in stats


def test_disabled_does_nothing(monkeypatch):
    (label, score, abstain), stats, _ = vote(monkeypatch, TAN_BGR, enabled=False)
    assert (label, score, abstain) == ("soy milk", 0.85, False) and "pair_color" not in stats


def test_old_config_without_section_is_off_and_env_overrides(monkeypatch):
    assert PairColor().enabled is False
    monkeypatch.setenv("RECOG_PAIR_COLOR", "1")
    assert Config.load().pair_color.enabled is True


# ── 外觀確認也看顏色 ─────────────────────────────────────────────────────────

def settled_state(p, label="rice milk", zone="PLACED", contact_ago=1000, manual=False):
    st = pf.main._TrackState()
    st.settled_label, st.emitted, st.manual_added = label, True, manual
    st.place.zone = pf.Zone[zone]
    st.last_contact_frame = -contact_ago
    return st


def check(monkeypatch, color, **kw):
    p = pf.make_pipeline(monkeypatch)
    p.pair_color = CFG
    frame = np.full((200, 200, 3), WHITE_BGR, np.uint8)
    frame[50:150, 50:150] = color
    mask = np.zeros((200, 200), bool)
    mask[50:150, 50:150] = True
    tracked = SimpleNamespace(xyxy=np.array([[40, 40, 160, 160]], float), mask=np.array([mask]))
    return p._pair_color_contradicts(7, settled_state(p, **kw), tracked, 0, frame, 0), p


def test_rice_label_on_white_carton_is_a_swap(monkeypatch):
    """[158] 投票時是米漿，換位置後框在豆漿上，外觀確認看不出來。"""
    swapped, p = check(monkeypatch, WHITE_BGR, label="rice milk")
    assert swapped and p.control_events["pair_color_swap"] == 1


def test_matching_color_is_not_a_swap(monkeypatch):
    assert not check(monkeypatch, TAN_BGR, label="rice milk")[0]
    assert not check(monkeypatch, WHITE_BGR, label="soy milk")[0]


@pytest.mark.parametrize("kw", [dict(zone="HELD"), dict(contact_ago=5), dict(manual=True),
                                dict(label="milk")])
def test_color_swap_only_when_placed_untouched_and_auto(monkeypatch, kw):
    """手在附近（皮膚算成米橘色）、拿在手上、顧客手動選的、不是這一對：都不看顏色。"""
    kw.setdefault("label", "rice milk")
    assert not check(monkeypatch, WHITE_BGR, **kw)[0]


def test_deployed_config_turns_pair_color_on(monkeypatch):
    monkeypatch.delenv("RECOG_PAIR_COLOR", raising=False)
    pc = Config.load().pair_color
    assert pc.enabled and pc.labels == ("rice milk", "soy milk")
    assert pc.cool_max < pc.warm_min
