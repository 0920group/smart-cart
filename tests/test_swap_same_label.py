"""同一件商品換了姿勢，被定論後的外觀確認誤判成 ID 交換，又加入一次。

情境：米漿拿在手上時取得參考特徵，
放到籃底之後外觀相似度掉到 0.60 以下，軌跡被重設、重新辨識還是米漿，送出第二次。
放置確認開、關都會發生。

修正：
- A：外觀變了但檢索仍是同一標籤且過門檻 → 同一件，更新參考特徵，不重設
- B：放置確認開啟時，進入 PLACED 就重新取參考特徵（放下後的樣子）

這裡的兩種顏色都檢索成 milk（0.87、0.88），但彼此只有 0.54，低於 TRACK_APPEARANCE_MIN。
"""

import numpy as np
import pytest
import supervision as sv

import main
import test_cart_control as cc
import test_placement_fsm as pf

_n = lambda v: np.asarray(v, dtype=np.float64) / np.linalg.norm(v)

LIB = {"milk": _n([1, 1, 0.2]), "water": _n([0, 0, 1]), "juice": _n([1, 0, 1])}
HELD_LOOK = _n([1, 0.3, 0])        # 拿在手上的樣子
PLACED_LOOK = _n([0.3, 1, 0.15])   # 放在籃底的樣子
OTHER = _n([0, 0.1, 1])            # 真的換成別的商品（water）
PRODUCT_MAP = {k: {"db_key": k, "display": k} for k in LIB}


class Library:
    def __init__(self):
        self.embedder = cc.FakeEmbedder()

    def search_by_embedding(self, emb, top_k=10):
        scored = [(label, "", float(emb @ v)) for label, v in LIB.items()]
        return sorted(scored, key=lambda r: r[2], reverse=True)[:top_k]


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(main, "PRODUCT_MAP", PRODUCT_MAP)


def test_premise_colours():
    e = cc.FakeEmbedder()
    held, placed = (e.extract(np.full((10, 10, 3), (c * 255).astype(np.uint8)))
                    for c in (HELD_LOOK, PLACED_LOOK))
    lib = Library()
    assert lib.search_by_embedding(held)[0][0] == "milk"
    assert lib.search_by_embedding(placed)[0][0] == "milk"
    assert float(held @ placed) < main.TRACK_APPEARANCE_MIN, "前提：外觀確認會判定為交換"


def paint(objects):
    frame = np.zeros((cc.H, cc.W, 3), dtype=np.uint8)
    for _, rgb, (x1, y1, x2, y2) in objects:
        frame[y1:y2, x1:x2] = (rgb * 255).astype(np.uint8)[::-1]
    return frame


def detections(objects, **extra):
    return sv.Detections(
        xyxy=np.array([b for _, _, b in objects], dtype=np.float32),
        confidence=np.full(len(objects), 0.9, dtype=np.float32),
        tracker_id=np.array([t for t, _, _ in objects]), **extra)


# ── A：放置確認關閉（目前的 demo）────────────────────────────────────────────

def plain(**kw):
    p = cc.make_pipeline(verify_every=10, **kw)
    p.feature_lib = Library()
    return p


def plain_run(p, frames, rgb):
    box = cc.slot(0)
    for _ in range(frames):
        p.tracker.next = detections([(1, rgb, box)])
        p.process_frame(paint([(1, rgb, box)]))


def test_same_item_new_pose_is_not_charged_twice():
    p = plain()
    plain_run(p, 20, HELD_LOOK)
    assert cc.sent_names(p) == ["milk"]
    plain_run(p, 60, PLACED_LOOK)
    assert cc.sent_names(p) == ["milk"], "S11：同一件換了姿勢不能再收一次"
    assert p.control_events["swap_after_settle"] == 0
    assert p.control_events["appearance_changed_same_label"] == 1


def test_reference_follows_new_pose():
    """更新參考特徵之後，同一個姿勢不會每次外觀確認都再判斷一次。"""
    p = plain()
    plain_run(p, 20, HELD_LOOK)
    plain_run(p, 100, PLACED_LOOK)
    assert p.control_events["appearance_changed_same_label"] == 1
    ref = p._tracks[1].best_emb
    assert float(ref @ cc.FakeEmbedder().extract(
        np.full((4, 4, 3), (PLACED_LOOK * 255).astype(np.uint8)))) > 0.99


def test_really_different_item_is_still_reset_and_charged():
    p = plain()
    plain_run(p, 20, HELD_LOOK)
    plain_run(p, 60, OTHER)
    assert cc.sent_names(p) == ["milk", "water"]
    assert p.control_events["swap_after_settle"] == 1
    assert p.control_events["appearance_changed_same_label"] == 0


def test_same_label_below_threshold_is_still_a_swap():
    """檢索是同一標籤但分數不到門檻：沒有把握是同一件，照舊當成交換。"""
    p = plain()
    plain_run(p, 20, HELD_LOOK)
    assert cc.sent_names(p) == ["milk"]
    p.threshold = 0.90                         # PLACED_LOOK 檢索仍是 milk，但 0.88 < 0.90
    plain_run(p, 60, PLACED_LOOK)
    assert p.control_events["appearance_changed_same_label"] == 0
    assert p.control_events["swap_after_settle"] == 1


def test_gave_up_track_has_no_label_and_keeps_old_behaviour():
    """放棄的軌跡沒有定論標籤，外觀劇變照舊重設（之後才有機會辨識成功）。"""
    p = plain(max_samples=6, similarity_threshold=0.95)
    plain_run(p, 30, HELD_LOOK)
    assert p._tracks[1].gave_up
    p.threshold = 0.70
    plain_run(p, 60, OTHER)
    assert p.control_events["swap_after_settle"] == 1
    assert cc.sent_names(p) == ["water"]


# ── B：放置確認開啟 ───────────────────────────────────────────────────────────

def placed_pipeline(monkeypatch):
    p = pf.make_pipeline(monkeypatch, verify_every=10)
    p.feature_lib = Library()
    return p


def placed_step(p, rgb, box, hands=()):
    p.tracker.next = detections([(1, rgb, box)], class_id=np.ones(1, dtype=int))
    p.yolo.next = (sv.Detections(xyxy=np.array(hands, dtype=np.float32),
                                 confidence=np.full(len(hands), 0.9, dtype=np.float32),
                                 class_id=np.zeros(len(hands), dtype=int))
                   if hands else sv.Detections.empty())
    p.process_frame(paint([(1, rgb, box)]))


def test_reference_is_refreshed_when_placed(monkeypatch):
    """B：放下那一刻換成放下後的樣子，之後的外觀確認不必走到 A。"""
    p = placed_pipeline(monkeypatch)
    for _ in range(5):
        placed_step(p, HELD_LOOK, pf.OUT, [pf.hand_on(pf.OUT)])
    for _ in range(25):
        placed_step(p, HELD_LOOK, pf.FLOOR_A, [pf.hand_on(pf.FLOOR_A)])
    assert p._tracks[1].pending_label == "milk"
    # 放手的同時商品倒下，樣子變了
    for _ in range(60):
        placed_step(p, PLACED_LOOK, pf.FLOOR_A)
    assert cc.sent_names(p) == ["milk"]
    st = p._tracks[1]
    placed = cc.FakeEmbedder().extract(
        np.full((4, 4, 3), (PLACED_LOOK * 255).astype(np.uint8)))
    assert float(st.best_emb @ placed) > 0.99
    assert p.control_events["reference_refreshed_on_place"] == 1
    assert p.control_events["swap_after_settle"] == 0
    # 去重用的送出紀錄也換成放下後的樣子：籃內撥動換 ID 時才比得到
    [r] = p._recent_emits
    assert float(r.emb @ placed) > 0.99


def test_placed_refresh_still_detects_real_swap(monkeypatch):
    p = placed_pipeline(monkeypatch)
    for _ in range(5):
        placed_step(p, HELD_LOOK, pf.OUT, [pf.hand_on(pf.OUT)])
    for _ in range(25):
        placed_step(p, HELD_LOOK, pf.FLOOR_A, [pf.hand_on(pf.FLOOR_A)])
    for _ in range(60):
        placed_step(p, OTHER, pf.FLOOR_A)
    # 放下那一刻的外觀確認發現是別的商品：重設，掛起的 milk 不送；新物體重新辨識、
    # 放下之後送出 water（它自己的參考也在放下時更新一次）
    assert p.control_events["swap_after_settle"] == 1
    assert p.control_events["appearance_changed_same_label"] == 0
    assert cc.sent_names(p) == ["water"]
