"""放置狀態機：狀態轉換本身，以及接進 process_frame 之後的送出行為。

和 test_cart_control.py
一樣不載入模型：偵測逐幀由腳本指定，商品是純色方塊，假嵌入器拿平均顏色當特徵。
商品和手都只給框、不給 seg mask，狀態機用框代替 mask（placement_fsm.box_mask），
所以裁切的顏色不會被白底稀釋。mask 本身的路徑在前半段的純函式測試裡測。

ROI 用 config.yaml 校正的那組（籃底近端兩角在籃框下緣之下，和實際的斜拍一樣）。
"""

import json
from dataclasses import replace

import numpy as np
import pytest
import supervision as sv

import main
from recognition import placement_fsm as fsm
from recognition.classes import resolve_class_split
from recognition.config import Config, ConfigError, Placement
from recognition.placement_fsm import Zone
from recognition.roi import BasketROI

from test_cart_control import (GALLERY, PRODUCT_MAP, FakeLibrary, FakeRecorder,
                               FakeSio, ScriptedTracker, H, W)

ROI = BasketROI.from_dict({
    "rim": [[0.31250, 0.28333], [0.82656, 0.28889], [0.89844, 0.78611], [0.25156, 0.80139]],
    "floor": [[0.35156, 0.55694], [0.73672, 0.55556], [0.78125, 0.87917], [0.34375, 0.88194]],
})
PARAMS = replace(Placement(), enabled=True)

# 畫面位置（像素，1280x720）。籃框 y 約 204–577，籃底 y 約 400–635
OUT = (60, 300, 180, 420)            # 籃子左邊，完全在籃框外
HOVER = (600, 220, 720, 340)         # 籃框內、但接地點在籃底上方（拿在籃子上方）
FLOOR_A = (500, 440, 620, 560)
FLOOR_B = (700, 440, 820, 560)
FLOOR_C = (560, 300, 680, 520)       # 高瓶子：mask 往上超出籃底很多，接地點仍在籃底
NEAR = (600, 480, 720, 630)          # 籃底近相機那一側：接地點在籃框外、mask 過半在籃框內


def hand_on(box):
    """蓋住商品上緣 20 px 的手：碰到（contact 高），但遮擋 < occlusion_max。"""
    x1, y1, x2, _ = box
    return (x1, y1 - 80, x2, y1 + 20)


# ── 純函式：狀態轉換 ──────────────────────────────────────────────────────────

def obs(rim=1.0, floor=True, contact=0.0, occlusion=0.0, center=(500.0, 500.0)):
    return fsm.Observation(rim_ratio=rim, foot_in_floor=floor, contact=contact,
                           occlusion=occlusion, center=center, frame_wh=(W, H))


def run_obs(st, o, n, params=PARAMS):
    return [e for e in (fsm.step(st, o, params) for _ in range(n)) if e]


def test_born_outside_then_enters_via_rim():
    st = fsm.PlacementState()
    assert fsm.step(st, obs(rim=0.1), PARAMS) is None
    assert st.zone is Zone.OUTSIDE
    assert fsm.step(st, obs(rim=0.6, contact=0.5), PARAMS) == fsm.ENTERED
    assert st.zone is Zone.HELD and st.entered_via_rim


def test_born_inside_is_held_and_not_via_rim():
    st = fsm.PlacementState()
    fsm.step(st, obs(rim=0.9, contact=0.5), PARAMS)
    assert st.zone is Zone.HELD and not st.entered_via_rim


def test_release_needs_n_frames_without_contact():
    st = fsm.PlacementState()
    fsm.step(st, obs(rim=0.1), PARAMS)
    run_obs(st, obs(contact=0.5), 10)
    events = run_obs(st, obs(), PARAMS.release_frames - 1)
    assert events == [fsm.ENTERED] or events == []
    assert st.zone is Zone.HELD
    assert fsm.step(st, obs(), PARAMS) == fsm.PLACED_EVENT
    assert st.zone is Zone.PLACED


def test_contact_resets_release_count():
    st = fsm.PlacementState()
    fsm.step(st, obs(rim=0.9), PARAMS)
    run_obs(st, obs(), 10)
    fsm.step(st, obs(contact=0.5), PARAMS)
    assert st.release_count == 0
    run_obs(st, obs(), PARAMS.release_frames - 1)
    assert st.zone is Zone.HELD


def test_moving_without_hand_is_not_placed():
    """hand 漏偵的備援：沒偵測到手時，仍然要靜止才算放開。"""
    st = fsm.PlacementState()
    fsm.step(st, obs(rim=0.9), PARAMS)
    for k in range(40):
        fsm.step(st, obs(center=(400.0 + 10 * k, 500.0)), PARAMS)
    assert st.zone is Zone.HELD
    assert st.release_count >= PARAMS.release_frames


def test_footpoint_outside_floor_is_not_placed():
    st = fsm.PlacementState()
    fsm.step(st, obs(rim=0.9, floor=False), PARAMS)
    run_obs(st, obs(floor=False), 40)
    assert st.zone is Zone.HELD


def test_occluded_frames_are_skipped_not_counted():
    st = fsm.PlacementState()
    fsm.step(st, obs(rim=0.9), PARAMS)
    run_obs(st, obs(), 5)
    before = st.release_count
    run_obs(st, obs(occlusion=0.9), 30)
    assert st.release_count == before and st.zone is Zone.HELD


def test_leaving_rim_while_held_is_abandoned_and_returns_outside():
    st = fsm.PlacementState()
    fsm.step(st, obs(rim=0.1), PARAMS)
    fsm.step(st, obs(rim=0.9, contact=0.5), PARAMS)
    assert fsm.step(st, obs(rim=0.2, contact=0.5), PARAMS) == fsm.ABANDONED
    assert st.zone is Zone.OUTSIDE
    assert fsm.step(st, obs(rim=0.9, contact=0.5), PARAMS) == fsm.ENTERED


def test_leaving_rim_after_placed_is_left():
    st = fsm.PlacementState()
    fsm.step(st, obs(rim=0.9), PARAMS)
    run_obs(st, obs(), 20)
    assert st.zone is Zone.PLACED
    assert fsm.step(st, obs(rim=0.1, contact=0.5), PARAMS) == fsm.LEFT
    assert st.zone is Zone.OUTSIDE


def test_resolve_needs_enabled_roi_and_class_split():
    off_roi = BasketROI.from_dict(None)
    assert fsm.resolve(PARAMS, ROI, True)[0] is True
    assert fsm.resolve(Placement(), ROI, True) == (False, "placement.enabled 關閉")
    ok, why = fsm.resolve(PARAMS, off_roi, True)
    assert not ok and "basket_roi" in why
    ok, why = fsm.resolve(PARAMS, ROI, False)
    assert not ok and "class_split" in why


# ── 純函式：幾何（用真的 mask）────────────────────────────────────────────────

def geom():
    return fsm.Geometry(ROI, PARAMS, W, H)


def test_near_side_footpoint_outside_rim_but_mask_mostly_inside():
    g = geom()
    m = fsm.box_mask(NEAR, H, W)
    o = g.observe(m, [], NEAR)
    fp = (660.0, 629.0)
    from recognition.placement import in_polygon
    assert not in_polygon(fp, g.rim_px), "前提：接地點投影在籃框外"
    assert o.rim_ratio > 0.5 and o.foot_in_floor


def test_tall_bottle_mask_mostly_above_floor_still_has_footpoint_in_floor():
    """放下只看接地點：floor_inside_min 不參與判斷。"""
    from recognition.placement import inside_ratio
    g = geom()
    m = fsm.box_mask(FLOOR_C, H, W)
    assert inside_ratio(m, g.floor_px) < PARAMS.floor_inside_min
    assert g.observe(m, [], FLOOR_C).foot_in_floor


def test_hands_outside_rim_are_filtered():
    g = geom()
    inside = fsm.box_mask(hand_on(FLOOR_A), H, W)
    outside = fsm.box_mask((1150, 600, 1270, 710), H, W)
    kept = g.hands_in_rim([inside, outside])
    assert len(kept) == 1 and kept[0] is inside


def test_hover_footpoint_not_in_floor():
    g = geom()
    m = fsm.box_mask(HOVER, H, W)
    o = g.observe(m, [], HOVER)
    assert o.rim_ratio > 0.5 and not o.foot_in_floor


def test_irregular_seg_mask():
    """真的 seg mask（不是框）：圓形商品放在籃底。"""
    g = geom()
    yy, xx = np.mgrid[:H, :W]
    m = (xx - 600) ** 2 + (yy - 500) ** 2 <= 50 ** 2
    hand = np.zeros_like(m)
    hand[430:470, 560:640] = True
    o = g.observe(m, g.hands_in_rim([hand]), (550, 450, 650, 550))
    assert o.rim_ratio == pytest.approx(1.0)
    assert o.foot_in_floor
    assert o.contact > PARAMS.contact_min
    assert 0 < o.occlusion < 1


# ── 設定與 --roi ──────────────────────────────────────────────────────────────

def test_config_placement_deployed_on():
    cfg = Config.load()
    assert cfg.placement.enabled is True, "和 class_split 一起開"
    assert cfg.detect.class_split is True, "放置確認要有分流才會作用"
    assert cfg.placement.rim_inside_min == 0.5


def test_config_placement_env_override(monkeypatch):
    monkeypatch.setenv("RECOG_PLACEMENT", "0")
    assert Config.load().placement.enabled is False
    monkeypatch.setenv("RECOG_PLACEMENT", "1")
    assert Config.load().placement.enabled is True


def test_config_rejects_bad_rim_inside_min(tmp_path):
    import yaml
    from recognition.config import DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["placement"]["rim_inside_min"] = 1.5
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match="rim_inside_min"):
        Config.load(p)


def test_roi_file_accepts_whole_config_or_bare_block(tmp_path):
    import yaml
    block = {"rim": [list(p) for p in ROI.rim], "floor": [list(p) for p in ROI.floor]}
    a = tmp_path / "a.yaml"
    a.write_text(yaml.safe_dump({"basket_roi": block}), encoding="utf-8")
    b = tmp_path / "b.yaml"
    b.write_text(yaml.safe_dump(block), encoding="utf-8")
    assert fsm.load_roi_file(a).rim == ROI.rim
    assert fsm.load_roi_file(b).floor == ROI.floor
    c = tmp_path / "c.yaml"
    c.write_text("basket_roi: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rim"):
        fsm.load_roi_file(c)


# ── 接進管線 ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(main, "PRODUCT_MAP", PRODUCT_MAP)


class HandYolo:
    """YOLO 的位置只用來回傳這一幀的手；商品由 ScriptedTracker 直接給（含 tracker ID）。"""

    def __init__(self):
        self.next = sv.Detections.empty()

    def __call__(self, frame, **kw):
        return [self.next]


def make_pipeline(monkeypatch, enabled=True, class_split=True, roi=ROI, **overrides):
    params = dict(sio=FakeSio(), dedup_window=20.0, min_samples_to_emit=5,
                  max_samples=15, resample_every=3)
    params.update(overrides)
    p = main.SmartCartPipeline.__new__(main.SmartCartPipeline)
    p._setup_state(**params)
    p.class_split = resolve_class_split({0: "hand", 1: "product"}, class_split)
    p.configure_placement(replace(PARAMS, enabled=enabled), roi)
    p.yolo = HandYolo()
    p.tracker = ScriptedTracker()
    p.feature_lib = FakeLibrary()
    monkeypatch.setattr(sv.Detections, "from_ultralytics", staticmethod(lambda r: r))
    passthrough = type("P", (), {"annotate": lambda self, img, det, **kw: img})()
    p.box_annotator = p.label_annotator = p.mask_annotator = passthrough
    return p


def step(p, objects, hands=()):
    """objects 是 [(tracker_id, 商品名, 框), ...]，hands 是手的框。"""
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for _, product, (x1, y1, x2, y2) in objects:
        frame[y1:y2, x1:x2] = (GALLERY[product] * 255).astype(np.uint8)[::-1]
    p.tracker.next = (sv.Detections(
        xyxy=np.array([b for _, _, b in objects], dtype=np.float32),
        confidence=np.full(len(objects), 0.9, dtype=np.float32),
        tracker_id=np.array([t for t, _, _ in objects]),
        class_id=np.ones(len(objects), dtype=int),
    ) if objects else sv.Detections.empty())
    p.yolo.next = (sv.Detections(
        xyxy=np.array(hands, dtype=np.float32),
        confidence=np.full(len(hands), 0.9, dtype=np.float32),
        class_id=np.zeros(len(hands), dtype=int),
    ) if hands else sv.Detections.empty())
    p.process_frame(frame)


def run(p, frames, objects, hands=()):
    for _ in range(frames):
        step(p, objects, hands)


def sent(p):
    return [m["name"] for m in p.sio.sent]


def bring_in(p, tid, product, box, held=25):
    """從籃外拿進來，手一直碰著。held 夠長，投票會在手上先有定論。"""
    run(p, 5, [(tid, product, OUT)], [hand_on(OUT)])
    run(p, held, [(tid, product, box)], [hand_on(box)])


def test_normal_add_waits_until_released(monkeypatch):
    p = make_pipeline(monkeypatch)
    bring_in(p, 1, "milk", FLOOR_A)
    assert sent(p) == [], "還拿在手上：投票有定論也不能送出"
    assert p._tracks[1].pending_label == "milk"
    assert p._tracks[1].zone is Zone.HELD
    run(p, PARAMS.release_frames + 5, [(1, "milk", FLOOR_A)])
    assert sent(p) == ["milk"]
    assert p._tracks[1].zone is Zone.PLACED
    run(p, 30, [(1, "milk", FLOOR_A)])
    assert sent(p) == ["milk"], "只送一次"


def test_place_release_decided_after_placed(monkeypatch):
    p = make_pipeline(monkeypatch)
    run(p, 3, [(1, "water", OUT)], [hand_on(OUT)])
    run(p, 2, [(1, "water", FLOOR_A)], [hand_on(FLOOR_A)])
    run(p, 40, [(1, "water", FLOOR_A)])
    assert sent(p) == ["water"]


def test_hover_is_not_added(monkeypatch):
    rec = FakeRecorder()
    p = make_pipeline(monkeypatch, recorder=rec)
    run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    run(p, 90, [(1, "milk", HOVER)], [hand_on(HOVER)])
    run(p, 10, [(1, "milk", OUT)], [hand_on(OUT)])
    assert sent(p) == []
    assert [e["suppress_reason"] for e in rec.emits] == ["abandoned_outside"]


def test_hover_without_hand_detection_is_not_added(monkeypatch):
    """手沒被偵測到也一樣：接地點不在籃底就不算放下。"""
    p = make_pipeline(monkeypatch)
    run(p, 5, [(1, "milk", OUT)])
    run(p, 90, [(1, "milk", HOVER)])
    assert sent(p) == []


def test_outside_is_not_added(monkeypatch):
    rec = FakeRecorder()
    p = make_pipeline(monkeypatch, recorder=rec)
    run(p, 90, [(1, "milk", OUT)], [hand_on(OUT)])
    run(p, 60, [(1, "milk", OUT)])
    assert sent(p) == []
    assert p._tracks[1].zone is Zone.OUTSIDE
    assert rec.emits == []


def test_place_takeback_is_not_added(monkeypatch):
    rec = FakeRecorder()
    p = make_pipeline(monkeypatch, recorder=rec)
    bring_in(p, 1, "milk", FLOOR_A, held=60)
    run(p, 10, [(1, "milk", OUT)], [hand_on(OUT)])
    assert sent(p) == []
    [row] = rec.emits
    assert row["suppress_reason"] == "abandoned_outside"
    assert row["label"] == "milk"
    assert p.control_events["abandoned_outside"] == 1


def test_abandoned_then_put_back_with_same_id_is_added_once(monkeypatch):
    """回到 OUTSIDE 而不是結束軌跡：同一個 ID 放回來照常加入。"""
    p = make_pipeline(monkeypatch)
    bring_in(p, 1, "milk", FLOOR_A)
    run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    run(p, 5, [(1, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    run(p, 30, [(1, "milk", FLOOR_A)])
    assert sent(p) == ["milk"]


def test_rearrange_with_id_change_is_added_once(monkeypatch):
    rec = FakeRecorder()
    p = make_pipeline(monkeypatch, recorder=rec)
    bring_in(p, 1, "milk", FLOOR_A)
    run(p, 30, [(1, "milk", FLOOR_A)])
    assert sent(p) == ["milk"]
    # 撥動：同一個 ID 被手推到另一邊，再放開
    run(p, 10, [(1, "milk", FLOOR_B)], [hand_on(FLOOR_B)])
    run(p, 30, [(1, "milk", FLOOR_B)])
    # 撥動時換追蹤 ID：舊的不見，新的在籃內出生
    run(p, 3, [], [hand_on(FLOOR_A)])
    run(p, 10, [(2, "milk", FLOOR_A)], [hand_on(FLOOR_A)])
    run(p, 40, [(2, "milk", FLOOR_A)])
    assert sent(p) == ["milk"]
    assert not p._tracks[2].entered_via_rim
    reasons = [e["suppress_reason"] for e in rec.emits if e["suppressed"]]
    assert reasons == ["dedup_born_inside"]


def test_two_items_in_one_hand_are_added_once_each(monkeypatch):
    p = make_pipeline(monkeypatch)
    out2 = (200, 300, 320, 420)
    run(p, 5, [(1, "milk", OUT), (2, "water", out2)], [(60, 220, 320, 320)])
    both = [(1, "milk", FLOOR_A), (2, "water", FLOOR_B)]
    run(p, 25, both, [(500, 360, 820, 460)])
    assert sent(p) == []
    run(p, 40, both)
    assert sorted(sent(p)) == ["milk", "water"]


def test_two_hands_second_item_while_other_hand_touches_first(monkeypatch):
    p = make_pipeline(monkeypatch)
    bring_in(p, 1, "milk", FLOOR_A)
    run(p, 30, [(1, "milk", FLOOR_A)])
    assert sent(p) == ["milk"]
    # 另一隻手碰著第一件，同時第二件被拿進來
    run(p, 5, [(1, "milk", FLOOR_A), (2, "water", OUT)], [hand_on(FLOOR_A), hand_on(OUT)])
    run(p, 25, [(1, "milk", FLOOR_A), (2, "water", FLOOR_B)],
        [hand_on(FLOOR_A), hand_on(FLOOR_B)])
    run(p, 40, [(1, "milk", FLOOR_A), (2, "water", FLOOR_B)])
    assert sent(p) == ["milk", "water"]


def test_same_twice_is_added_twice(monkeypatch):
    """第二件從籃外進來（entered_via_rim）就跳過去重，即使第一件那時看不到。"""
    rec = FakeRecorder()
    p = make_pipeline(monkeypatch, recorder=rec)
    bring_in(p, 1, "milk", FLOOR_A)
    run(p, 30, [(1, "milk", FLOOR_A)])
    run(p, 5, [])                                   # 第一件被擋住
    bring_in(p, 2, "milk", FLOOR_A)
    run(p, 30, [(2, "milk", FLOOR_A)])
    assert sent(p) == ["milk", "milk"]
    assert [e["entered_via_rim"] for e in rec.emits] == [1, 1]


def test_same_twice_would_be_deduped_with_placement_off(monkeypatch):
    """對照：關掉放置確認，同樣的畫面會被去重成一件（決策 #14 要解決的就是這個）。"""
    p = make_pipeline(monkeypatch, enabled=False)
    bring_in(p, 1, "milk", FLOOR_A)
    run(p, 30, [(1, "milk", FLOOR_A)])
    run(p, 5, [])
    bring_in(p, 2, "milk", FLOOR_A)
    run(p, 30, [(2, "milk", FLOOR_A)])
    assert sent(p) == ["milk"]


def test_hand_outside_rim_does_not_block_release(monkeypatch):
    p = make_pipeline(monkeypatch)
    leg = (600, 640, 720, 715)                      # 籃框外、緊貼商品下緣（旁觀者的腿）
    run(p, 5, [(1, "milk", OUT)], [hand_on(OUT)])
    run(p, 5, [(1, "milk", NEAR)], [hand_on(NEAR)])
    run(p, 40, [(1, "milk", NEAR)], [leg])
    assert sent(p) == ["milk"]


def test_hand_outside_rim_would_block_without_filter(monkeypatch):
    """前提檢查：不過濾的話，那隻腿真的會被當成碰到商品。"""
    g = fsm.Geometry(ROI, PARAMS, W, H)
    m = fsm.box_mask(NEAR, H, W)
    leg = fsm.box_mask((600, 640, 720, 715), H, W)
    assert g.observe(m, [leg], NEAR).contact >= PARAMS.contact_min
    assert g.hands_in_rim([leg]) == []


def test_no_hand_ever_detected_static_on_floor_is_added(monkeypatch):
    p = make_pipeline(monkeypatch)
    run(p, 5, [(1, "milk", OUT)])
    run(p, 40, [(1, "milk", FLOOR_A)])
    assert sent(p) == ["milk"]


def test_near_side_of_floor_is_added(monkeypatch):
    p = make_pipeline(monkeypatch)
    bring_in(p, 1, "milk", NEAR)
    assert p._tracks[1].zone is Zone.HELD
    run(p, 30, [(1, "milk", NEAR)])
    assert sent(p) == ["milk"]


def test_tall_bottle_is_added(monkeypatch):
    p = make_pipeline(monkeypatch)
    bring_in(p, 1, "milk", FLOOR_C)
    run(p, 30, [(1, "milk", FLOOR_C)])
    assert sent(p) == ["milk"]


def test_heavily_occluded_samples_are_rejected(monkeypatch):
    samples = []
    rec = FakeRecorder()
    rec.sample = lambda **row: samples.append(row)
    p = make_pipeline(monkeypatch, recorder=rec)
    run(p, 5, [(1, "milk", OUT)])
    run(p, 20, [(1, "milk", FLOOR_A)], [FLOOR_A])   # 手整個蓋住商品
    reasons = {s["reject_reason"] for s in samples if s["zone"] == "HELD"}
    assert reasons == {"hand_occluded"}
    assert all(s["occlusion"] is not None for s in samples)
    assert sent(p) == []


def test_measurement_fields(monkeypatch):
    samples = []
    rec = FakeRecorder()
    rec.sample = lambda **row: samples.append(row)
    p = make_pipeline(monkeypatch, recorder=rec)
    bring_in(p, 1, "milk", FLOOR_A)
    run(p, 30, [(1, "milk", FLOOR_A)])
    assert {s["zone"] for s in samples} >= {"OUTSIDE", "HELD"}
    assert any(s["hand_contact"] and s["hand_contact"] > 0 for s in samples)
    [row] = rec.emits
    assert row["zone"] == "PLACED"
    assert row["wait_place_ms"] is not None and row["wait_place_ms"] > 0
    # bring_in 拿著 25 幀（第 9 幀左右有定論），放手後要 release_frames 幀才放下
    assert row["wait_place_frames"] >= PARAMS.release_frames
    assert row["entered_via_rim"] == 1


def test_main_fields_exist_in_recorder():
    from instrumentation import Recorder
    assert {"zone", "hand_contact", "occlusion"} <= set(Recorder.SAMPLE_FIELDS)
    assert {"zone", "wait_place_ms", "wait_place_frames", "entered_via_rim"} <= set(Recorder.EMIT_FIELDS)


# ── 關閉時和現在完全一樣 ──────────────────────────────────────────────────────

@pytest.mark.parametrize("kw", [dict(enabled=False), dict(class_split=False),
                                dict(roi=BasketROI.from_dict(None))])
def test_disabled_emits_while_still_in_hand(monkeypatch, kw):
    p = make_pipeline(monkeypatch, **kw)
    assert p.placement is None
    bring_in(p, 1, "milk", FLOOR_A)
    assert sent(p) == ["milk"], "關閉時投票有定論就送出"
    assert p._tracks[1].zone is Zone.OUTSIDE and not p._tracks[1].place.observed


def test_disabled_does_not_reject_occluded_samples(monkeypatch):
    samples = []
    rec = FakeRecorder()
    rec.sample = lambda **row: samples.append(row)
    p = make_pipeline(monkeypatch, enabled=False, recorder=rec)
    run(p, 20, [(1, "milk", FLOOR_A)], [FLOOR_A])
    assert all(s["reject_reason"] != "hand_occluded" for s in samples)
    assert all(s["zone"] == "" for s in samples)


def test_disabled_prints_reason(monkeypatch, capsys):
    make_pipeline(monkeypatch, roi=BasketROI.from_dict(None))
    assert "basket_roi" in capsys.readouterr().out


def test_manifest_block():
    block = fsm.manifest_block(PARAMS, True, "開啟", ROI, "config.yaml")
    assert block["active"] is True and block["floor_inside_min_used"] is False
    assert block["basket_roi"]["rim"][0] == [0.3125, 0.28333]
    json.dumps(block)
