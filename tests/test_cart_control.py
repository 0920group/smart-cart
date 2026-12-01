"""結帳管線的控制流程：送出、去重、ID 交換、重送佇列、特徵庫檢查。

不載入 YOLO 與 DINOv2。偵測結果由腳本逐幀指定，商品以純色方塊表示，假的
嵌入器把裁切的平均顏色當特徵——同色就是同一件商品的外觀，顏色差得遠就是
不同物體。這樣測的是 main.py 的決策本身，不受模型準確率影響。
"""

from types import SimpleNamespace

import numpy as np
import pytest
import supervision as sv

import main
from main import LibraryMismatch, SmartCartPipeline, check_library

H, W = 720, 1280

# RGB。milk 與 juice 夠像（內積 0.92），交替出現不會觸發 ID 交換偵測；
# water 與兩者都差很遠，換成它就是另一件商品。
GALLERY = {
    "milk":  np.array([1.0, 0.4, 0.0]),
    "juice": np.array([1.0, 0.0, 0.4]),
    "water": np.array([0.0, 0.0, 1.0]),
}
GALLERY = {k: v / np.linalg.norm(v) for k, v in GALLERY.items()}
PRODUCT_MAP = {k: {"db_key": k, "display": k} for k in GALLERY}


class FakeEmbedder:
    def extract(self, crop):
        v = np.asarray(crop, dtype=np.float64).reshape(-1, 3).mean(axis=0)
        return (v / np.linalg.norm(v)).astype(np.float32)


class FakeLibrary:
    def __init__(self):
        self.embedder = FakeEmbedder()

    def search_by_embedding(self, emb, top_k=10):
        scored = [(label, "", float(emb @ v)) for label, v in GALLERY.items()]
        return sorted(scored, key=lambda r: r[2], reverse=True)[:top_k]


class ScriptedTracker:
    def __init__(self):
        self.next = None

    def update(self, _):
        return self.next

    def reset(self):
        pass


class FakeSio:
    """sent 只收加入購物車的訊號；提示等其他事件記在 events（起視覺端會送別的事件）。"""

    def __init__(self, connected=True):
        self.connected = connected
        self.sent = []
        self.events = []

    def emit(self, event, payload):
        self.events.append((event, payload))
        if event == "ai_detected_product":
            self.sent.append(payload)


def make_pipeline(**overrides):
    params = dict(sio=FakeSio(), dedup_window=20.0, min_samples_to_emit=5,
                  max_samples=15, resample_every=3)
    params.update(overrides)
    p = SmartCartPipeline.__new__(SmartCartPipeline)
    p._setup_state(**params)
    p.yolo = lambda frame, **kw: [None]
    p.tracker = ScriptedTracker()
    p.feature_lib = FakeLibrary()
    passthrough = SimpleNamespace(annotate=lambda img, det, **kw: img)
    p.box_annotator = p.label_annotator = p.mask_annotator = passthrough
    return p


@pytest.fixture(autouse=True)
def product_map(monkeypatch):
    monkeypatch.setattr(main, "PRODUCT_MAP", PRODUCT_MAP)


def slot(n):
    """第 n 個擺放位置的框，彼此不重疊，也離畫面邊緣夠遠。"""
    x = 100 + n * 250
    return (x, 200, x + 200, 400)


def step(p, objects):
    """
    跑一幀。objects 是 [(tracker_id, 商品名, 位置編號), ...]。

    畫面用 BGR 畫，管線裁切時轉成 RGB，所以假嵌入器看到的正是 GALLERY 的顏色。
    """
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    boxes, ids = [], []
    for tid, product, n in objects:
        x1, y1, x2, y2 = slot(n)
        rgb = (GALLERY[product] * 255).astype(np.uint8)
        frame[y1:y2, x1:x2] = rgb[::-1]
        boxes.append(slot(n))
        ids.append(tid)
    if objects:
        p.tracker.next = sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32),
            confidence=np.full(len(ids), 0.9, dtype=np.float32),
            tracker_id=np.array(ids),
        )
    else:
        p.tracker.next = sv.Detections.empty()
    p.process_frame(frame)


def run(p, frames, objects):
    for _ in range(frames):
        step(p, objects)


def sent_names(p):
    return [m["name"] for m in p.sio.sent]


# ── 1. 同一件商品快速換 ID ────────────────────────────────────────────────────

def test_same_item_reidentified_within_forget_window_is_charged_once():
    """舊 ID 還沒被淘汰（< 90 幀）時換了新 ID，以前會被當成兩件收兩次錢。"""
    p = make_pipeline()
    run(p, 20, [(1, "milk", 0)])
    assert sent_names(p) == ["milk"]

    run(p, 5, [])                         # 被手擋住幾幀
    run(p, 20, [(2, "milk", 1)])          # 換了位置，ByteTrack 發新 ID

    assert 1 in p._tracks, "前提：舊 ID 仍在記憶中，未滿 90 幀"
    assert sent_names(p) == ["milk"]
    assert p._tracks[2].suppressed_by is not None


def test_two_identical_items_seen_together_are_both_charged():
    p = make_pipeline()
    run(p, 20, [(1, "milk", 0), (2, "milk", 1)])
    assert sent_names(p) == ["milk", "milk"]


def test_identical_item_judged_duplicate_is_released_once_both_are_seen():
    """第二瓶在第一瓶被擋住時放進來而被去重；第一瓶再露臉，證明是兩件。"""
    p = make_pipeline()
    run(p, 20, [(1, "milk", 0)])
    run(p, 5, [])
    run(p, 20, [(2, "milk", 1)])
    assert sent_names(p) == ["milk"]

    step(p, [(1, "milk", 0), (2, "milk", 1)])
    assert sent_names(p) == ["milk", "milk"]
    assert p.control_events["dedup_reverted"] == 1

    run(p, 10, [(1, "milk", 0), (2, "milk", 1)])
    assert sent_names(p) == ["milk", "milk"], "補送只能發生一次"


def test_forgotten_track_still_counts_as_not_seen_together():
    """舊 ID 被淘汰之後重新出現的同一件商品，仍然要擋下來。"""
    p = make_pipeline(forget_after_frames=10)
    run(p, 20, [(1, "milk", 0)])
    run(p, 15, [])
    assert 1 not in p._tracks
    run(p, 20, [(2, "milk", 1)])
    assert sent_names(p) == ["milk"]


# ── 2. 重送佇列 ───────────────────────────────────────────────────────────────

def _payload(age, name="milk"):
    return {"name": name, "display_name": name, "confidence": "90%",
            "emit_ts": main.now_ts() - age}


def test_queued_signal_older_than_max_age_is_dropped_not_sent():
    """沒人登入時偵測到的商品，不可以在下一位顧客登入時寫進他的購物車。"""
    p = make_pipeline(retry_max_age=30.0)
    p.requeue(_payload(age=31.0, name="old"))
    p.requeue(_payload(age=1.0, name="fresh"))

    p.flush_pending()

    assert sent_names(p) == ["fresh"]
    assert p.control_events["retry_expired"] == 1
    assert len(p._pending) == 0


def test_queue_expires_even_while_disconnected():
    p = make_pipeline(sio=FakeSio(connected=False), retry_max_age=30.0)
    p.requeue(_payload(age=40.0))
    p.flush_pending()
    assert len(p._pending) == 0


def test_retry_max_age_zero_keeps_old_behaviour():
    p = make_pipeline(retry_max_age=0.0)
    p.requeue(_payload(age=3600.0))
    p.flush_pending()
    assert sent_names(p) == ["milk"]


def test_reset_does_not_drop_queued_signals():
    p = make_pipeline(sio=FakeSio(connected=False))
    p.requeue(_payload(age=1.0))
    p.reset = SmartCartPipeline.reset.__get__(p)
    p.reset()
    assert len(p._pending) == 1


# ── 3. 送出之後的 ID 交換、平手 ───────────────────────────────────────────────

def test_track_swapped_to_another_item_after_emit_gets_the_new_item_charged():
    """送出後 ByteTrack 把 ID 換到另一件商品上，以前那件新商品永遠不會被收錢。"""
    p = make_pipeline(verify_every=10)
    run(p, 20, [(1, "milk", 0)])
    assert sent_names(p) == ["milk"]

    run(p, 40, [(1, "water", 0)])

    assert sent_names(p) == ["milk", "water"]
    assert p.control_events["swap_after_settle"] == 1


def test_settled_track_with_unchanged_appearance_is_not_reset():
    p = make_pipeline(verify_every=10)
    run(p, 80, [(1, "milk", 0)])
    assert sent_names(p) == ["milk"]
    assert p.control_events["swap_after_settle"] == 0


def test_verification_runs_at_most_once_per_frame():
    p = make_pipeline(verify_every=10)
    run(p, 20, [(1, "milk", 0), (2, "water", 1), (3, "juice", 2)])
    calls = []
    real = p.feature_lib.embedder.extract
    p.feature_lib.embedder.extract = lambda crop: calls.append(1) or real(crop)
    for _ in range(30):
        before = len(calls)
        step(p, [(1, "milk", 0), (2, "water", 1), (3, "juice", 2)])
        assert len(calls) - before <= 1


def _vote(p, tid, labels, attempts=None):
    state = p._tracks.setdefault(tid, main._TrackState())
    for label in labels:
        p.temporal_filter.update(tid, label)
        state.round_votes[label] += 1
    state.samples = len(labels)
    state.attempts = len(labels) if attempts is None else attempts
    return state


def test_tied_vote_does_not_emit():
    """平手時多數決會挑先出現的標籤，等於由入鏡順序決定收哪件的錢。"""
    p = make_pipeline(min_samples_to_emit=4)
    state = _vote(p, 1, ["milk", "juice", "milk", "juice"])
    assert p._emit_decision(1, state) is None


def test_strict_majority_emits():
    p = make_pipeline(min_samples_to_emit=4)
    state = _vote(p, 1, ["milk", "juice", "milk", "milk"])
    assert p._emit_decision(1, state) == "milk"


# ── 4. 開放集：零星越過門檻的票 ───────────────────────────────────────────────

def test_label_with_minority_of_attempts_is_not_emitted():
    """15 次嘗試裡只有 5 次越過門檻：比較像長得有點像的庫外物品。"""
    p = make_pipeline(min_vote_share=0.5)
    state = _vote(p, 1, ["milk"] * 5, attempts=15)
    assert p._emit_decision(1, state) is None


def test_vote_share_counts_votes_that_left_the_window():
    """投票窗只有 10 格，比例要用整輪的累計票數算，不能被窗長截斷。"""
    p = make_pipeline(min_vote_share=0.5)
    state = _vote(p, 1, ["milk"] * 12, attempts=15)
    assert len(p.temporal_filter._history[1]) == 10
    assert p._emit_decision(1, state) == "milk"


def test_vote_share_zero_disables_gate():
    p = make_pipeline(min_vote_share=0.0)
    state = _vote(p, 1, ["milk"] * 5, attempts=15)
    assert p._emit_decision(1, state) == "milk"


# ── 5. 不留紀錄的放棄 ─────────────────────────────────────────────────────────

class FakeRecorder:
    def __init__(self):
        self.emits, self.manifest, self.prompts = [], {}, []

    def emit(self, **row):
        self.emits.append(row)

    def prompt(self, **row):
        self.prompts.append(row)

    def sample(self, **row):
        pass

    def frame(self, **row):
        pass

    def update_manifest(self, **extra):
        self.manifest.update(extra)


def test_track_that_never_reaches_consensus_leaves_a_record():
    rec = FakeRecorder()
    p = make_pipeline(recorder=rec, max_samples=6)
    # 分數全部打對折，落在門檻以下，每次都棄權
    real_search = p.feature_lib.search_by_embedding
    p.feature_lib.search_by_embedding = lambda emb, top_k=10: [
        (lbl, "", s * 0.5) for lbl, _, s in real_search(emb, top_k)]
    run(p, 30, [(1, "milk", 0)])

    assert sent_names(p) == []
    assert p._tracks[1].gave_up
    reasons = [e["suppress_reason"] for e in rec.emits]
    assert reasons == ["gave_up"]
    assert rec.manifest["control_events"]["gave_up"] == 1


def test_unmapped_label_leaves_a_record(monkeypatch):
    rec = FakeRecorder()
    monkeypatch.setattr(main, "PRODUCT_MAP", {"water": PRODUCT_MAP["water"]})
    p = make_pipeline(recorder=rec)
    run(p, 20, [(1, "milk", 0)])

    assert sent_names(p) == []
    assert [e["suppress_reason"] for e in rec.emits] == ["unmapped_label"]


# ── 6. 特徵庫與系統不一致 ─────────────────────────────────────────────────────

def _products(tmp_path, counts):
    for label, n in counts.items():
        d = tmp_path / label
        d.mkdir()
        for i in range(n):
            (d / f"{i}.jpg").write_bytes(b"")
    return tmp_path


def _lib(labels, sha="unset", onnx_path=None):
    lib = SimpleNamespace(labels=labels, embedder=SimpleNamespace(onnx_path=onnx_path))
    if sha != "unset":
        lib.saved_onnx_sha256 = sha
    return lib


def test_library_matching_products_passes(tmp_path):
    root = _products(tmp_path, {"milk": 2, "water": 1})
    check_library(_lib(["milk", "milk", "water"]), root, PRODUCT_MAP)


def test_new_product_folder_without_rebuild_fails(tmp_path):
    root = _products(tmp_path, {"milk": 2, "water": 1})
    with pytest.raises(LibraryMismatch, match="water"):
        check_library(_lib(["milk", "milk"]), root, PRODUCT_MAP)


def test_added_photos_without_rebuild_fails(tmp_path):
    root = _products(tmp_path, {"milk": 3})
    with pytest.raises(LibraryMismatch, match="照片 3 張"):
        check_library(_lib(["milk", "milk"]), root, PRODUCT_MAP)


def test_label_missing_from_product_map_fails(tmp_path):
    root = _products(tmp_path, {"milk": 1, "tea": 1})
    with pytest.raises(LibraryMismatch, match="PRODUCT_MAP"):
        check_library(_lib(["milk", "tea"]), root, PRODUCT_MAP)


def test_library_built_with_another_model_fails(tmp_path):
    root = _products(tmp_path, {"milk": 1})
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"new model")
    with pytest.raises(LibraryMismatch, match="ONNX"):
        check_library(_lib(["milk"], sha="0" * 64, onnx_path=onnx), root, PRODUCT_MAP)


def test_library_with_matching_model_fingerprint_passes(tmp_path):
    root = _products(tmp_path, {"milk": 1})
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"model")
    (tmp_path / "m.onnx.data").write_bytes(b"weights")
    sha = main.onnx_fingerprint(onnx)
    check_library(_lib(["milk"], sha=sha, onnx_path=onnx), root, PRODUCT_MAP)


def test_fingerprint_covers_external_weights(tmp_path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"graph")
    data = tmp_path / "m.onnx.data"
    data.write_bytes(b"weights v1")
    before = main.onnx_fingerprint(onnx)
    data.write_bytes(b"weights v2")
    assert main.onnx_fingerprint(onnx) != before


def test_old_library_without_fingerprint_only_warns(tmp_path, capsys):
    root = _products(tmp_path, {"milk": 1})
    check_library(_lib(["milk"], sha=None), root, PRODUCT_MAP)
    assert "舊版存檔" in capsys.readouterr().out


def test_live_thresholds_come_from_recognition_config():
    cfg = main._RECOG_CFG
    assert main.SIMILARITY_THRESHOLD == cfg.retrieval.threshold
    assert main.MARGIN_THRESHOLD == cfg.retrieval.margin
    assert main.MIN_CROP_PX == cfg.detect.min_crop_px
    assert main.EDGE_MARGIN_PX == cfg.detect.edge_margin_px
    assert main.MIN_DET_CONFIDENCE == cfg.detect.min_det_confidence
    assert main.MIN_SHARPNESS == cfg.detect.min_sharpness
    assert main.CROP_PADDING == cfg.detect.crop_padding


# ── 7. 相機卡住 ───────────────────────────────────────────────────────────────

def test_yolo_is_called_with_class_agnostic_nms():
    p = make_pipeline()
    calls = []
    p.yolo = lambda frame, **kw: calls.append(kw) or [None]
    step(p, [(1, "milk", 0)])
    assert calls[0].get("agnostic_nms") is True


def test_repeated_camera_frame_is_not_processed_twice(monkeypatch):
    """卡住的相機會一直交出同一幀；每幀都送進管線就等於同一張畫面投很多票。"""
    p = make_pipeline()
    processed = []
    p.process_frame = lambda frame, capture_ts=None: processed.append(capture_ts) or frame

    frame = np.zeros((H, W, 3), dtype=np.uint8)
    t0 = main.now_ts()
    reads = iter([(True, frame, t0), (True, frame, t0), (True, frame, t0),
                  (True, frame, t0 + 0.033), (False, None, t0 + 0.033)])

    class FakeCam:
        is_camera = True
        capture_ts = t0

        def __init__(self, *a, **kw):
            pass

        def read_with_ts(self):
            return next(reads)

        def get(self, prop):
            return 0

        def release(self):
            pass

    monkeypatch.setattr(main, "ThreadedCamera", FakeCam)
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    main.run(source=0, pipeline=p, show=False)

    assert processed == [t0, t0 + 0.033]


def test_camera_stall_is_reported(monkeypatch):
    p = make_pipeline()
    p.process_frame = lambda frame, capture_ts=None: frame
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    stale = main.now_ts() - 10.0
    reads = iter([(True, frame, stale), (True, frame, stale), (False, None, stale)])

    class FakeCam:
        is_camera = True

        def __init__(self, *a, **kw):
            pass

        def read_with_ts(self):
            return next(reads)

        def get(self, prop):
            return 0

        def release(self):
            pass

    monkeypatch.setattr(main, "ThreadedCamera", FakeCam)
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    main.run(source=0, pipeline=p, show=False)

    assert p.control_events["camera_stall"] == 1


# ── 偵測依類別分流────────────────────────────────────────────

from bytetrack_module import ByteTrackModule  # noqa: E402
from recognition.classes import ClassSplitError, resolve_class_split  # noqa: E402

TWO_CLASS = {0: "hand", 1: "product"}
# 退路版本 best.pt 的類別是商品名稱，沒有 hand／product
THIRTY_TWO_CLASS = {i: f"item{i}" for i in range(30)} | {30: "milk", 31: "rice milk"}


class ScriptedYolo:
    """逐幀回傳指定的偵測結果，並記下每次呼叫的 agnostic_nms。"""

    def __init__(self):
        self.next = sv.Detections.empty()
        self.agnostic = []

    def __call__(self, frame, **kw):
        self.agnostic.append(kw.get("agnostic_nms"))
        return [self.next]


def make_split_pipeline(monkeypatch, names, enabled):
    """用真的 ByteTrack，確認手在分流後根本不會進到追蹤器。"""
    p = make_pipeline()
    p.class_split = resolve_class_split(names, enabled)
    p.yolo = ScriptedYolo()
    p.tracker = ByteTrackModule(track_activation_threshold=0.50, lost_track_buffer=90,
                                minimum_matching_threshold=0.8, frame_rate=30,
                                minimum_consecutive_frames=3)
    # 腳本給的已經是 Detections，跳過 ultralytics 結果的轉換
    monkeypatch.setattr(sv.Detections, "from_ultralytics", staticmethod(lambda r: r))
    return p


def split_step(p, objects):
    """objects 是 [(類別編號, 商品顏色, 位置編號), ...]，tracker ID 交給 ByteTrack。"""
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    boxes, classes = [], []
    for cls, product, n in objects:
        x1, y1, x2, y2 = slot(n)
        frame[y1:y2, x1:x2] = (GALLERY[product] * 255).astype(np.uint8)[::-1]
        boxes.append(slot(n))
        classes.append(cls)
    p.yolo.next = (sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                                 confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                                 class_id=np.array(classes))
                   if objects else sv.Detections.empty())
    p.process_frame(frame)


def test_class_ids_are_looked_up_by_name_not_position():
    """上一版資料集換過類別順序，寫死 0／1 就會把手當商品。"""
    a = resolve_class_split({0: "hand", 1: "product"}, True)
    b = resolve_class_split({0: "product", 1: "hand"}, True)
    assert (a.hand_id, a.product_id) == (0, 1)
    assert (b.hand_id, b.product_id) == (1, 0)
    assert a.agnostic_nms is False


def test_split_enabled_without_hand_or_product_fails_loudly():
    with pytest.raises(ClassSplitError, match="hand"):
        resolve_class_split(THIRTY_TWO_CLASS, True)
    with pytest.raises(ClassSplitError, match="product"):
        resolve_class_split({0: "hand", 1: "box"}, True)


def test_split_disabled_accepts_32_class_weights_and_keeps_agnostic_nms():
    """關閉時不看類別名稱：退路版本的 32 類 best.pt 必須照常啟動。"""
    split = resolve_class_split(THIRTY_TWO_CLASS, False)
    assert split.enabled is False
    assert split.agnostic_nms is main.YOLO_AGNOSTIC_NMS is True


def test_hand_is_never_tracked_or_charged(monkeypatch):
    p = make_split_pipeline(monkeypatch, TWO_CLASS, True)
    # 手的顏色用 water：要是被追蹤、送去辨識，就會被加成 water
    for _ in range(40):
        split_step(p, [(1, "milk", 0), (0, "water", 1)])

    assert sent_names(p) == ["milk"]
    assert len(p._tracks) == 1, "只有商品會有軌跡"
    assert len(p.frame_hands) == 1
    assert p.frame_hands.xyxy[0].tolist() == list(slot(1))
    assert set(p.yolo.agnostic) == {False}, "分流時 NMS 要分類別"


def test_hand_alone_produces_nothing(monkeypatch):
    p = make_split_pipeline(monkeypatch, TWO_CLASS, True)
    for _ in range(40):
        split_step(p, [(0, "water", 1)])
    assert sent_names(p) == []
    assert p._tracks == {}
    assert len(p.frame_hands) == 1


def test_frame_hands_are_cleared_when_hand_leaves(monkeypatch):
    p = make_split_pipeline(monkeypatch, TWO_CLASS, True)
    split_step(p, [(0, "water", 1)])
    assert len(p.frame_hands) == 1
    split_step(p, [])
    assert len(p.frame_hands) == 0


def test_split_disabled_tracks_every_class_like_before(monkeypatch):
    """關閉分流、用 32 類的類別編號：每個框都進追蹤，NMS 不分類別，和分流前一樣。"""
    p = make_split_pipeline(monkeypatch, THIRTY_TWO_CLASS, False)
    for _ in range(40):
        split_step(p, [(30, "milk", 0), (31, "water", 1)])
    assert sorted(sent_names(p)) == ["milk", "water"]
    assert len(p.frame_hands) == 0
    assert set(p.yolo.agnostic) == {True}


def test_class_split_env_override(monkeypatch):
    from recognition.config import Config

    assert Config.load().detect.class_split is True, "config.yaml 預設開啟"
    monkeypatch.setenv("RECOG_CLASS_SPLIT", "0")
    assert Config.load().detect.class_split is False
    monkeypatch.setenv("RECOG_CLASS_SPLIT", "1")
    assert Config.load().detect.class_split is True


def test_init_keeps_class_split_after_setup_state(monkeypatch):
    """__init__ 要真的開啟分流。_setup_state 會把分流重設成關閉，順序錯了開關就失效
    。"""

    class FakeYolo:
        names = TWO_CLASS

        def __init__(self, weights, task=None):
            pass

    monkeypatch.setattr(main, "YOLO", FakeYolo)
    monkeypatch.setattr(main, "_ensure_model_dirs", lambda: None)
    monkeypatch.setattr(main, "resolve_artifact_path", lambda path, kind: path)
    monkeypatch.setattr(main, "check_library", lambda lib, root: None)
    monkeypatch.setattr(SmartCartPipeline, "_load_or_build_library",
                        lambda self, *a: FakeLibrary())

    on = SmartCartPipeline(sio=FakeSio(), class_split=True)
    assert on.class_split.enabled is True
    assert (on.class_split.hand_id, on.class_split.product_id) == (0, 1)
    off = SmartCartPipeline(sio=FakeSio(), class_split=False)
    assert off.class_split.enabled is False


# ── 定論後的外觀確認要用 mask，和取樣時相同 ───────────────────────────────

BASKET_RGB = np.array([0.0, 0.0, 0.35])     # 籃子背景：偏藍、暗，和三種商品都不像


def step_masked(p, objects):
    """
    同 step()，但模擬 seg 權重：商品只占框的中間，框裡其他地方是籃子背景，
    tracked.mask 只蓋住商品本體。取樣時 mask 以外填白；確認時若不帶 mask，
    裁切會混進籃子背景，樣子和定論時不同。
    """
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:] = (BASKET_RGB * 255).astype(np.uint8)[::-1]
    boxes, ids, masks = [], [], []
    for tid, product, n in objects:
        x1, y1, x2, y2 = slot(n)
        m = np.zeros((H, W), dtype=bool)
        m[y1 + 40:y2 - 40, x1 + 40:x2 - 40] = True
        rgb = (GALLERY[product] * 255).astype(np.uint8)
        frame[m] = rgb[::-1]
        boxes.append(slot(n))
        ids.append(tid)
        masks.append(m)
    p.tracker.next = sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        confidence=np.full(len(ids), 0.9, dtype=np.float32),
        tracker_id=np.array(ids),
        mask=np.array(masks),
    )
    p.process_frame(frame)


def test_verification_crops_with_mask_like_sampling():
    """main.py:1164 以前傳 None：取樣用 mask，確認不用，兩邊裁切不一樣。"""
    p = make_pipeline(verify_every=10)
    seen = []
    real = p._crop_object
    p._crop_object = lambda frame, bbox, mask, padding=0.0: (
        seen.append(mask is not None) or real(frame, bbox, mask, padding))
    for _ in range(80):
        step_masked(p, [(1, "milk", 0)])
    assert sent_names(p) == ["milk"]
    assert p.control_events["swap_after_settle"] == 0
    assert seen and all(seen), "有 mask 時，取樣和確認都要帶 mask"
    # 參考向量要維持白底的樣子。以前確認時的無 mask 向量在「外觀低於門檻、但
    # 檢索仍是同一標籤」時會經由 _set_reference 寫進參考與去重紀錄（這個模擬裡
    # 外觀沒有低於門檻，所以這一行在舊程式上也成立，留作防護）
    white = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    ref = p._tracks[1].best_emb
    assert float(ref @ white) > float(ref @ (BASKET_RGB / np.linalg.norm(BASKET_RGB)))


def test_verification_without_mask_still_works_for_bbox_weights():
    """32 類 best.pt 沒有 mask：確認照舊用框裁切。"""
    p = make_pipeline(verify_every=10)
    run(p, 80, [(1, "milk", 0)])
    assert sent_names(p) == ["milk"]
    assert p.control_events["swap_after_settle"] == 0
