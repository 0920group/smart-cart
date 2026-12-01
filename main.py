"""
Smart Cart AI 視覺端
YOLOv8 + ByteTrack + DINOv2/FAISS + Socket.IO

啟動方式：
    python main.py                       # 使用攝影機 0
    python main.py --source 1            # 使用攝影機 1
    python main.py --build-library       # 重建 features.pkl 後執行
    python main.py --server http://192.168.1.10:5000  # 連線至指定伺服器

首次執行時會自動：
    1. 將 best.pt 複製到 models/pt/best.pt
    2. 下載並匯出 DINOv2 ONNX 模型（約 550MB，需要網路）
    3. 從 products/ 建立 features.pkl（需要先執行過 --build-library 或檔案已存在）
"""

import os
import sys
import csv
import json
import shutil
import time
import cv2
import numpy as np
import threading
from dataclasses import dataclass, field
from pathlib import Path
from collections import deque, Counter
from typing import Deque, Dict, List, Optional, Tuple

import socketio as sio_lib

from preview import FrameBroadcaster, start_mjpeg_server
from instrumentation import (
    Recorder, TrialBook, build_manifest, new_event_id, now_ns, now_ts,
    warn_if_cpu_only, describe_session, warn_if_session_is_cpu,
)

from bytetrack_module import ByteTrackModule
from id_tracker import IDTracker
from dino_faiss_search import FeatureLibrary, onnx_fingerprint
from dino_onnx_utils import ONNX_DIR, ensure_onnx_model, resolve_artifact_path
from recognition.config import Config as RecognitionConfig, Placement
from recognition.crops import CropSettings, crop_object, is_blurry, reject_reason
from recognition.classes import DISABLED as CLASS_SPLIT_DISABLED, resolve_class_split, split_detections
from recognition.yolo_task import yolo_task
from recognition import placement_fsm
from recognition.placement import hand_contact
from recognition.visible_count import (CartLedger, VisibleStreak, count_objects,
                                       gate_holds, should_release)
from recognition.placement_fsm import PlacementState, Zone
from recognition.pair_color import decide, warm_fraction
from ultralytics import YOLO
import supervision as sv
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# 設定
# ─────────────────────────────────────────────────────────────────────────────

SERVER_URL           = os.environ.get("SMART_CART_SERVER", "http://127.0.0.1:5000")
YOLO_WEIGHTS         = "best.pt"
FEATURES_PKL         = "features.pkl"
# 門檻與裁切品質閘從 config.yaml 讀，評估工具和現場程式共用同一份設定，
# 不會出現改了一邊、另一邊沒跟上的情況。命令列參數仍可覆寫。
_RECOG_CFG = RecognitionConfig.load()

# 主幹 ONNX 也從 config.yaml 讀（backbone.onnx，RECOG_ONNX 可覆寫；--onnx 仍可覆寫）。
# 寫死檔名的話，換模型時只改 config.yaml 會讓評估和現場用到不同的模型。相對路徑以 cwd 為準。
ONNX_PATH            = str(_RECOG_CFG.backbone.onnx)
EMBED_HEAD_VERSION   = _RECOG_CFG.embed_head_version

SIMILARITY_THRESHOLD = _RECOG_CFG.retrieval.threshold
TEMPORAL_WINDOW      = 10
FORGET_AFTER_FRAMES  = 90
PRODUCT_ROOT         = "products"

# 同一個追蹤 ID 會被反覆取樣，多數決才有東西可投。只取樣一次的話，
# 投票在數學上不可能改變結果，而且決策會落在物件剛入鏡、畫面最差的那一幀。
RESAMPLE_EVERY       = 3    # 每隔幾幀對同一 ID 重跑一次 DINOv2
MIN_SAMPLES_TO_EMIT  = 5    # 至少累積幾次「有效觀測」才允許送出
MAX_SAMPLES          = 15   # 嘗試次數上限（含棄權），防止模稜兩可的物件無限重試

# 送出時，得票最多的標籤占「所有嘗試」的比例下限（開放集拒絕）。
#
# 相似度門檻單獨擋不住「長得像庫內商品的非商品」：錯誤答案的單幀分數可高達
# 0.92（見下方 margin 的註解）。但真正的庫內商品在多數視角都會投給同一個標籤，
# 庫外物品則多半只有少數幾個視角剛好越過門檻，其餘棄權或散到別的標籤。
# 0.5 = 過半數的觀測同意同一個商品才送出。5 票時要在 10 次嘗試內湊到。
#
# 這是未經實地量測校正的保守預設值。samples.csv 留有每一次觀測、emits.csv 留有
# 票數與嘗試次數，所以不必重跑實機就能離線重算不同比例下的結果。
MIN_VOTE_SHARE       = 0.5

# 送出之後仍以低頻率確認這條軌跡上的還是同一件商品。ByteTrack 沒有外觀模型，
# 軌跡在送出後換到另一件商品上時，舊做法因為「已送出就不再取樣」而永遠看不到，
# 新商品就漏收了。每幀最多做一次確認，把額外的推論攤平，不會在單幀堆積延遲。
VERIFY_EVERY         = 45   # 幀；約 1.5 秒確認一次

# margin = 冠軍領先「最佳異類」多少。單幀決策時它比絕對相似度可靠得多
# （實測正確答案低至 0.45、錯誤答案高達 0.92，兩個分佈重疊），但一旦有了
# 多幀投票，兩者功能重疊：投票已經濾掉大部分誤判，margin 再擋掉有效觀測只會
# 讓票數變少、多數決更不穩。實測 0.03 讓正確率從 96.6% 掉到 84.0%，0.02 甚至
# 讓誤判上升。故預設關閉。
#
# 保留這個參數是因為量測用的 test/ 是不同來源的網路圖，彼此差異大於真實影片的
# 連續幀，因此高估了投票的效益。真實影片若連續多幀都是同一個模糊視角，投票幫
# 不上忙，margin 可能重新有價值——拿到真實影片後值得用 --margin 重測。
MARGIN_THRESHOLD     = _RECOG_CFG.retrieval.margin     # config.yaml 目前為 0.0

# 每類有 12+ 張庫圖，取太少會整批被同一商品佔滿而找不到異類 rival，
# 導致 margin 被高估。199 個向量的暴力檢索是微秒等級，取大一點沒有成本。
# 刻意不跟 config.yaml 的 retrieval.top_k（20）共用：那個值是評估 mAP@20 的
# 檢索深度，這裡只是找 rival 用的，兩者用途不同。
SEARCH_TOP_K         = 10

# 同一件商品被遮住超過 lost_track_buffer（90 幀 ≈ 3 秒）再露出來，ByteTrack 會
# 發新的 tracker ID，於是又送出一次 —— 顧客被同一瓶飲料收兩次錢。推車裡商品互
# 相遮擋、顧客翻找，遮住三秒是常態，所以不能只靠 tracker ID 去重。
#
# 改以特徵比對：送出時記下該物件的 embedding，之後若有同標籤且極相似的物件要
# 送出，視為同一件而抑制。門檻訂得高（0.97）是因為「兩件相同商品」的相似度也
# 很高，訂太低會把顧客真的買兩件誤判成一件。這個取捨需要真實影片才調得準。
#
# 「是不是同一件」的判斷先看兩條軌跡有沒有同時出現過：同一幀裡都看得到，就必然
# 是兩件，不論多像。原本用「舊軌跡是否還在記憶中」代替，但舊軌跡要消失 90 幀才
# 被清掉，於是 3 秒內就換了 ID 的同一件商品反而被當成兩件，收兩次錢。
DEDUP_WINDOW_SEC     = 20.0
DEDUP_SIMILARITY     = 0.97

# 裁切品質把關。DINOv2 一律縮放到 224x224，一個 30px 寬的裁切等於放大 7 倍——
# 純內插、沒有增加任何資訊，卻和清晰正面照擁有相同的投票權。品質檢查在推論
# 之前做（只是幾個數值比較），不合格就不耗費 GPU、也不消耗取樣預算。
# 數值與理由見 config.yaml 的 detect 區塊。
MIN_CROP_PX          = _RECOG_CFG.detect.min_crop_px          # 裁切短邊下限（像素）
EDGE_MARGIN_PX       = _RECOG_CFG.detect.edge_margin_px       # 距畫面邊緣這麼近視為可能被切掉
EDGE_SIDES           = _RECOG_CFG.detect.edge_sides           # 哪幾邊算（預設四邊；不看上緣）
MIN_DET_CONFIDENCE   = _RECOG_CFG.detect.min_det_confidence   # YOLO 偵測信心下限
MIN_SHARPNESS        = _RECOG_CFG.detect.min_sharpness        # Laplacian 變異數下限；0 = 停用
CROP_PADDING         = _RECOG_CFG.detect.crop_padding         # bbox 外擴比例

# 同一條軌跡前後兩次觀測的最低相似度。ByteTrack 只看 IoU 與運動、沒有外觀模型，
# 兩個相近物體交會時軌跡可能互換，而多數決假設同一個 ID 的觀測都來自同一個物體。
# 外觀突變就代表這個假設被打破，先前的票必須作廢。
TRACK_APPEARANCE_MIN = 0.60

# 偵測器是 32 類的特定商品模型，但這條管線只拿它當「哪裡有東西」的框，商品是誰
# 交給 DINOv2 決定（Tonioni et al., arXiv:1810.01733 的兩階段架構）。逐類 NMS
# 會讓同一件商品同時留下「milk」與「rice milk」兩個重疊框，ByteTrack 不看類別，
# 就變成兩條軌跡、兩次收費。因此 NMS 不分類別。
# 這只適用於 detect.class_split 關閉時。兩類權重（hand／product）開啟分流後改成
# 分類別：手拿著商品時兩個框大量重疊，不分類別會刪掉其中一個。
YOLO_AGNOSTIC_NMS    = True
CLASS_SPLIT          = _RECOG_CFG.detect.class_split

# 後端暫時不收（未登入、結帳中）或斷線時，訊號在記憶體佇列裡等著重送。等太久的
# 訊號已經無法確定屬於哪一位顧客：沒人登入時偵測到的東西，會在下一位顧客登入的
# 瞬間被寫進他的購物車。超過這個時間就丟棄並記錄，寧可漏收也不要收錯人。
RETRY_MAX_AGE_SEC    = 30.0

# 即時攝影機超過這麼久沒有新畫面，就視為卡住。卡住時背景執行緒會一直交出同一幀，
# 管線把同一張畫面當成新觀測反覆投票，看起來像是辨識穩定，其實什麼都沒看到。
CAMERA_STALL_SEC     = 2.0

# 建庫時跳過這些子資料夾（避免誤判為商品類別）
SKIP_FOLDERS = {
    ".venv", "test", "__pycache__", ".git", ".claude",
    "database", "db", "repositories", "static", "templates", "models", "artifacts",
}

# 新系統 label（products/ 子資料夾名稱）→ 後端 DB key + 前端中文顯示名稱
PRODUCT_MAP: Dict[str, Dict[str, str]] = {
    "apple":                                           {"db_key": "apple_red",                           "display": "紅蘋果"},
    "green apple":                                     {"db_key": "apple_green",                         "display": "青蘋果"},
    "lemon":                                           {"db_key": "lemon",                               "display": "檸檬"},
    "tangerine":                                       {"db_key": "orange",                              "display": "橘子"},
    "milk":                                            {"db_key": "milk",                                "display": "鮮奶"},
    "oat milk":                                        {"db_key": "Oat_milk",                            "display": "燕麥奶"},
    "rice milk":                                       {"db_key": "Rice_milk",                           "display": "米漿"},
    "soy milk":                                        {"db_key": "Soy_milk",                            "display": "豆漿"},
    "POCARI SWEAT":                                    {"db_key": "POCARI_SWEAT",                        "display": "寶礦力水得"},
    "water":                                           {"db_key": "water",                               "display": "多喝水礦泉水"},
    "Royal Tea Garden Ice Brew Green Tea":             {"db_key": "Royal_Tea_Garden_green",              "display": "冰釀綠茶"},
    "Royal Tea Garden Taiwan Four Season Green Tea":   {"db_key": "Royal_Tea_Garden_yellow",             "display": "台灣四季春"},
    "Morinaga Milk Caramel":                           {"db_key": "milk_candy",                          "display": "原味牛奶糖"},
    "Morinaga Milk Caramel Tieguanyin Tea Flavor":     {"db_key": "Morinaga_tea_candy",                  "display": "鐵觀音牛奶糖"},
    "Oyster Omelet Flavor Potato Chips":               {"db_key": "Oyster_Omelet_Flavor_Potato_Chips",  "display": "蚵仔煎洋芋片"},
    "Squid Snack":                                     {"db_key": "Squid_Snack-Braised_Flavor",         "display": "真魷味"},
    "Coca cola 600ml":                                 {"db_key": "Coca_cola_600ml",                     "display": "可口可樂600ml"},
    "Coca cola 330ml":                                 {"db_key": "Coca_cola_330ml",                     "display": "可口可樂330ml"},
    "Pure Tea green tea":                              {"db_key": "Pure_Tea_green_tea",                  "display": "純喫茶綠茶"},
}


# ─────────────────────────────────────────────────────────────────────────────
# 工具
# ─────────────────────────────────────────────────────────────────────────────

def _artifact_for_manifest(path: str, kind: str) -> str:
    """
    解析模型檔的實際位置，但不搬移。

    resolve_artifact_path 在檔案還留在根目錄時會把它 move 進 models/<kind>/。
    那是初始化該做的整理，不該由「記錄一下 baseline 用了哪個檔」觸發——更何況
    它只搬主檔，ONNX 的外置權重 .data 會被留在原地，模型當場失效。
    """
    KIND_DIR = {"pt": "models/pt", "pth": "models/pth",
                "onnx": "models/onnx", "features": "artifacts/features"}
    p = Path(path)
    if p.is_absolute() or p.parent != Path("."):
        return str(p)
    canonical = Path(KIND_DIR[kind]) / p.name
    for cand in (canonical, p):
        if cand.exists():
            return str(cand)
    return str(canonical)


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _ms(t0: int, t1: int) -> float:
    """兩個 perf_counter_ns 讀數之間的毫秒數，取到微秒。"""
    return round((t1 - t0) / 1e6, 3)


def _ensure_model_dirs() -> None:
    """
    確保 best.pt 在 models/pt/ 下存在。
    採用複製（而非移動），保留根目錄的原始檔以免舊程式碼找不到。
    """
    pt_dir = Path("models/pt")
    pt_dir.mkdir(parents=True, exist_ok=True)
    target = pt_dir / "best.pt"
    if not target.exists() and Path("best.pt").exists():
        shutil.copy2("best.pt", target)
        print(f"[setup] best.pt → {target}")


def _alpha_kwargs() -> Dict[str, object]:
    """建庫、載入庫時的透明背景處理，來自 config.yaml 的 preprocess。"""
    pre = _RECOG_CFG.preprocess
    return {"alpha_background": pre.alpha_background, "pad_color": pre.pad_color}


class LibraryMismatch(RuntimeError):
    """特徵庫與目前的商品資料夾、模型或 PRODUCT_MAP 對不上。"""


def require_head_onnx(onnx_path, embed_head_version: Optional[str] = None) -> None:
    """有特徵層時，ONNX 檔不存在就直接報錯。

    ensure_onnx_model() 找不到檔案時會自己匯出一顆凍結的 DINOv2 補上。
    embed_head 是 none 時那就是要的模型；有特徵層時那會靜默換成凍結模型，
    只會反映在準確率上。
    """
    version = EMBED_HEAD_VERSION if embed_head_version is None else embed_head_version
    if version in (None, "", "none"):
        return
    p = Path(onnx_path)
    # 只給檔名時 resolve_artifact_path 會到 models/onnx/ 找，這裡用同一個規則
    candidates = [p]
    if not p.is_absolute() and p.parent == Path("."):
        candidates.append(ONNX_DIR / p.name)
    if not any(c.exists() for c in candidates):
        raise FileNotFoundError(
            f"embed_head.version 是 {version!r}，但 ONNX 不存在：{p}\n"
            "特徵層模型不會自動產生（自動匯出的是凍結的 DINOv2）。"
            "把模型放到這個路徑，或把 config.yaml 的 backbone.onnx、embed_head.version 改回凍結版")


def check_library(lib, product_root, product_map: Optional[Dict] = None,
                  skip_folders=SKIP_FOLDERS) -> None:
    """
    啟動時確認特徵庫還代表「現在這套系統」，對不上就直接報錯。

    這三種不一致都不會讓程式出錯，只會讓結果悄悄變差：
    - products/ 加了商品或補了照片卻沒重建庫：新商品永遠認不出來
    - 換了 ONNX 模型卻沿用舊庫：相似度整體漂移
    - 庫裡的標籤不在 PRODUCT_MAP：辨識成功、送出時卻被跳過
    在啟動時就炸掉，好過在使用中途默默少收錢。
    """
    product_map = PRODUCT_MAP if product_map is None else product_map
    root = Path(product_root)
    problems: List[str] = []

    if root.is_dir():
        expected: Dict[str, int] = {}
        for d in sorted(root.iterdir()):
            if not d.is_dir() or d.name in skip_folders:
                continue
            n = sum(1 for p in d.glob("**/*")
                    if p.suffix.lower() in FeatureLibrary.IMAGE_EXTENSIONS)
            if n:
                expected[d.name] = n
        actual = Counter(lib.labels)
        for label in sorted(set(expected) - set(actual)):
            problems.append(f"products/ 有「{label}」但特徵庫沒有")
        for label in sorted(set(actual) - set(expected)):
            problems.append(f"特徵庫有「{label}」但 products/ 已經沒有")
        for label in sorted(set(expected) & set(actual)):
            if expected[label] != actual[label]:
                problems.append(f"「{label}」照片 {expected[label]} 張，"
                                f"特徵庫裡是 {actual[label]} 張")
    else:
        print(f"[library][WARN] 找不到 {root}，無法確認特徵庫是否過期")

    saved = getattr(lib, "saved_onnx_sha256", None)
    onnx_path = getattr(getattr(lib, "embedder", None), "onnx_path", None)
    if saved is None:
        if hasattr(lib, "saved_onnx_sha256"):
            print("[library][WARN] 特徵庫是舊版存檔，沒有記錄建庫用的模型指紋，"
                  "無法確認與目前的 ONNX 一致。用 --build-library 重建即可補上")
    else:
        current = onnx_fingerprint(onnx_path)
        if current != saved:
            problems.append(f"建庫用的 ONNX 指紋 {saved[:12]}… 與目前的模型 "
                            f"{(current or 'missing')[:12]}… 不同")

    # 透明背景處理：庫是黑底、查詢設定成白底（或反過來），程式照跑，
    # 相似度卻整體偏移。舊存檔沒有這個欄位，FeatureLibrary.load 視為 black
    embedder = getattr(lib, "embedder", None)
    saved_bg = getattr(lib, "saved_alpha_background", None)
    current_bg = getattr(embedder, "alpha_background", None)
    if saved_bg is not None and current_bg is not None:
        if saved_bg != current_bg:
            problems.append(f"建庫用的透明背景是 {saved_bg}，目前設定是 {current_bg}"
                            "（preprocess.alpha_background）")
        elif current_bg == "pad_color" and \
                tuple(getattr(lib, "saved_pad_color", ())) != tuple(embedder.pad_color):
            problems.append(f"建庫用的 pad_color 是 {tuple(lib.saved_pad_color)}，"
                            f"目前設定是 {tuple(embedder.pad_color)}")

    unmapped = sorted(set(lib.labels) - set(product_map))
    for label in unmapped:
        problems.append(f"特徵庫的標籤「{label}」不在 PRODUCT_MAP，認得出來也送不出去")

    if problems:
        raise LibraryMismatch(
            "特徵庫與目前的系統對不上：\n  - " + "\n  - ".join(problems) +
            "\n商品或模型有變動時用 --build-library 重建；"
            "標籤對不上 PRODUCT_MAP 時補上 main.py 的 PRODUCT_MAP。")


# ─────────────────────────────────────────────────────────────────────────────
# Temporal filter
# ─────────────────────────────────────────────────────────────────────────────

class TemporalFilter:
    """
    每個 tracker ID 獨立的多數投票標籤平滑器，防止單幀誤判抖動。

    只有真正跑過一次辨識時才呼叫 update()。沒有新觀測的幀要用 current()
    讀取目前結果——重複灌入同一個標籤會讓多數決永遠等於那個標籤。
    """

    def __init__(self, window: int = 10):
        self.window = window
        self._history: Dict[int, deque] = {}

    def update(self, tracker_id: int, label: str) -> str:
        if tracker_id not in self._history:
            self._history[tracker_id] = deque(maxlen=self.window)
        self._history[tracker_id].append(label)
        return self.current(tracker_id)

    def current(self, tracker_id: int) -> Optional[str]:
        """目前的多數決結果，不新增觀測。尚無觀測時回傳 None。"""
        history = self._history.get(tracker_id)
        if not history:
            return None
        return Counter(history).most_common(1)[0][0]

    def votes(self, tracker_id: int) -> Dict[str, int]:
        """
        目前的票數分佈，量測用。

        離線重算門檻時只有最終標籤是不夠的：要知道當初那一票是 5:0 還是 3:2，
        才判斷得出調門檻會不會翻盤。
        """
        history = self._history.get(tracker_id)
        return dict(Counter(history)) if history else {}

    def forget(self, tracker_id: int) -> None:
        self._history.pop(tracker_id, None)

    def reset(self) -> None:
        self._history.clear()


@dataclass
class _TrackState:
    """
    單一 tracker ID 的取樣與發送狀態。

    attempts 與 samples 必須分開：margin 太低時該幀的觀測沒有資訊量，應該棄權
    而不是投給 NEW（那會偏向拒絕）。但棄權若不計次，永遠模稜兩可的物件會無限
    重試燒推論，所以 attempts 計所有嘗試、samples 只計有效觀測。
    """

    attempts: int = 0
    samples: int = 0
    last_sampled_frame: int = -10_000      # 保證首次出現必定取樣
    best_scores: Dict[str, float] = field(default_factory=dict)
    best_emb: Optional[np.ndarray] = None      # 分數最高那次觀測的特徵，供去重比對
    last_emb: Optional[np.ndarray] = None      # 上次觀測的特徵，用來偵測 ID 交換
    emitted: bool = False          # 已有定論（送出、去重抑制、無法對應），不再投票
    gave_up: bool = False          # 嘗試次數用完仍無共識
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    last_verified_frame: int = 0   # 定論後的外觀確認，見 VERIFY_EVERY
    attempts_at_reset: int = 0     # 上次票數重置時的 attempts，投票比例的分母從這裡算起
    # 這一輪每個標籤的累計得票。投票窗只留最近 10 票，拿來算「占所有嘗試的比例」
    # 會漏掉滑出窗外的票，所以另外累計
    round_votes: Counter = field(default_factory=Counter)
    # 被去重抑制時記下是被哪一筆壓掉的。之後若發現兩者同時在畫面上，代表其實是
    # 兩件，補送這一筆。
    suppressed_by: Optional["_EmitRecord"] = None
    # 放置確認。投票先有定論但還沒放下時，標籤掛在 pending_label，
    # 進入 PLACED 的那一幀才送出；掛起期間不再投票（定論不會再變），只做外觀確認
    place: PlacementState = field(default_factory=PlacementState)
    pending_label: Optional[str] = None
    pending_since: Optional[float] = None      # time.monotonic()，算等待放下的時間
    # 同上但以幀計。replay 比 30 fps 快，牆上時間沒辦法拿來比參數
    pending_frame: Optional[int] = None
    # 定論的標籤（送出或被去重擋下的那個）。外觀確認用它判斷「樣子變了但還是同一件」
    settled_label: Optional[str] = None
    # 剛進入 PLACED：下一次外觀確認把參考特徵換成放下後的樣子
    refresh_ref: bool = False
    # 取出提示：最後一次碰到籃框內的手是哪一幀；還沒回答的提示的 event_id
    last_contact_frame: int = -10_000
    removal_event_id: Optional[str] = None
    # 顧客從無法辨識提示手動加入的。settled_label 是顧客選的，不是檢索的結果
    manual_added: bool = False
    # 被件數判斷擋下：當成已經算過的那一件，有取出提示；之後同框變多才補送
    count_suppressed: bool = False
    # 3A：在消失商品的原位置出現但外觀不像，log 印過了
    reappear_rejected_logged: bool = False
    # 標籤是放棄後「最像購物車裡的那一款」吸收來的，不是自己認出來的（補送不算它）
    absorbed: bool = False
    # 最後一次外觀確認判定「還是同一件」的幀（碰手之後還沒確認過的框，補送不算它）
    confirmed_frame: int = -10_000
    # 接手了哪個購物車裡的商品：舊軌跡在這條的位置消失，或這條自己被判 ID 交換。
    # 還沒定論就被拿走時，替那個商品問一聲
    inherited_label: Optional[str] = None
    # 接手的那件在購物車裡的標籤來自手動加入。放棄時只有這種
    # 才拿 inherited_label 當「最像的那款」吸收；自動加入的水被牛奶糖接手後，牛奶糖認不出來
    # 會被當成水吸收，少收牛奶糖、真的水拿走也不提示（B3、C7、D1）
    inherited_manual: bool = False
    # 這條軌跡在購物車裡的標籤來自手動加入：手動加入本身，或用手動加入那件的標籤吸收來的
    manual_lineage: bool = False
    # 所有嘗試裡原始分數最高的那次（不論有沒有被採信）。無法辨識提示附上當參考
    top_raw: Tuple[str, float] = ("", 0.0)
    last_xyxy: Optional[np.ndarray] = None     # 最後一次看到的框，判斷消失的商品有沒有回來
    # 這一次消失已經判斷過了（另一個新軌跡接手）。存的是當時的 last_seen_frame，
    # 同一條軌跡再出現、再消失才重新判斷
    vanish_handled: int = -1
    # 最後一次看到時 mask 在籃框外（rim_ratio < rim_inside_min）
    last_seen_outside: bool = False
    last_rim_ratio: float = 1.0                # 最後一次看到時的 rim_ratio（C 的整件出框判斷、log）

    @property
    def settled(self) -> bool:
        """這條軌跡的投票已結束，只剩送出後的外觀確認。"""
        return self.emitted or self.gave_up

    @property
    def zone(self) -> Zone:
        return self.place.zone

    @property
    def release_count(self) -> int:
        return self.place.release_count

    @property
    def entered_via_rim(self) -> bool:
        return self.place.entered_via_rim


@dataclass
class _Vanished:
    """
    已加入的商品在碰到手之後消失了，等著看是被拿走還是只是被手擋住。

    另外存，不放在 _TrackState：手在籃子裡待超過 forget_after_frames，軌跡會先被
    IDTracker 淘汰，手離開之後就沒有東西可以判斷了。
    """

    tid: int
    state: "_TrackState"
    last_seen_frame: int
    xyxy: np.ndarray
    trial: Dict[str, str]
    only_outside: bool = False      # 只靠 C 才進來（沒碰手、最後在籃外）：多等 vanish_outside_extra_frames


@dataclass
class _Unclaimed:
    """
    購物車裡沒有軌跡代表的一件商品。

    接手它的軌跡（舊軌跡消失後在原位出現、或自己被判 ID 交換）後來定論成別的商品，
    這件就沒有任何軌跡代表了，拿走時沒有對象可以問。
    """

    label: str
    since_frame: int            # 掛回待認領的那一幀；之後要有手進過籃框才可能被拿走
    from_tid: int
    event_id: Optional[str] = None      # 已送的取出提示；送過就不再送
    held_logged: bool = False           # 「件數沒有少，不提示」的 log 印過了


@dataclass
class _HandVisit:
    """
    一次伸手（手進籃框到離開）前後，籃內看得到的商品件數。

    待認領的商品只在「看得到的變少了，而且少的比已經送的取出提示多」時才提示：
    放東西蓋住別件（件數沒少）、拿走一件時另一件早就被擋住（少的那件有自己的提示）
    都不是它被拿走。
    """

    quiet: deque = field(default_factory=deque)     # 手不在時最近幾幀的件數
    active: bool = False            # 手在籃框內，或剛離開還沒等到穩定
    before: int = 0                 # 手進來前看得到幾件（最近幾幀的最大值）
    after: Optional[int] = None     # 手離開、穩定後看得到幾件；None＝還沒算出來
    removals: int = 0               # 這次伸手以來送出的取出提示（收回的扣掉）

    @property
    def deficit(self) -> int:
        if self.after is None:
            return 0
        return self.before - self.after - self.removals


@dataclass
class _EmitRecord:
    """
    一筆已送出的商品，供去重比對。

    last_seen_frame 隨該軌跡每次出現更新。去重靠它判斷「新軌跡出現之後，舊的那條
    還看不看得到」：看得到就是兩件不同的商品。軌跡被判定換到別的物體上時 tid 設為
    None，last_seen_frame 從此凍結，不再把新物體的出現算在這件商品頭上。
    """

    t: float                       # time.monotonic()
    label: str
    emb: np.ndarray
    tid: Optional[int]
    last_seen_frame: int


# ─────────────────────────────────────────────────────────────────────────────
# SmartCartPipeline
# ─────────────────────────────────────────────────────────────────────────────

class SmartCartPipeline:
    """
    完整辨識管道：YOLOv8 → ByteTrack → DINOv2/FAISS → TemporalFilter
    當商品標籤首次穩定確認時，透過 Socket.IO 發送 'ai_detected_product' 事件。
    """

    def __init__(
        self,
        sio,
        yolo_weights: str = YOLO_WEIGHTS,
        features_pkl: str = FEATURES_PKL,
        onnx_path: str = ONNX_PATH,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        temporal_window: int = TEMPORAL_WINDOW,
        forget_after_frames: int = FORGET_AFTER_FRAMES,
        product_root: str = PRODUCT_ROOT,
        resample_every: int = RESAMPLE_EVERY,
        min_samples_to_emit: int = MIN_SAMPLES_TO_EMIT,
        max_samples: int = MAX_SAMPLES,
        margin_threshold: float = MARGIN_THRESHOLD,
        dedup_window: float = DEDUP_WINDOW_SEC,
        dedup_similarity: float = DEDUP_SIMILARITY,
        min_crop_px: int = MIN_CROP_PX,
        min_det_confidence: float = MIN_DET_CONFIDENCE,
        min_sharpness: float = MIN_SHARPNESS,
        crop_padding: float = CROP_PADDING,
        track_appearance_min: float = TRACK_APPEARANCE_MIN,
        min_vote_share: float = MIN_VOTE_SHARE,
        verify_every: int = VERIFY_EVERY,
        retry_max_age: float = RETRY_MAX_AGE_SEC,
        recorder: Optional["Recorder"] = None,
        trials: Optional["TrialBook"] = None,
        class_split: bool = CLASS_SPLIT,
        placement: "placement_fsm.Placement" = _RECOG_CFG.placement,
        basket_roi: "placement_fsm.BasketROI" = _RECOG_CFG.basket_roi,
        roi_source: str = "config.yaml",
    ):
        _ensure_model_dirs()

        yolo_weights = str(resolve_artifact_path(yolo_weights, "pt"))

        print("=" * 60)
        print("Initializing Smart Cart Pipeline")
        print("=" * 60)

        print(f"\n[1/4] YOLOv8: {yolo_weights}")
        # .engine／.onnx 不靠檔名猜 task，讀檔內 metadata（recognition/yolo_task.py）
        task = yolo_task(yolo_weights)
        if task is not None:
            print(f"      task={task}（讀自權重檔 metadata）")
        self.yolo = YOLO(yolo_weights, task=task)
        # 類別編號從 model.names 查；開啟分流但沒有 hand／product 就在這裡報錯，
        # 不要等到載完特徵庫
        split = resolve_class_split(self.yolo.names, class_split)

        print("[2/4] ByteTrack")
        self.tracker = ByteTrackModule(
            # 原本 0.25 + 單幀即確認，一隻手、一個反光都能建立軌跡並立刻觸發
            # DINOv2；配合當時沒有裁切品質把關，這是虛假商品混進帳單的主要途徑。
            track_activation_threshold=0.50,
            lost_track_buffer=forget_after_frames,
            minimum_matching_threshold=0.8,
            frame_rate=30,
            minimum_consecutive_frames=3,
        )

        self._setup_state(
            sio=sio,
            similarity_threshold=similarity_threshold,
            temporal_window=temporal_window,
            forget_after_frames=forget_after_frames,
            resample_every=resample_every,
            min_samples_to_emit=min_samples_to_emit,
            max_samples=max_samples,
            margin_threshold=margin_threshold,
            dedup_window=dedup_window,
            dedup_similarity=dedup_similarity,
            min_crop_px=min_crop_px,
            min_det_confidence=min_det_confidence,
            min_sharpness=min_sharpness,
            crop_padding=crop_padding,
            track_appearance_min=track_appearance_min,
            min_vote_share=min_vote_share,
            verify_every=verify_every,
            retry_max_age=retry_max_age,
            recorder=recorder,
            trials=trials,
        )
        # 要在 _setup_state 之後設定，它會把分流重設成關閉
        self.class_split = split
        print(f"  class_split={split.enabled}  agnostic_nms={split.agnostic_nms}")
        # 放置確認要知道分流開了沒（沒有 hand 類別就自動關閉），所以也在這之後
        self.configure_placement(placement, basket_roi, roi_source)

        print("[3/4] Feature library")
        self.feature_lib = self._load_or_build_library(features_pkl, onnx_path, product_root)
        check_library(self.feature_lib, product_root)

        print("[4/4] Annotators")
        self.box_annotator   = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(text_scale=0.55, text_thickness=1)
        self.mask_annotator  = sv.MaskAnnotator(opacity=0.35)

        print("\nPipeline ready — press Q to quit.\n")

    def _setup_state(
        self,
        sio,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        temporal_window: int = TEMPORAL_WINDOW,
        forget_after_frames: int = FORGET_AFTER_FRAMES,
        resample_every: int = RESAMPLE_EVERY,
        min_samples_to_emit: int = MIN_SAMPLES_TO_EMIT,
        max_samples: int = MAX_SAMPLES,
        margin_threshold: float = MARGIN_THRESHOLD,
        dedup_window: float = DEDUP_WINDOW_SEC,
        dedup_similarity: float = DEDUP_SIMILARITY,
        min_crop_px: int = MIN_CROP_PX,
        min_det_confidence: float = MIN_DET_CONFIDENCE,
        min_sharpness: float = MIN_SHARPNESS,
        crop_padding: float = CROP_PADDING,
        track_appearance_min: float = TRACK_APPEARANCE_MIN,
        min_vote_share: float = MIN_VOTE_SHARE,
        verify_every: int = VERIFY_EVERY,
        retry_max_age: float = RETRY_MAX_AGE_SEC,
        recorder: Optional["Recorder"] = None,
        trials: Optional["TrialBook"] = None,
    ) -> None:
        """
        不需要模型的那一半初始化：參數、追蹤狀態、佇列。

        獨立出來是為了讓控制流程能在不載入 YOLO 與 DINOv2 的情況下測試——
        送出、去重、重送這些決策才是會讓顧客被收錯錢的地方。
        """
        self.sio = sio
        self.id_tracker      = IDTracker(forget_after_frames=forget_after_frames)
        self.temporal_filter = TemporalFilter(window=temporal_window)
        self.threshold       = similarity_threshold

        self.resample_every      = resample_every
        self.min_samples_to_emit = min_samples_to_emit
        self.max_samples         = max_samples
        self.margin_threshold    = margin_threshold
        self.pair_color          = _RECOG_CFG.pair_color     # 米漿豆漿顏色輔助判斷
        self.dedup_window        = dedup_window
        self.dedup_similarity    = dedup_similarity
        self.min_crop_px          = min_crop_px
        self.min_det_confidence   = min_det_confidence
        self.min_sharpness        = min_sharpness
        self.crop_padding         = crop_padding
        self.track_appearance_min = track_appearance_min
        self.min_vote_share       = min_vote_share
        self.verify_every         = verify_every
        self.retry_max_age        = retry_max_age
        # 品質閘的設定集中成一個物件，讓 recognition.crops 與評估工具吃同一組值。
        self._crop_settings = CropSettings(
            min_crop_px=min_crop_px,
            edge_margin_px=EDGE_MARGIN_PX,
            edge_sides=EDGE_SIDES,
            min_det_confidence=min_det_confidence,
            min_sharpness=min_sharpness,
            crop_padding=crop_padding,
        )
        self._recent_emits: List[_EmitRecord] = []

        # 量測儀表。None 代表未啟用，熱路徑上只多一個 is None 判斷，
        # 因此開不開量測量到的 FPS 可以互相比較。
        self.rec = recorder
        self.trials = trials

        # 偵測分流。__init__ 載入權重後會依 model.names 換成實際的設定
        self.class_split = CLASS_SPLIT_DISABLED
        # 這一幀的手（bbox、mask、信心），每幀覆寫。給放置判斷與裁切
        # 扣手用；關閉分流時一律是空的
        self.frame_hands = sv.Detections.empty()
        # 放置確認。None＝關閉，不判斷放下，認出來就送出。
        # configure_placement 依設定、ROI、分流決定開不開
        self.placement: Optional[placement_fsm.Placement] = None
        self.placement_info: Dict[str, object] = {}
        self._basket_roi = None
        self._placement_geom: Optional[placement_fsm.Geometry] = None
        # 取出提示的第二種觸發：碰到手之後消失的已加入商品
        self._vanished: Dict[int, _Vanished] = {}
        self._last_hand_frame = -10_000      # 最後一次有手在籃框內的幀
        # 購物車裡的商品消失卻沒提示，已經印過 log 的 (tid, last_seen_frame)
        self._skip_logged: set = set()
        # 無法辨識提示：tracker ID → 還沒收回的提示 event_id。放在這裡而不是
        # _TrackState：放棄的軌跡外觀確認時會被重設成新狀態，同一個 ID 不能再提示一次
        self._unrecognized: Dict[int, str] = {}
        # 後端通知的手動加入：(提示的 event_id, db_key)。Socket.IO 執行緒放入、
        # 主迴圈在 process_frame 開頭取出，_tracks 只在主迴圈裡改
        self._manual_adds: Deque[Tuple[str, str]] = deque()
        # 同款件數：購物車副本、連續看到幾件、還沒收回的取出提示（標籤 → event_id）
        self.cart_ledger = CartLedger()
        self._visible = VisibleStreak(Placement().covisible_frames)
        self._visible_trusted = VisibleStreak(Placement().covisible_frames)   # 補送用：只算可信的框
        self._recheck_after: Dict[str, int] = {}     # 補送前重新確認沒過的標籤，這一幀之前不再確認
        # 出框後還在等的取出提示（tid → (狀態, 到期幀, trial)）
        self._pending_left: Dict[int, Tuple["_TrackState", int, Dict[str, str], int]] = {}
        self._pending_ready: Dict[int, int] = {}     # 出框提示等新軌跡投票：開始等的那一幀
        self._open_removals: Dict[str, List[str]] = {}
        # 沒有軌跡代表的購物車商品
        self._unclaimed: List[_Unclaimed] = []
        # 最近手動加入的商品（標籤 → 加入時的幀），見 manual_recent_absorb_frames
        self._manual_recent: Dict[str, int] = {}
        self._removal_recheck: Dict[str, Tuple[int, int]] = {}   # 標籤 → (下次重新辨識的幀, 連續夠的次數)
        # 一次伸手前後籃內看得到幾件（見 _track_visit）
        self._visit = _HandVisit()
        # replay 沒有後端和顧客，送出等於已加入，不因為等太久而不算（見 _expire_pending）
        self.ledger_local_only = False

        # 每個 tracker ID 的取樣/發送狀態，隨 IDTracker 淘汰一併清除
        self._tracks: Dict[int, _TrackState] = {}
        # 補送佇列，存 (可送出時間, payload)。延遲欄位讓「後端暫時不收」
        # 的訊號能等一會兒再試，而不是連線著就狂重送。
        # 注意：這是記憶體佇列，程序結束就消失，不會跨重啟保存。
        self._pending = deque(maxlen=200)
        self._pending_lock = threading.Lock()

        # 不寫進 samples.csv 的控制事件計數（ID 交換、放棄、過期丟棄…）。
        # samples.csv 的每一列都被摘要工具當成「一次取樣」統計，混進去會改變
        # 既有比率的分母，所以另外累計、寫進 manifest。
        self.control_events: Counter = Counter()

    def configure_placement(self, params, roi, roi_source: str = "config.yaml") -> None:
        """
        決定放置確認開不開。要在 self.class_split 設好之後呼叫。

        沒開的原因印一行：沒有 basket_roi、或分流關閉時是自動關閉，不是錯誤，
        但操作者要知道現在「拿在手上也會加入購物車」。
        """
        active, reason = placement_fsm.resolve(params, roi, self.class_split.enabled)
        self._placement_params = params
        if not hasattr(self, "_default_roi"):
            # 第一次設定的 ROI（--roi 或 config）就是 replay 時沒有指定 roi 欄位的片段要用的
            self._default_roi, self._default_roi_source = roi, roi_source
        self.placement = params if active else None
        self._visible = VisibleStreak(params.covisible_frames)
        self._visible_trusted = VisibleStreak(params.covisible_frames)
        self._basket_roi = roi if active else None
        self._placement_geom = None
        self.placement_info = placement_fsm.manifest_block(params, active, reason,
                                                           roi, roi_source)
        print(f"  placement={'on' if active else 'off'}（{reason}；ROI：{roi_source}）")

    def use_clip_roi(self, roi, roi_source: str) -> None:
        """
        replay 時換成這一段錄影當時的 ROI（籃子被推動過，每段的位置不一樣）。
        roi 是 None 時回到預設（--roi 或 config）。不重置軌跡：片段之間要不要重置
        由 --reset-between-clips 決定。
        """
        if roi is None:
            roi, roi_source = self._default_roi, self._default_roi_source
        if roi_source == self.placement_info.get("roi_source"):
            return
        print(f"[roi] 換成 {roi_source}")
        self.configure_placement(self._placement_params, roi, roi_source)

    def _geometry(self, shape) -> placement_fsm.Geometry:
        h, w = shape[:2]
        g = self._placement_geom
        if g is None or (g.width, g.height) != (w, h):
            g = self._placement_geom = placement_fsm.Geometry(
                self._basket_roi, self.placement, w, h)
        return g

    # ── 特徵庫載入 / 建立 ─────────────────────────────────────────────────────

    def _load_or_build_library(self, features_pkl, onnx_path, product_root) -> FeatureLibrary:
        pkl  = resolve_artifact_path(features_pkl, "features")
        require_head_onnx(onnx_path)
        onnx = ensure_onnx_model(onnx_path)

        if pkl.exists():
            print(f"  Loading {pkl}")
            return FeatureLibrary.load(str(pkl), onnx_path=str(onnx), **_alpha_kwargs())

        lib = FeatureLibrary(model_size="base", onnx_path=str(onnx), **_alpha_kwargs())
        print(f"  {pkl} 不存在，從 '{product_root}' 建立...")
        lib.build_from_product_root(product_root, skip_folders=list(SKIP_FOLDERS))
        lib.save(str(pkl))
        print(f"  已儲存至 {pkl}")
        return lib

    # ── 物件裁切 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _crop_object(
        frame: np.ndarray,
        bbox: np.ndarray,
        mask: Optional[np.ndarray] = None,
        padding: float = 0.0,
    ) -> Optional[Image.Image]:
        """裁切邏輯在 recognition/crops.py，與評估用的裁切工具共用同一份。

        共用不是為了少寫幾行，是為了讓 evaluate.py 量到的裁切和這裡送進
        DINOv2 的裁切是同一個東西。
        """
        return crop_object(frame, bbox, mask, padding)

    # ── 逐幀處理 ──────────────────────────────────────────────────────────────

    def _should_sample(self, state: _TrackState) -> bool:
        """是否該對這個 ID 重跑一次 DINOv2。"""
        # 已送出就不必再算：每個 ID 只發送一次，之後的觀測改變不了任何結果
        if (state.settled or state.pending_label is not None
                or state.attempts >= self.max_samples):
            return False
        return (self.id_tracker.frame - state.last_sampled_frame) >= self.resample_every

    def _reject_reason(self, tracked, i: int, shape) -> Optional[str]:
        """
        這個偵測值不值得花一次 DINOv2 推論？回傳拒絕原因，None 表示可用。

        全部是數值比較，成本可忽略，所以放在推論之前。不合格的幀不消耗取樣
        預算——預算要留給看得清楚的那幾幀，而不是被入鏡瞬間的殘影用光。
        判斷本身在 recognition/crops.py，與評估裁切工具共用。
        """
        conf = getattr(tracked, "confidence", None)
        confidence = None
        if conf is not None and conf[i] is not None:
            confidence = float(conf[i])
        return reject_reason(tracked.xyxy[i], shape, self._crop_settings,
                             confidence=confidence)

    def _is_blurry(self, crop: Optional[Image.Image]) -> bool:
        return is_blurry(crop, self.min_sharpness)

    def _classify(self, crop: Optional[Image.Image]):
        """
        裁切圖 → (label, score, margin, embedding, stats)。

        margin = top-1 分數 − 排名最前面的「不同商品」分數。門檻判斷不在這裡做，
        由呼叫端決定要採信還是棄權。embedding 順道回傳給去重用，不多跑一次推論。

        stats 是量測用的附帶資訊（DINOv2 與 FAISS 各自耗時、rival 分數）。
        兩段分開計時是因為它們的最佳化手段完全不同——推論慢要換精度或後端，
        檢索慢要換索引結構，混在一起量看不出該動哪邊。
        """
        if crop is None:
            return "NEW", 0.0, 0.0, None, {}
        t0 = now_ns()
        emb = self.feature_lib.embedder.extract(crop)
        t1 = now_ns()
        results = self.feature_lib.search_by_embedding(emb, top_k=SEARCH_TOP_K)
        t2 = now_ns()
        stats = {"embed_ms": _ms(t0, t1), "search_ms": _ms(t1, t2)}
        if not results:
            return "NEW", 0.0, 0.0, emb, stats
        label, _, score = results[0]
        rival_label, rival = next(((lbl, s) for lbl, _, s in results if lbl != label),
                                  (None, 0.0))
        stats["rival_similarity"] = float(rival)
        stats["rival_label"] = rival_label
        # 米漿豆漿顏色判斷改投另一款時，用另一款自己的分數
        pair = self.pair_color.labels
        stats["pair_scores"] = {}
        for lbl, _, sc in results:
            if lbl in pair and lbl not in stats["pair_scores"]:
                stats["pair_scores"][lbl] = float(sc)
        return label, score, score - rival, emb, stats

    def _pair_color_vote(self, label: str, score: float, stats: dict, frame: np.ndarray,
                         tracked, i: int, hand_masks) -> Tuple[str, float, bool]:
        """
        第一名是米漿或豆漿時，用顏色決定這一票。回傳 (label, score, 棄權)。

        顏色和檢索不同意就改投另一款，分數用另一款自己的分數（一樣要過門檻）；顏色看不清楚
        就棄權，等下一次取樣。不要求第二名剛好是另一款：米漿常常第一名是豆漿、第二名是別的商品，
        只看第二名的話每次重新投票都會回到豆漿。其他商品不受影響。
        """
        cfg = self.pair_color
        if not cfg.applies(label, stats.get("rival_label")):
            return label, score, False
        x1, y1, x2, y2 = (int(v) for v in tracked.xyxy[i])
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if tracked.mask is not None:
            obj = np.asarray(tracked.mask[i], bool)[y1:y2, x1:x2]
        else:
            obj = np.ones((y2 - y1, x2 - x1), bool)
        hand = None
        if hand_masks:
            hand = np.zeros_like(obj)
            for m in hand_masks:
                hand |= np.asarray(m, bool)[y1:y2, x1:x2]
        frac = warm_fraction(frame[y1:y2, x1:x2], obj, hand, cfg)
        verdict = decide(frac, cfg)
        stats["pair_color"] = frac
        stats["pair_color_vote"] = verdict or ""
        if verdict is None:
            self._note_event("pair_color_abstain")
            return label, score, True
        if verdict != label:
            self._note_event("pair_color_flip")
            return verdict, float(stats.get("pair_scores", {}).get(verdict, 0.0)), False
        return label, score, False

    def _pair_color_contradicts(self, tid: int, state: _TrackState, tracked, i: int,
                                frame: np.ndarray, frame_id: int) -> bool:
        """
        外觀確認時，定論是米漿（或豆漿）的軌跡顏色明顯是另一款：ID 換到另一款上了。

        米漿和豆漿的 DINOv2 特徵太像，換了 ID 外觀確認看不出來，標籤就留在另一款上
        。
        只在已放好、最近沒碰手時看：手的皮膚會被算成米橘色。手動加入的不看（顧客選的）。
        """
        cfg = self.pair_color
        label = state.settled_label or state.pending_label
        if (not cfg.enabled or label not in cfg.labels or state.manual_added
                or state.zone is not Zone.PLACED or self.placement is None
                or frame_id - state.last_contact_frame <= self.placement.removal_contact_frames):
            return False
        x1, y1, x2, y2 = (int(v) for v in tracked.xyxy[i])
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        obj = (np.asarray(tracked.mask[i], bool)[y1:y2, x1:x2] if tracked.mask is not None
               else np.ones((y2 - y1, x2 - x1), bool))
        frac = warm_fraction(frame[y1:y2, x1:x2], obj, None, cfg)
        verdict = decide(frac, cfg)
        if verdict is None or verdict == label:
            return False
        print(f"[track] [{tid}] 定論是 {label}，顏色是 {verdict}（米橘色 {frac:.2f}），研判為 ID 交換")
        self._note_event("pair_color_swap")
        return True

    def _find_duplicate(self, label: str,
                        state: _TrackState) -> Optional[_EmitRecord]:
        """
        這件商品是不是剛才已經送出過的同一個實體？是的話回傳那一筆。

        兩條軌跡只要在同一幀裡都看得到過，就必然是兩件不同的商品，不論外觀多像——
        少了這個判斷，顧客一次放入兩瓶相同商品會只被收一瓶的錢。反過來，舊軌跡在
        新軌跡出現之前就已經不見了，才有可能是同一件換了 ID，這時再比外觀。
        """
        emb = state.best_emb
        if emb is None or self.dedup_window <= 0:
            return None
        self._prune_recent_emits()
        for r in self._recent_emits:
            if r.label != label:
                continue
            if r.last_seen_frame >= state.first_seen_frame:
                continue
            if float(emb @ r.emb) >= self.dedup_similarity:
                return r
        return None

    def _prune_recent_emits(self) -> None:
        now = time.monotonic()
        self._recent_emits = [r for r in self._recent_emits
                              if now - r.t <= self.dedup_window]

    def _record_sample(self, rec, frame_id: int, trial: Dict[str, str], tid: int,
                       state: _TrackState, tracked, i: int,
                       crop: Optional[Image.Image], reject: str = "",
                       label: str = "", score: Optional[float] = None,
                       margin: Optional[float] = None,
                       accepted: Optional[bool] = None,
                       cstats: Optional[dict] = None,
                       id_swap: bool = False,
                       obs: Optional[placement_fsm.Observation] = None) -> None:
        """
        把一次取樣決策寫進 samples.csv，包含被裁切品質擋下、沒跑推論的那些。

        被擋下的也要記，否則「YOLO 偵測成功率」與「偵測成功後的辨識正確率」
        拆不開——看起來像辨識失敗的，可能根本沒送進 DINOv2。
        """
        conf = getattr(tracked, "confidence", None)
        det_conf = None
        if conf is not None and conf[i] is not None:
            det_conf = round(float(conf[i]), 4)
        cstats = cstats or {}
        rec.sample(
            ts=now_ts(), frame_id=frame_id, track_id=tid,
            trial_id=trial.get("trial_id", ""),
            ground_truth=trial.get("ground_truth", ""),
            kind=trial.get("kind", ""), condition=trial.get("condition", ""),
            angle=trial.get("angle", ""),
            attempts=state.attempts, samples=state.samples,
            reject_reason=reject, det_conf=det_conf,
            crop_w=crop.size[0] if crop is not None else None,
            crop_h=crop.size[1] if crop is not None else None,
            label=label,
            similarity=None if score is None else round(float(score), 6),
            margin=None if margin is None else round(float(margin), 6),
            rival_similarity=cstats.get("rival_similarity"),
            accepted="" if accepted is None else int(accepted),
            vote_label=self.temporal_filter.current(tid) or "",
            embed_ms=cstats.get("embed_ms"), search_ms=cstats.get("search_ms"),
            id_swap=int(id_swap),
            # 放置確認關閉時這三欄留空
            zone=state.zone.value if obs is not None else "",
            hand_contact=None if obs is None else round(obs.contact, 4),
            occlusion=None if obs is None else round(obs.occlusion, 4),
        )

    def _placement_fields(self, state: _TrackState) -> Dict[str, object]:
        """emits.csv 的放置欄位：送出當下的狀態、從定論到放下等了多久、軌跡來源。"""
        if self.placement is None:
            return {"zone": "", "wait_place_ms": None, "wait_place_frames": None,
                    "entered_via_rim": ""}
        wait = None
        if state.pending_since is not None:
            wait = round((time.monotonic() - state.pending_since) * 1000, 1)
        frames = None
        if state.pending_frame is not None:
            frames = self.id_tracker.frame - state.pending_frame
        return {"zone": state.zone.value, "wait_place_ms": wait, "wait_place_frames": frames,
                "entered_via_rim": int(state.entered_via_rim)}

    def _record_suppressed(self, tid: int, state: _TrackState, label: str,
                           reason: str, frame_id: int,
                           trial: Dict[str, str]) -> None:
        """
        有定論但沒有送出的軌跡，在 emits.csv 留一列 suppressed=1。

        少了這一列，「被去重擋掉」「投票沒共識而放棄」「標籤對不到商品」與
        「根本沒辨識出來」在資料上長得一模一樣。
        """
        if self.rec is None:
            return
        self.rec.emit(
            event_id=new_event_id(), emit_ts=now_ts(),
            expect_ack=False, frame_id=frame_id, track_id=tid,
            label=label, db_key="", display_name="",
            best_similarity=round(float(state.best_scores.get(label, 0.0)), 6),
            samples=state.samples, attempts=state.attempts,
            votes=json.dumps(self.temporal_filter.votes(tid), ensure_ascii=False),
            suppressed=1, suppress_reason=reason,
            sent_ok=0, queued=0, **self._placement_fields(state), **trial)

    def _note_event(self, kind: str) -> None:
        """累計一次控制事件，量測開著時同步寫進 manifest（事件很少，寫檔成本可忽略）。"""
        self.control_events[kind] += 1
        if self.rec is not None:
            self.rec.update_manifest(control_events=dict(self.control_events))

    def _emit_decision(self, tid: int, state: _TrackState) -> Optional[str]:
        """
        投票是否已經足以送出？可以的話回傳要送出的標籤，否則 None。

        三個條件缺一不可：
        1. 有效觀測達 min_samples_to_emit
        2. 第一名嚴格領先第二名。平手時 Counter.most_common 會挑先出現的那個，
           等於由入鏡順序決定收哪件商品的錢；平手就繼續取樣
        3. 第一名在這一輪的累計得票占這一輪嘗試次數至少 min_vote_share（開放集
           拒絕，見 MIN_VOTE_SHARE）。「這一輪」從上次 ID 交換重置算起
        """
        if state.samples < self.min_samples_to_emit:
            return None
        votes = self.temporal_filter.votes(tid)
        if not votes:
            return None
        ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
        label, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0
        if top == second or label in ("NEW", "?"):
            return None
        tried = state.attempts - state.attempts_at_reset
        if tried > 0 and state.round_votes[label] / tried < self.min_vote_share:
            return None
        return label

    def _settle(self, tid: int, state: _TrackState, frame_id: int,
                trial: Dict[str, str]) -> None:
        """投票中的軌跡：夠了就送出（或判定為重複），嘗試用完就放棄。"""
        label = self._emit_decision(tid, state)
        if label is not None:
            if self.placement is not None and state.zone is not Zone.PLACED:
                # 認出是什麼和加入購物車分開（決策 #2）：還沒放下就先掛起
                if state.pending_label is None:
                    state.pending_label = label
                    state.pending_since = time.monotonic()
                    state.pending_frame = frame_id
                return
            state.emitted = True
            state.settled_label = label
            # 去重依軌跡來源（決策 #14，暫定）：從籃外經過籃框進來的，一定是新放進來
            # 的一件，跳過去重；籃內出生的（撥動換 ID、手遮住斷軌）才比對
            via_rim = self.placement is not None and state.entered_via_rim
            dup = None if via_rim else self._find_duplicate(label, state)
            if dup is not None:
                state.suppressed_by = dup
                reason = "dedup" if self.placement is None else "dedup_born_inside"
                print(f"[dedup] [{tid}] {label} 與剛送出的同一件商品高度相似，抑制")
                self._record_suppressed(tid, state, label, reason, frame_id, trial)
            elif self._gate_holds(label) or self._second_unit_rechecked_away(tid, label, frame_id):
                state.count_suppressed = True
                print(f"[count] [{tid}] {label} 看得到的件數沒有比購物車多，視為同一件，不加入")
                self._note_event("visible_count_suppressed")
                self._record_suppressed(tid, state, label, "visible_count", frame_id, trial)
                self._cancel_open_removal(tid, state, label, frame_id, trial)
            else:
                self._emit_product(tid, label, state.best_scores.get(label, 0.0),
                                   state.best_emb, frame_id=frame_id,
                                   trial=trial, state=state)
            return
        if state.attempts >= self.max_samples:
            state.gave_up = True
            votes = self.temporal_filter.votes(tid)
            leader = max(votes, key=votes.get) if votes else ""
            print(f"[track] [{tid}] {state.attempts} 次嘗試仍無共識，放棄：{votes or '全部棄權'}")
            self._note_event("gave_up")
            self._record_suppressed(tid, state, leader, "gave_up", frame_id, trial)
            self._maybe_prompt_unrecognized(tid, state, frame_id, trial)

    def _on_zone_event(self, tid: int, state: _TrackState, event: Optional[str],
                       frame_id: int, trial: Dict[str, str]) -> None:
        """
        放置狀態轉換的後續處理。PLACED 的送出在 _settle 裡（同一幀稍後）。

        HELD 時離開籃框：還沒送出的話寫一列 abandoned_outside、清掉掛起的定論。
        軌跡回到 OUTSIDE、票數保留，同一個 ID 再放回來會重新走一次放下確認
        。
        """
        if event in (placement_fsm.ABANDONED, placement_fsm.LEFT) and self._inherited(state):
            self._bind_inherited(state)
            self._maybe_prompt_removal(tid, state, frame_id, trial)
            return
        if event == placement_fsm.ABANDONED:
            if state.settled:
                return
            votes = self.temporal_filter.votes(tid)
            label = state.pending_label or (max(votes, key=votes.get) if votes else "")
            print(f"[place] [{tid}] 還在手上就離開籃框，不送出：{label or '尚無定論'}")
            self._note_event("abandoned_outside")
            self._record_suppressed(tid, state, label, "abandoned_outside", frame_id, trial)
            state.pending_label = None
            state.pending_since = None
        elif event == placement_fsm.PLACED_EVENT:
            # 參考特徵多半取自拿在手上的時候。放下之後姿勢、遮擋都變了，同一件商品的
            # 外觀可能掉到 TRACK_APPEARANCE_MIN 以下，被當成 ID 交換又加一次。
            # 已有定論的軌跡，這一幀就做一次外觀確認，把參考換成放下後的樣子
            if state.settled or state.pending_label is not None:
                state.refresh_ref = True
                state.last_verified_frame = frame_id - self.verify_every
            if state.gave_up:
                # 拿在手上時就放棄了，放下這一刻才算「籃子裡有一件認不出來的東西」
                self._maybe_prompt_unrecognized(tid, state, frame_id, trial)
            if state.removal_event_id is not None:
                # 拿出去又放回來：收回還沒回答的提示
                self._send_prompt("ai_possible_removal_cancel", "removal_cancel", tid, state,
                                  frame_id, trial, ref_event_id=state.removal_event_id)
                self._forget_open_removal(state.settled_label, state.removal_event_id)
                state.removal_event_id = None
        elif event == placement_fsm.LEFT:
            self._note_event("left_after_placed")
            self._maybe_prompt_removal(tid, state, frame_id, trial)
        elif event == placement_fsm.STAYED:
            # 沒碰手出框，維持 PLACED。印一行，實機查得到被擋住的次數
            self._note_event("placed_stayed_without_contact")
            print(f"[place] [{tid}] {self._cart_label(state) or '尚無定論'} 沒碰手卻出框，"
                  f"當成被擋住，維持放好（rim={state.last_rim_ratio:.2f}）")

    def _maybe_prompt_removal(self, tid: int, state: _TrackState, frame_id: int,
                              trial: Dict[str, str]) -> None:
        """
        已加入購物車的商品被手拿出籃框：提示顧客確認，**不自動扣除**。

        撥動、翻面、手伸進去拿別的東西都可能讓商品短暫離開籃框，自動扣會扣錯。
        離開前沒碰過手的不提示，多半是偵測抖動或籃子被推動。
        """
        if not self._in_cart(state) or state.removal_event_id is not None:
            return                      # 沒有真的加入購物車（被去重擋下、放棄）
        if frame_id - state.last_contact_frame > self.placement.removal_contact_frames:
            self._note_event("left_without_contact")
            self._log_removal_skip(tid, state, frame_id, "離開籃框前沒碰到籃框內的手")
            return
        label = self._cart_label(state)
        delay = self.placement.removal_left_delay_frames
        if delay > 0 and tid not in self._pending_left:
            # 拿起來換位置也會出框。等一下，同款放回籃內就不提示
            print(f"[removal] [{tid}] {label} 離開籃框（frame {frame_id}，距上次碰手 "
                  f"{frame_id - state.last_contact_frame} 幀，rim={state.last_rim_ratio:.2f}），"
                  f"等 {delay} 幀看是不是換位置")
            self._pending_left[tid] = (state, frame_id + delay, trial, frame_id)
            return
        self._send_left_removal(tid, state, frame_id, trial)

    def _send_left_removal(self, tid: int, state: _TrackState, frame_id: int,
                           trial: Dict[str, str]) -> None:
        label = self._cart_label(state)
        print(f"[removal] [{tid}] {label} 離開籃框（frame {frame_id}，距上次碰手 "
              f"{frame_id - state.last_contact_frame} 幀，rim={state.last_rim_ratio:.2f}，"
              f"看得到 {self._visible.stable(label)}、購物車 {self._counted(label)}），送取出提示")
        state.removal_event_id = self._send_prompt(
            "ai_possible_removal", "removal", tid, state, frame_id, trial)
        self._open_removals.setdefault(state.settled_label, []).append(state.removal_event_id)

    def _flush_pending_left(self, frame_id: int) -> None:
        """
        出框後等 removal_left_delay_frames。這段時間放回籃內（同一條軌跡回到
        PLACED、或同款購物車的件數都看得到）就是換位置，不提示；時間到還不夠才提示。
        """
        for tid, (state, due, trial, start) in list(self._pending_left.items()):
            label = self._cart_label(state)
            if state.removal_event_id is not None or not self._in_cart(state):
                del self._pending_left[tid]
            elif state.zone is Zone.PLACED:
                del self._pending_left[tid]
                print(f"[removal] [{tid}] {label} 又放回籃內，當成換位置，不提示")
                self._note_event("left_put_back")
            elif frame_id >= due and frame_id - self._last_hand_frame >= self.placement.removal_grace_frames:
                # 手還在籃子上方就不判斷。拿著商品移動、手掃過去時，
                # 商品被推出籃框又換了新 ID，新 ID 還沒投完票，「看得到 0 件」就誤跳。
                # 手離開後再等 removal_grace_frames，真的拿走時晚約 1 秒提示
                pl = self.placement
                if pl.left_wait_voting_frames > 0 and self._new_track_voting(start):
                    # 放牛奶糖時豆漿被擠出框又換了新 ID，新 ID 還在投票
                    #（還沒有標籤）就判「看得到 0 件」。先等它投完，最多 left_wait_voting_frames
                    ready = self._pending_ready.setdefault(tid, frame_id)
                    if frame_id - ready < pl.left_wait_voting_frames:
                        continue
                del self._pending_left[tid]
                self._pending_ready.pop(tid, None)
                if self._count_gate_on and self._all_counted_visible(label, now=pl.left_check_now_visible):
                    print(f"[removal] [{tid}] {label} 購物車件數都看得到，當成換位置，不提示")
                    self._note_event("left_all_visible")
                    state.vanish_handled = state.last_seen_frame
                    continue
                self._send_left_removal(tid, state, frame_id, trial)

    def _log_removal_skip(self, tid: int, state: _TrackState, frame_id: int,
                          reason: str) -> None:
        """
        購物車裡的商品被拿走的跡象出現了，卻沒有送取出提示，印一行留紀錄。

        只印 log，不影響任何判斷。被擋下的分支如果只累計計數、不印 log，
        事後查不到是哪一條擋下了提示（例如透明瓶拿出去沒提示）。
        """
        since = frame_id - state.last_contact_frame
        contact = "從未碰到手" if state.last_contact_frame < 0 else f"距上次碰手 {since} 幀"
        print(f"[removal-skip] [{tid}] {self._cart_label(state)} {reason}，不提示"
              f"（{contact}，上限 {self.placement.removal_contact_frames}；"
              f"zone={state.zone.value}）")

    def _log_vanished_skip(self, tid: int, state: _TrackState, frame_id: int,
                           seen) -> None:
        """
        購物車裡的商品消失超過 removal_grace_frames，卻沒進入消失判斷。
        每次消失只印一次；短暫被擋住（沒超過 grace 就回來）不印，擠的時候才不洗版。
        """
        pl = self.placement
        if (tid in seen or tid in self._vanished or state.last_xyxy is None
                or state.vanish_handled == state.last_seen_frame
                or state.removal_event_id is not None
                or not (self._inherited(state)
                        or (state.emitted and self._in_cart(state)))
                or frame_id - state.last_seen_frame < pl.removal_grace_frames):
            return
        key = (tid, state.last_seen_frame)
        if key in self._skip_logged:
            return
        self._skip_logged.add(key)
        if not (self._inherited(state) or state.zone is Zone.PLACED):
            reason = "在籃外消失"
        else:
            reason = "消失前沒碰到籃框內的手"
        self._log_removal_skip(tid, state, state.last_seen_frame, reason)

    def _check_vanished(self, frame: np.ndarray, frame_id: int, seen, tracked) -> None:
        """
        取出提示的第二種觸發：已加入、已放下的商品在碰到手之後
        消失，手離開籃框、再等 removal_grace_frames 都沒回來，就提示。

        商品被整個握住時 YOLO 常常完全偵測不到，軌跡直接消失、不會
        「離開籃框」，只靠第一種觸發就不會提示。
        同 ID 回來、或新軌跡出現在原位置附近（撥動換 ID），就不提示。
        """
        pl = self.placement
        fh, fw = frame.shape[:2]
        geom = self._geometry(frame.shape)
        hands = geom.hands_in_rim(placement_fsm.detection_masks(self.frame_hands, fh, fw))
        if hands:
            self._last_hand_frame = frame_id
            self._contact_after_vanish(hands, geom, seen, frame_id, fh, fw)

        for tid, state in self._tracks.items():
            # 已加入的商品最後在籃框外被看到，消失就是被拿走了，不要求碰過手
            # （從籃旁拿走時手在籃框外，碰手算不到； 機制 1）
            # 只算整件出框的（rim 不超過 vanish_outside_rim_max），擠出一半被擋住的不算
            # 水拿到籃旁時軌跡被重設、只「接手」了水，籃外消失也要問
            outside = (pl.vanish_outside_prompt and state.last_seen_outside
                       and state.last_rim_ratio <= pl.vanish_outside_rim_max
                       and ((state.emitted and self._in_cart(state))
                            or (pl.vanish_outside_inherited and self._inherited(state))))
            normal = ((self._inherited(state)
                       or (state.zone is Zone.PLACED and self._in_cart(state)))
                      and state.last_seen_frame - state.last_contact_frame
                      <= pl.removal_contact_frames)
            if (tid in seen or tid in self._vanished or state.last_xyxy is None
                    or state.vanish_handled == state.last_seen_frame
                    or state.removal_event_id is not None or tid in self._pending_left
                    or not (outside or normal)):
                self._log_vanished_skip(tid, state, frame_id, seen)
                continue
            trial = self.trials.fields_for_row() if self.trials is not None else {}
            self._vanished[tid] = _Vanished(tid, state, state.last_seen_frame,
                                            state.last_xyxy, trial,
                                            only_outside=outside and not normal)

        for tid, v in list(self._vanished.items()):
            if tid in seen:
                del self._vanished[tid]          # 只是被手擋住，同一條軌跡回來了
                continue
            label = self._cart_label(v.state)
            successor, waiting = (self._reappeared(v, tracked, frame_id) if tracked is not None
                                  else (None, False))
            if waiting:
                continue                         # 原位置有新軌跡，還沒取樣，下一幀再比外觀
            if successor is not None:
                print(f"[place] [{tid}] 消失的 {label} 在原位置附近又出現，不提示")
                self._note_event("vanished_reappeared")
                v.state.vanish_handled = v.last_seen_frame
                if self._count_gate_on:
                    self._hand_back_inherited(successor, label, tid, frame_id)
                    successor.inherited_label = label
                    successor.inherited_manual = v.state.manual_lineage
                del self._vanished[tid]
                continue
            grace = pl.removal_grace_frames + (pl.vanish_outside_extra_frames
                                               if v.only_outside else 0)
            if frame_id - max(self._last_hand_frame, v.last_seen_frame) < grace:
                continue
            if pl.vanish_need_drop and not v.only_outside and self._visit.active:
                continue                         # 乙：手剛離開，件數還沒穩定（多等 covisible_frames）
            del self._vanished[tid]
            if self._all_counted_visible(label):
                # 新軌跡在別的位置接手、或這件被另一件蓋住：購物車有的都看得到，沒有東西被拿走
                print(f"[place] [{tid}] 消失的 {label} 購物車件數都看得到，不提示")
                self._note_event("vanished_all_visible")
                v.state.vanish_handled = v.last_seen_frame
                continue
            if not v.only_outside and self._vanish_held(tid, v, label, seen, frame_id):
                v.state.vanish_handled = v.last_seen_frame
                continue
            if self._inherited(v.state):
                self._bind_inherited(v.state)
            if v.state.removal_event_id is None:
                self._note_event("removal_vanished")
                if v.only_outside:
                    self._note_event("removal_vanished_outside")
                    print(f"[place] [{tid}] {label} 在籃外消失（rim={v.state.last_rim_ratio:.2f}），"
                          f"送取出提示")
                else:
                    # 送出的原因要查得到
                    print(f"[removal] [{tid}] {label} 碰手後消失沒回來（frame {frame_id}，"
                          f"消失 {frame_id - v.last_seen_frame} 幀，看得到 "
                          f"{self._visible.stable(label)}、購物車 {self._counted(label)}），送取出提示")
                v.state.removal_event_id = self._send_prompt(
                    "ai_possible_removal", "removal", tid, v.state, frame_id, v.trial)
                self._open_removals.setdefault(v.state.settled_label, []).append(
                    v.state.removal_event_id)

        self._check_unclaimed(frame_id, seen)

    def _vanish_cover(self, v: "_Vanished", seen) -> Tuple[float, List[Tuple[int, float]]]:
        """
        消失那件最後的框，被籃內看得到的其他商品的框蓋住多少（交集 ÷ 消失那件的框面積）。
        回傳 (合計比例, [(軌跡, 單獨比例)])。用框不用 mask：消失那件沒有留 mask。
        """
        x1, y1, x2, y2 = (float(c) for c in v.xyxy)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area <= 0:
            return 0.0, []
        ox, oy = int(np.floor(x1)), int(np.floor(y1))
        w, h = int(np.ceil(x2)) - ox, int(np.ceil(y2)) - oy
        union = np.zeros((max(h, 1), max(w, 1)), dtype=bool)
        parts: List[Tuple[int, float]] = []
        for t in seen:
            st = self._tracks.get(t)
            if (t == v.tid or st is None or st.last_xyxy is None
                    or st.last_seen_frame < 0 or st.zone is Zone.OUTSIDE):
                continue
            bx1, by1, bx2, by2 = (float(c) for c in st.last_xyxy)
            ix1, iy1, ix2, iy2 = max(x1, bx1), max(y1, by1), min(x2, bx2), min(y2, by2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            parts.append((int(t), (ix2 - ix1) * (iy2 - iy1) / area))
            union[max(0, int(round(iy1)) - oy):max(0, int(round(iy2)) - oy),
                  max(0, int(round(ix1)) - ox):max(0, int(round(ix2)) - ox)] = True
        if not parts:
            return 0.0, []
        return min(1.0, float(union.sum()) / area), sorted(parts, key=lambda p: -p[1])

    def _vanish_held(self, tid: int, v: "_Vanished", label: Optional[str], seen,
                     frame_id: int) -> bool:
        """
        碰手後消失的商品，是被拿走還是被別件擋住。

        - 甲 vanish_occluded_cover：最後的框被籃內看得到的其他商品的框蓋住夠多，當成被擋住
        - 乙 vanish_need_drop：這次伸手後籃內看得到的件數沒有變少（扣掉已送的取出提示），
          當成被擋住。放一件新的、同時蓋住一件，件數不變

        不論開關都印 [removal-check]，replay 時用來量兩個判斷各擋下幾次。回傳 True＝不提示。
        """
        pl, vis = self.placement, self._visit
        cover, parts = self._vanish_cover(v, seen)
        by = "、".join(f"[{t}] {c:.2f}" for t, c in parts[:3]) or "無"
        print(f"[removal-check] [{tid}] {label} frame {frame_id} 消失 {frame_id - v.last_seen_frame} 幀："
              f"框被蓋住 {cover:.2f}（{by}）；伸手 {vis.before} → {vis.after}"
              f"{'（還沒穩定）' if vis.active else ''}、已提示 {vis.removals}、少 {vis.deficit}")
        if pl.vanish_occluded_cover > 0 and cover >= pl.vanish_occluded_cover:
            print(f"[removal-skip] [{tid}] {label} 最後的框被籃內其他商品蓋住 {cover:.2f}"
                  f"（≥ {pl.vanish_occluded_cover:.2f}），當成被擋住，不提示")
            self._note_event("vanish_held_occluded")
            return True
        if pl.vanish_need_drop and not vis.active and vis.deficit <= 0:
            print(f"[removal-skip] [{tid}] {label} 這次伸手後看得到的件數沒有少"
                  f"（{vis.before} → {vis.after}、已提示 {vis.removals}），當成被擋住，不提示")
            self._note_event("vanish_held_no_drop")
            return True
        return False

    def _hand_back_inherited(self, successor: _TrackState, label: Optional[str],
                             tid: int, frame_id: int) -> None:
        """
        還沒定論的軌跡已經接手了購物車裡的 A，現在又要接手 B。inherited_label
        只有一格，A 會被蓋掉、從此沒有軌跡代表（例如接手水之後又接手鮮奶，水拿走就沒有提示）。
        蓋掉之前把 A 掛回待認領。
        """
        old = successor.inherited_label
        if (not self.placement.orphan_prompt or successor.emitted or old is None
                or old == label or self._counted(old) == 0):
            return
        self._unclaimed.append(_Unclaimed(old, frame_id, tid))
        print(f"[orphan] 接手 {old} 的軌跡又接手 {label}，{old} 掛回待認領"
              f"（購物車 {self._counted(old)} 件）")
        self._note_event("orphan_unclaimed")

    def _track_visit(self, frame_id: int, seen) -> None:
        """記下每次伸手前後籃內看得到幾件（有沒有標籤都算，籃框外的不算）。"""
        pl, v = self.placement, self._visit
        n = sum(1 for t in seen
                if t in self._tracks and self._tracks[t].zone is not Zone.OUTSIDE)
        if frame_id - self._last_hand_frame < pl.removal_grace_frames:
            if not v.active:
                v.active = True
                v.before = max(v.quiet, default=0)
                v.after = None
                v.removals = 0
            v.quiet.clear()
            return
        v.quiet.append(n)
        while len(v.quiet) > pl.covisible_frames:
            v.quiet.popleft()
        if v.active and len(v.quiet) >= pl.covisible_frames:
            v.active = False
            v.after = max(v.quiet)
            print(f"[visit] frame {frame_id} 伸手前 {v.before} → 後 {v.after} 件，"
                  f"已提示 {v.removals}、少 {v.deficit}")

    def _check_unclaimed(self, frame_id: int, seen) -> None:
        """
        接手購物車商品的軌跡定論成別的商品，原本那件掛回待認領。

        - 同款看得到的件數不少於購物車：每件都有軌跡代表，認領完成
        - 手進過籃框、離開後 removal_grace_frames 幀同款仍不夠：送這件的取出提示。之後
          新軌跡被件數判斷認回同款，照 _cancel_open_removal 收回
        - 籃內還有沒標籤、已放好的軌跡（還在投票、放棄），或看得到同款但件數還沒穩定時
          先不送：可能就是它
        """
        pl = self.placement
        # 消失那條的乙也用伸手前後的件數，不論待認領開不開都要記
        self._track_visit(frame_id, seen)
        if not (self._count_gate_on and pl.orphan_prompt):
            return
        for tid, state in self._tracks.items():
            inherited = state.inherited_label
            if inherited is None or not state.emitted:
                continue
            state.inherited_label = None
            if state.settled_label == inherited:
                continue
            self._unclaimed.append(_Unclaimed(inherited, frame_id, tid))
            print(f"[orphan] [{tid}] 接手 {inherited} 的軌跡定論成 {state.settled_label}，"
                  f"{inherited} 掛回待認領（購物車 {self._counted(inherited)} 件）")
            self._note_event("orphan_unclaimed")
        if not self._unclaimed:
            return
        inside = [st for t, st in self._tracks.items()
                  if t in seen and st.zone is not Zone.OUTSIDE]
        unlabeled = any(st.settled_label is None and st.pending_label is None
                        and st.zone is Zone.PLACED for st in inside)
        for u in list(self._unclaimed):
            counted = self._counted(u.label)
            if counted == 0:
                self._unclaimed.remove(u)       # 購物車沒有這款了（取出確認、結帳、換顧客）
                continue
            if self._visible.stable(u.label) >= counted:
                print(f"[orphan] {u.label} 購物車件數都看得到，認領完成")
                self._note_event("orphan_claimed")
                self._unclaimed.remove(u)
                continue
            same_seen = any((st.settled_label or st.pending_label) == u.label for st in inside)
            if (u.event_id is not None or unlabeled or same_seen
                    or self._last_hand_frame <= u.since_frame
                    or frame_id - self._last_hand_frame < pl.removal_grace_frames):
                continue
            if pl.orphan_need_drop:
                if self._visit.active:
                    continue                    # 手剛離開，件數還沒穩定
                if self._visit.deficit <= 0:
                    if not u.held_logged:
                        u.held_logged = True
                        print(f"[orphan] {u.label} 沒有軌跡代表，但這次伸手後看得到的件數沒有少"
                              f"（{self._visit.before} → {self._visit.after}、已提示 "
                              f"{self._visit.removals}），當成被擋住，不提示")
                        self._note_event("orphan_held_no_drop")
                    continue
            trial = self.trials.fields_for_row() if self.trials is not None else {}
            proxy = _TrackState(emitted=True, settled_label=u.label)
            print(f"[orphan] {u.label} 沒有軌跡代表，手離開後同款不夠（看得到 "
                  f"{self._visible.stable(u.label)}、購物車 {counted}），送取出提示")
            self._note_event("removal_orphan")
            u.event_id = self._send_prompt("ai_possible_removal", "removal", u.from_tid,
                                           proxy, frame_id, trial)
            self._open_removals.setdefault(u.label, []).append(u.event_id)

    def _contact_after_vanish(self, hands, geom, seen, frame_id: int, fh: int, fw: int) -> None:
        """
        手伸進來拿的那一刻商品就偵測不到，手和商品沒有
        任何一幀重疊，消失前算不到碰手，`_check_vanished` 就不提示。

        已加入、放好的商品消失後 vanish_hand_frames 幀內，籃框內的手碰到它最後的框，算它
        消失時碰過手，之後照一般的消失流程：等手離開再等 grace，期間原軌跡回來、或新軌跡
        在原位置附近出現（手只是經過、擋住）都不提示。
        """
        pl = self.placement
        if pl.vanish_hand_frames <= 0:
            return
        for tid, state in self._tracks.items():
            if (tid in seen or state.last_xyxy is None
                    or frame_id - state.last_seen_frame > pl.vanish_hand_frames
                    or state.last_seen_frame - state.last_contact_frame <= pl.removal_contact_frames
                    or state.removal_event_id is not None
                    or not (self._inherited(state)
                            or (state.zone is Zone.PLACED and self._in_cart(state)))):
                continue
            box = placement_fsm.box_mask(state.last_xyxy, fh, fw)
            if hand_contact(box, hands, geom.dilate_px) < pl.contact_min:
                continue
            state.last_contact_frame = state.last_seen_frame
            self._note_event("vanish_hand_contact")
            print(f"[place] [{tid}] {self._cart_label(state)} 消失後手碰到它最後的位置，"
                  f"算碰過手（消失 {frame_id - state.last_seen_frame} 幀）")

    def _reappeared(self, v: "_Vanished", tracked,
                    frame_id: int) -> Tuple[Optional[_TrackState], bool]:
        """
        消失之後才出生的軌跡，框和消失前的框重疊夠多，就是它接手了。回傳 (接手的軌跡, 還在等)。

        例如被拿走的水平躺在前面，後面的米漿剛好換了
        新 ID、框和水的框重疊，就會被當成「水又出現」。reappear_check_appearance 開啟時還要
        外觀像：新軌跡第一次取樣的特徵和消失那件低於 ID 交換的門檻，就不算。新軌跡還沒
        取樣時先等（最多 reappear_wait_frames 幀），等不到就不算。
        """
        pl = self.placement
        ref = v.state.best_emb if v.state.best_emb is not None else v.state.last_emb
        waiting = False
        for i, t in enumerate(tracked.tracker_id):
            st = self._tracks.get(int(t))
            if st is None or st.first_seen_frame <= v.last_seen_frame:
                continue
            if _iou(tracked.xyxy[i], v.xyxy) < pl.removal_reappear_iou:
                continue
            if not pl.reappear_check_appearance or ref is None:
                return st, False
            if st.last_emb is None:
                if frame_id - st.first_seen_frame < pl.reappear_wait_frames:
                    waiting = True
                continue
            sim = float(st.last_emb @ ref)
            if sim >= self.track_appearance_min:
                return st, False
            if not st.reappear_rejected_logged:
                st.reappear_rejected_logged = True
                print(f"[place] [{int(t)}] 在消失的 {self._cart_label(v.state)}（[{v.tid}]）原位置出現，"
                      f"但外觀不像（{sim:.2f}），不算又出現")
                self._note_event("reappear_rejected_appearance")
        return None, waiting

    def _maybe_prompt_unrecognized(self, tid: int, state: _TrackState, frame_id: int,
                                   trial: Dict[str, str]) -> None:
        """
        籃子裡有一件認不出來的東西：請顧客手動加入。

        只在 PLACED 提示：OUTSIDE／HELD 也提示的話，hover、outside 會變成一連串提示。
        「認不出來」＝投票以放棄收尾，涵蓋 MIN_VOTE_SHARE 不足（開放集拒絕）——比例
        不夠時 _emit_decision 不會送出，嘗試用完就走到放棄。每個 tracker ID 最多一次。
        """
        if (self.placement is None or state.zone is not Zone.PLACED
                or not state.gave_up or tid in self._unrecognized):
            return
        if self._absorb_gave_up(tid, state, frame_id, trial):
            return
        top, score = state.top_raw
        votes = self.temporal_filter.votes(tid)
        info = PRODUCT_MAP.get(top, {})
        self._unrecognized[tid] = self._send_prompt(
            "ai_unrecognized_item", "unrecognized", tid, state, frame_id, trial,
            label=top, extra={
                # 有票但沒共識 vs 全部棄權（相似度不夠），dashboard 不用分，紀錄要分
                "reason": "no_consensus" if votes else "low_similarity",
                "top_label": top, "top_score": round(score, 4),
                "top_db_key": info.get("db_key", ""),
                "top_display": info.get("display", top),
            })

    @property
    def _count_gate_on(self) -> bool:
        return self.placement is not None and self.placement.visible_count_gate

    def _counted(self, label: str) -> int:
        return self.cart_ledger.count(PRODUCT_MAP.get(label, {}).get("db_key", label))

    def _second_unit_rechecked_away(self, tid: int, label: str, frame_id: int) -> bool:
        """
        購物車已經有這款、新軌跡又要加一件：畫面上掛這個標籤的框各重新辨識一次，真的比購物車
        多才加入。撥動時米漿、豆漿的軌跡互相跳，豆漿的軌跡一度
        被顏色判成米漿、跳回去後標籤還掛著米漿，新出現的米漿就被當成第二盒加入。
        和補送前重新確認同一個開關（count_release_trusted）。回傳 True＝當成同一件、不加入。
        """
        ctx = getattr(self, "_frame_ctx", None)
        if (not self._count_gate_on or not self.placement.count_release_trusted or ctx is None
                or self._counted(label) == 0):
            return False
        frame, tracked, tids = ctx
        n, seen_as = self._recheck_count(tid, label, tids, frame, tracked, tids, trusted_only=False)
        if n > self._counted(label):
            return False
        self._note_event("add_recheck_failed")
        print(f"[count] [{tid}] 加入前重新確認：只有 {n} 件是 {label}、購物車 {self._counted(label)} 件"
              f"（frame {frame_id}，{' '.join(seen_as)}）")
        return True

    def _gate_holds(self, label: str) -> bool:
        return self._count_gate_on and gate_holds(self._counted(label), self._visible.stable(label))

    def _in_cart(self, state: _TrackState) -> bool:
        """
        這條軌跡是不是購物車裡的一件，拿出來要問。

        開了件數判斷時以購物車副本為準：被去重擋下的是「和已加入的是同一件」，算在裡面；
        購物車已經沒有這款（取出確認、結帳、換顧客）就沒有東西可以問，問了新顧客按確認只會
        失敗。沒開判斷時照舊：去重擋下的當成沒有加入。
        """
        if not state.emitted or state.settled_label not in PRODUCT_MAP:
            return False
        if self._count_gate_on:
            return self._counted(state.settled_label) > 0
        return state.suppressed_by is None

    def _inherited(self, state: _TrackState) -> bool:
        """還沒有自己的定論，但接手了購物車裡的商品。"""
        return (self._count_gate_on and not state.emitted
                and state.inherited_label is not None
                and self._counted(state.inherited_label) > 0)

    def _cart_label(self, state: _TrackState) -> Optional[str]:
        return state.settled_label if state.emitted else state.inherited_label

    def _bind_inherited(self, state: _TrackState) -> None:
        """被拿走了才綁：放回來還是它自己投票，換了別的商品才收得到錢。"""
        state.emitted = True
        state.gave_up = False
        state.settled_label = state.inherited_label
        state.count_suppressed = True
        state.pending_label = None
        state.pending_since = None
        self._note_event("inherited_removal")

    def _all_counted_visible(self, label: Optional[str], now: bool = False) -> bool:
        """
        購物車裡這款的件數都看得到。now=True 時，這一幀已經有標籤的也算（不等連續幾幀）：
        否則商品換了新 ID、已經認出來，但連續幀數還沒累積夠，就會被當成看不到。
        """
        if not self._count_gate_on or not label:
            return False
        counted = self._counted(label)
        visible = self._visible.stable(label)
        if now:
            visible = max(visible, getattr(self, "_visible_now", {}).get(label, 0))
        return counted > 0 and visible >= counted

    def _new_track_voting(self, since: int) -> bool:
        """籃內有 since 之後才出現、還在投票（沒有標籤、沒有放棄）的軌跡。"""
        for t in getattr(self, "_seen_now", ()):
            st = self._tracks.get(t)
            if (st is not None and st.first_seen_frame >= since and st.zone is not Zone.OUTSIDE
                    and not st.settled and st.pending_label is None):
                return True
        return False

    def _forget_open_removal(self, label: Optional[str], event_id: str) -> None:
        ids = self._open_removals.get(label or "", [])
        if event_id in ids:
            ids.remove(event_id)

    def _cancel_open_removal(self, tid: int, state: _TrackState, label: str,
                             frame_id: int, trial: Dict[str, str]) -> None:
        """
        放回來的是同一件：收回還沒回答的取出提示（測試 C）。

        視覺端不知道提示答了沒，清單裡可能有答過的舊 id。最新的那個才可能還開著，收回答過的無害。

        發出提示的那條軌跡這一幀還看得到、而且在籃框外，新軌跡就不可能是它放回來的
        （別的東西被認成同款、或同一件的殘影）。這時不收回，否則拿出去的商品照樣收錢。
        """
        ids = self._open_removals.get(label)
        if not ids:
            return
        owner = next((s for s in self._tracks.values()
                      if s is not state and s.removal_event_id == ids[-1]), None)
        if (owner is not None and owner.last_seen_frame == frame_id
                and owner.zone is Zone.OUTSIDE):
            print(f"[place] [{tid}] {label} 的取出提示不收回：拿出去的那件還在籃外看得到")
            self._note_event("removal_cancel_skipped_owner_outside")
            return
        event_id = ids.pop()
        if owner is not None:
            owner.removal_event_id = None   # 已經收回，放下時不用再收回一次
            # 發出提示的軌跡已經消失的話，這次消失算處理完了。否則它沒有
            # removal_event_id、grace 又早就過了，_check_vanished 同一幀就重送
            owner.vanish_handled = owner.last_seen_frame
        self._send_prompt("ai_possible_removal_cancel", "removal_cancel", tid, state,
                          frame_id, trial, ref_event_id=event_id, label=label)

    def _drop_stale_removals(self) -> None:
        """購物車沒有這款了（取出確認、結帳、換顧客），它的取出提示沒有東西可以收回。"""
        for label in list(self._open_removals):
            if self._counted(label) == 0:
                del self._open_removals[label]

    def _absorb_gave_up(self, tid: int, state: _TrackState, frame_id: int,
                        trial: Dict[str, str]) -> bool:
        """
        認不出來，但最像的商品購物車裡已經有、而且看得到的沒有比較多：多半是翻面、放回來的
        同一件。不跳手動加入，否則顧客照提示再加一次就多收。

        代價：別的商品剛好最像購物車裡的那一款時不會提示，算少收。
        """
        if not self._count_gate_on:
            return False
        # 最像的那款；不行的話試它接手的那件（手動加入的商品翻面後重新辨識，
        # 水、牛奶糖常常又認不出來，最像的不一定是它，不能再跳一次讓顧客加第二次）
        # 接手的標籤只認手動加入的那件（見 inherited_manual）
        inherited = state.inherited_label if state.inherited_manual else None
        label = next((c for c in (state.top_raw[0], inherited)
                      if c in PRODUCT_MAP
                      and gate_holds(self._counted(c), self._visible.stable(c) + 1)), None)
        recent = False
        recent_label = (self._manual_recent_match(state.top_raw[0], frame_id)
                        if label is None else None)
        if recent_label is not None:
            # 手動加入後同一件的編號和別件互換，手動加入的標籤跟著跑到
            # 別件上，看得到的件數就「夠了」，同一件放棄時又跳一次 → 顧客照做多收。最像的
            # 那款剛手動加入過，就當成那一件。代價：這段時間內真的放第二件同款會漏加
            label, recent = recent_label, True
        if label is None:
            return False
        state.gave_up = False
        state.emitted = True
        state.settled_label = label
        state.count_suppressed = True
        state.absorbed = True
        # 用手動加入那件的標籤吸收的，下次再被接手時同樣可以吸收
        state.manual_lineage = recent or (label == state.inherited_label and state.inherited_manual)
        if recent:
            near = "" if label == state.top_raw[0] else f"（最像 {state.top_raw[0]}，同一組）"
            print(f"[count] [{tid}] 認不出來但最像剛手動加入的 {label}{near}，視為同一件，不提示")
            self._note_event("manual_recent_absorbed")
        else:
            print(f"[count] [{tid}] 認不出來但最像購物車裡的 {label}，視為同一件，不提示")
        self._note_event("visible_count_absorbed")
        self._record_suppressed(tid, state, label, "visible_count", frame_id, trial)
        self._cancel_open_removal(tid, state, label, frame_id, trial)
        return True

    def _manual_recent_holds(self, label: str, frame_id: int) -> bool:
        """label 在 manual_recent_absorb_frames 幀內手動加入過，而且購物車裡還有。"""
        window = self.placement.manual_recent_absorb_frames
        added = self._manual_recent.get(label)
        return (window > 0 and added is not None and frame_id - added <= window
                and self._counted(label) > 0)

    def _manual_recent_match(self, top: str, frame_id: int) -> Optional[str]:
        """
        最像 top 的這件，是不是剛手動加入的那件：同一款，或同一組互相認錯的另一款
        。回傳手動加入的標籤，沒有就是 None。
        """
        if self._manual_recent_holds(top, frame_id):
            return top
        for group in self.placement.manual_recent_groups:
            if top in group:
                for label in group:
                    if self._manual_recent_holds(label, frame_id):
                        return label
        return None

    def _update_visible(self, seen) -> None:
        """這一幀每個標籤看得到幾件。沒有標籤（放棄、還在投票）和籃框外的不算。"""
        boxes: Dict[str, List[np.ndarray]] = {}
        trusted: Dict[str, List[np.ndarray]] = {}
        members: Dict[str, List[str]] = {}
        for tid in seen:
            st = self._tracks.get(tid)
            label = st and (st.settled_label or st.pending_label)
            if label and st.zone is not Zone.OUTSIDE and st.last_xyxy is not None:
                boxes.setdefault(label, []).append(st.last_xyxy)
                ok = self._trusted_for_release(st)
                if ok:
                    trusted.setdefault(label, []).append(st.last_xyxy)
                members.setdefault(label, []).append(
                    self._describe_counted(tid, st) + ("" if ok else "(不算)"))
        overlap = self.placement.covisible_overlap
        self._visible.update({label: count_objects(b, overlap) for label, b in boxes.items()})
        self._visible_now = {label: count_objects(b, overlap) for label, b in boxes.items()}
        self._seen_now = tuple(seen)
        self._visible_trusted.update({label: count_objects(b, overlap)
                                      for label, b in trusted.items()})
        # 補送時印出這一幀算進去的是哪幾條軌跡，查「同時看到 2 件」是不是真的兩件
        self._visible_members = members

    def _recheck_before_release(self, tid: int, label: str, seen, frame_id: int,
                                frame: Optional[np.ndarray], tracked, tids) -> bool:
        """
        補送前，這一幀算進去的框各重新辨識一次（含米漿豆漿顏色），真的有超過購物車的件數
        是這一款才補送。

        軌跡身上的標籤可能早就不是框裡的東西：例如掛著豆漿、框的是牛奶（拿起
        換位置時 ID 交換，外觀確認沒抓到）。補送很少發生，多跑幾次推論不影響速度。
        沒過的話，認錯的那幾條軌跡提早做外觀確認；同一款 15 幀內不再重新確認。
        """
        if (not self.placement.count_release_trusted or frame is None or tracked is None
                or tids is None):
            return True
        if frame_id < self._recheck_after.get(label, -1):
            return False
        n, seen_as = self._recheck_count(tid, label, seen, frame, tracked, tids,
                                         trusted_only=True)
        if should_release(self._counted(label), n):
            return True
        self._recheck_after[label] = frame_id + 15
        self._note_event("release_recheck_failed")
        print(f"[count] [{tid}] 補送前重新確認：只有 {n} 件是 {label}，不補送"
              f"（frame {frame_id}，{' '.join(seen_as)}）")
        return False

    def _recheck_count(self, tid: int, label: str, seen, frame: np.ndarray, tracked, tids,
                       trusted_only: bool) -> Tuple[int, List[str]]:
        """這一幀掛著 label 的框各重新辨識一次（含米漿豆漿顏色），回傳真的是 label 的件數。
        認錯的那幾條軌跡（tid 以外）提早做外觀確認。"""
        index = {t: i for i, t in enumerate(tids)}
        boxes, seen_as = [], []
        for t in seen:
            st = self._tracks.get(t)
            if (st is None or (st.settled_label or st.pending_label) != label
                    or st.zone is Zone.OUTSIDE or t not in index
                    or (trusted_only and not self._trusted_for_release(st))):
                continue
            i = index[t]
            mask = tracked.mask[i] if tracked.mask is not None else None
            crop = self._crop_object(frame, tracked.xyxy[i], mask, padding=self.crop_padding)
            now = "?"
            if crop is not None:
                got, score, margin, _, stats = self._classify(crop)
                got, score, abstain = self._pair_color_vote(got, score, stats, frame, tracked, i,
                                                            None)
                ok = (score >= self.threshold and margin >= self.margin_threshold
                      and not abstain)
                now = got if ok else f"{got}?"
                if ok and got == label:
                    boxes.append(tracked.xyxy[i])
                elif t != tid:
                    st.last_verified_frame = -10_000     # 下一次就做外觀確認
            seen_as.append(f"[{t}]{now}")
        return count_objects(boxes, self.placement.covisible_overlap), seen_as

    def _recheck_open_removals(self, seen, frame_id: int, trial: Dict[str, str],
                               frame: Optional[np.ndarray], tracked, tids) -> None:
        """
        取出提示開著時，定期把籃內已放好的框各重新辨識一次（含米漿豆漿顏色），這款的件數
        連續 removal_recheck_hits 次都不少於購物車就收回。

        換位置時軌跡可能互換：牛奶的框掛著豆漿的標籤，牛奶變成沒有軌跡代表、送出取出提示。
        重新辨識早就認出那個框是牛奶，提示卻要等牛奶換到新軌跡、投完票才收回，可能掛上
        二十幾秒；顧客照提示按確認就少收一件。

        標籤不看軌跡身上掛的（那正是錯的地方），每個已放好的框都重新辨識。發出提示的那件
        還在籃外看得到時照樣不收回（_cancel_open_removal）。
        """
        pl = self.placement
        if pl is None or pl.removal_recheck_frames <= 0 or frame is None or tracked is None \
                or tids is None:
            return
        open_labels = [label for label, ids in self._open_removals.items() if ids]
        for label in list(self._removal_recheck):
            if label not in open_labels:
                del self._removal_recheck[label]
        if not open_labels:
            return
        index = {t: i for i, t in enumerate(tids)}
        placed = [t for t in seen if t in index and (st := self._tracks.get(t)) is not None
                  and st.zone is Zone.PLACED]
        fresh: Dict[int, Optional[str]] = {}      # 同一幀多款都要確認時，每個框只辨識一次
        for label in open_labels:
            counted = self._counted(label)
            if counted == 0:
                continue
            due, hits = self._removal_recheck.get(label, (frame_id, 0))
            if frame_id < due:
                continue
            boxes, seen_as, claim = [], [], None
            for t in placed:
                if t not in fresh:
                    i = index[t]
                    mask = tracked.mask[i] if tracked.mask is not None else None
                    crop = self._crop_object(frame, tracked.xyxy[i], mask,
                                             padding=self.crop_padding)
                    got = None
                    if crop is not None:
                        got, score, margin, _, stats = self._classify(crop)
                        got, score, abstain = self._pair_color_vote(got, score, stats, frame,
                                                                    tracked, i, None)
                        if not (score >= self.threshold and margin >= self.margin_threshold
                                and not abstain):
                            got = None
                    fresh[t] = got
                seen_as.append(f"[{t}]{fresh[t] or '?'}")
                if fresh[t] == label:
                    boxes.append(tracked.xyxy[index[t]])
                    claim = t if claim is None else claim
            n = count_objects(boxes, pl.covisible_overlap)
            hits = hits + 1 if n >= counted else 0
            self._removal_recheck[label] = (frame_id + pl.removal_recheck_frames, hits)
            print(f"[removal-recheck] {label} 提示開著：重新辨識 {n} 件、購物車 {counted} 件，"
                  f"連續 {hits} 次（frame {frame_id}，{' '.join(seen_as) or '籃內沒有已放好的框'}）")
            if hits < pl.removal_recheck_hits or claim is None:
                continue
            ids = self._open_removals.get(label, [])
            event_id = ids[-1]
            self._cancel_open_removal(claim, self._tracks[claim], label, frame_id, trial)
            if event_id in self._open_removals.get(label, []):
                continue                            # 發出提示的那件還在籃外，不收回
            print(f"[removal-recheck] {label} 重新辨識看得到購物車的件數，收回取出提示")
            self._note_event("removal_recheck_cancel")
            self._unclaimed = [u for u in self._unclaimed if u.event_id != event_id]
            del self._removal_recheck[label]

    def _trusted_for_release(self, st: _TrackState) -> bool:
        """
        補送時這個框能不能算一件。

        這幾種框不算：手上拿著、被投成同款的；ID 交換後標籤留在別的商品上、外觀確認因為剛碰過手
        延後還沒抓到的；放棄後吸收來的標籤。它們都會讓補送多加一件。
        只影響補送，擋下和取出提示照舊用全部的框。
        """
        if not self.placement.count_release_trusted:
            return True
        if st.zone is not Zone.PLACED or st.settled_label is None or st.absorbed:
            return False
        # 外觀確認關閉時沒有東西能重新確認，這一條不適用
        # 這條軌跡出現（或 ID 交換重設）之後、最後一次碰手之後，至少確認過一次外觀
        return (self.verify_every <= 0
                or st.confirmed_frame >= max(st.last_contact_frame, st.first_seen_frame))

    @staticmethod
    def _describe_counted(tid: int, st: _TrackState) -> str:
        """件數判斷算進去的一條軌跡：標籤從哪來、在哪個區、框。"""
        src = ("pending" if st.pending_label and not st.settled_label else
               "manual" if st.manual_added else
               "cnt" if st.count_suppressed else
               "emit" if st.emitted else "settled")
        x1, y1, x2, y2 = (int(v) for v in st.last_xyxy)
        return f"[{tid}]{src}/{st.zone.value}@({x1},{y1},{x2},{y2})"

    def _release_count_suppressed(self, seen, frame_id: int, trial: Dict[str, str],
                                  frame: Optional[np.ndarray] = None, tracked=None,
                                  tids=None) -> None:
        """被擋下的軌跡，後來穩定看到比購物車多的件數：真的有兩件，補送。"""
        decreased = self.cart_ledger.pop_decreased()
        if decreased:
            # 購物車變少（移除、結帳、換顧客）不是看得到的變多。這時還在籃子裡的不補送，
            # 否則結帳後留在籃內的 2 件會算給下一位顧客
            for state in self._tracks.values():
                if PRODUCT_MAP.get(state.settled_label or "", {}).get("db_key") in decreased:
                    state.count_suppressed = False
        for tid in seen:
            state = self._tracks.get(tid)
            if state is None or not state.count_suppressed:
                continue
            label = state.settled_label
            visible = self._visible_trusted.stable(label)
            if (should_release(self._counted(label), visible)
                    and self._trusted_for_release(state)
                    and self._recheck_before_release(tid, label, seen, frame_id, frame,
                                                     tracked, tids)):
                state.count_suppressed = False
                members = getattr(self, "_visible_members", {}).get(label, [])
                print(f"[count] [{tid}] 同時看到 {visible} 件 {label}，補送"
                      f"（frame {frame_id}，這一幀算進去的：{' '.join(members)}）")
                self._note_event("visible_count_released")
                self._emit_product(tid, label, state.best_scores.get(label, 0.0),
                                   state.best_emb, frame_id=frame_id,
                                   trial=trial, state=state)

    def reset_cart_ledger(self) -> None:
        """replay 每段是獨立的一次購物。"""
        self.cart_ledger.clear()
        self._visible.clear()
        self._visible_trusted.clear()
        self._recheck_after.clear()
        self._pending_left.clear()
        self._pending_ready.clear()
        self._open_removals.clear()
        self._unclaimed.clear()
        self._manual_recent.clear()
        self._removal_recheck.clear()
        self._visit = _HandVisit()

    def note_manual_add(self, event_id: str, db_key: str) -> None:
        """Socket.IO 執行緒呼叫：顧客回答了無法辨識提示，手動加入 db_key。"""
        self._manual_adds.append((event_id, db_key))

    def _apply_manual_adds(self) -> None:
        """
        把手動加入綁回提示當初那條軌跡，之後它和自動加入的商品一樣：
        拿出來有取出提示，還在追蹤中就不會再投票、再加一次。

        只認得從提示加入的。購物車頁面其他地方手動加入的沒有對應的軌跡，不會有取出提示。
        """
        while self._manual_adds:
            event_id, db_key = self._manual_adds.popleft()
            tid = next((t for t, e in self._unrecognized.items() if e == event_id), None)
            state = self._tracks.get(tid) if tid is not None else None
            label = next((k for k, m in PRODUCT_MAP.items() if m.get("db_key") == db_key), None)
            if state is None or label is None:
                print(f"[manual] 手動加入 {db_key} 對應不到軌跡或標籤，不會有取出提示")
                self._note_event("manual_add_unbound")
                continue
            del self._unrecognized[tid]
            state.gave_up = False
            state.pending_label = None
            state.pending_since = None
            state.pending_frame = None
            state.emitted = True
            state.settled_label = label
            state.manual_added = True
            state.manual_lineage = True
            self._manual_recent[label] = self.id_tracker.frame
            print(f"[manual] [{tid}] 手動加入 {db_key}，已綁回這條軌跡")
            self._note_event("manual_add_bound")

    def _send_prompt(self, event: str, kind: str, tid: int, state: _TrackState,
                     frame_id: int, trial: Dict[str, str],
                     ref_event_id: str = "", label: Optional[str] = None,
                     extra: Optional[dict] = None) -> str:
        """
        送一個給顧客的提示，回傳 event_id。

        不進重送佇列：佇列是給「加入購物車」用的，後端暫時不收時會延後重送；提示晚到
        30 秒已經沒有意義，斷線時就丟掉並計數。
        """
        if label is None:
            label = state.settled_label or ""
        info = PRODUCT_MAP.get(label, {})
        event_id = new_event_id()
        payload = {"event_id": event_id, "track_id": int(tid), "label": label,
                   "db_key": info.get("db_key", ""),
                   "display_name": info.get("display", label),
                   "trial_id": trial.get("trial_id", ""), "ts": now_ts()}
        if ref_event_id:
            payload["ref_event_id"] = ref_event_id
        payload.update(extra or {})
        sent = False
        if self.sio is not None and self.sio.connected:
            try:
                self.sio.emit(event, payload)
                sent = True
                print(f"[Socket.IO] → {event}: {payload['display_name']}")
            except Exception as e:
                print(f"[Socket.IO] {event} 送出失敗: {e}")
        if not sent:
            self._note_event("prompt_dropped_offline")
        self._note_event(kind)
        if kind == "removal":
            self._visit.removals += 1
        elif kind == "removal_cancel":
            self._visit.removals -= 1
        if self.rec is not None:
            self.rec.prompt(ts=payload["ts"], event_id=event_id, frame_id=frame_id,
                            track_id=tid, prompt=kind, label=label,
                            db_key=payload["db_key"], sent_ok=int(sent),
                            ref_event_id=ref_event_id, **trial)
        return event_id

    def _verify_settled(self, tid: int, state: _TrackState, tracked, i: int,
                        frame: np.ndarray, frame_id: int) -> bool:
        """
        已有定論的軌跡：確認上面還是同一件商品。回傳是否真的跑了推論。

        外觀與定論時差太多，就代表 ByteTrack 把這個 ID 換到別的物體上了。
        舊商品的帳已經記過，這個 ID 從頭當成新物體重新投票，新商品才收得到錢。
        """
        if (self._count_gate_on and state.emitted and state.zone is Zone.PLACED
                and frame_id - state.last_contact_frame <= self.placement.removal_contact_frames):
            # 手握著的時候裁切大半是手，外觀當然差很多。這時判成 ID 交換，軌跡就忘了自己在
            # 購物車裡，拿出去不會有取出提示。等手離開再確認
            return False
        state.last_verified_frame = frame_id
        ref = state.best_emb if state.best_emb is not None else state.last_emb
        if ref is None or self._reject_reason(tracked, i, frame.shape) is not None:
            return False
        # 和取樣路徑一樣帶 mask：參考向量是 mask 填白的裁切算的，這裡不帶
        # mask 就會混進籃子背景，同一件商品也可能被判成外觀劇變
        mask = tracked.mask[i] if tracked.mask is not None else None
        crop = self._crop_object(frame, tracked.xyxy[i], mask, padding=self.crop_padding)
        if crop is None or self._is_blurry(crop):
            return False
        emb = self.feature_lib.embedder.extract(crop)
        refresh, state.refresh_ref = state.refresh_ref, False
        same = float(emb @ ref) >= self.track_appearance_min
        color_other = self._pair_color_contradicts(tid, state, tracked, i, frame, frame_id)
        if color_other:
            same = False
        elif not same and self._same_label(state, emb):
            # 樣子變了，但檢索還是同一個商品而且有把握：同一件換了姿勢（手拿著 →
            # 放在籃底）。重設會讓同一件再加入一次，S11 就是這樣。
            # 代價是兩件同款商品真的交換 ID 時，第二件不會再加入：寧可漏加
            same = True
            if not refresh:
                print(f"[track] [{tid}] 定論後外觀改變但仍是 {state.settled_label or state.pending_label}，視為同一件")
                self._note_event("appearance_changed_same_label")
        if (not same and state.manual_added and state.zone is Zone.PLACED
                and self.placement.manual_keep_on_change):
            # 手動加入多半是檢索認不出來的，上面的 _same_label 不能作證。還在籃子裡就不當成
            # ID 交換，否則翻個面就重新投票、再加一次。離開籃框之後走一般判斷，換別的
            # 商品放進來才收得到錢
            same = True
            self._note_event("manual_appearance_changed")
        if same:
            state.confirmed_frame = frame_id
            if refresh or float(emb @ ref) < self.track_appearance_min:
                self._set_reference(tid, state, emb)
            if refresh:
                self._note_event("reference_refreshed_on_place")
            return True
        print(f"[track] [{tid}] 定論後外觀劇變，研判為 ID 交換，當成新物體重新辨識")
        self._note_event("swap_after_settle")
        self._detach_emit_records(tid)
        self.temporal_filter.forget(tid)
        inherited = self._cart_label(state) if self._count_gate_on else None
        self._tracks[tid] = _TrackState(first_seen_frame=frame_id,
                                        last_seen_frame=frame_id,
                                        last_verified_frame=frame_id,
                                        inherited_label=inherited,
                                        inherited_manual=(inherited is not None
                                                          and state.manual_lineage))
        return True

    def _same_label(self, state: _TrackState, emb: np.ndarray) -> bool:
        """這次觀測的 top-1 是不是定論的那個標籤，而且分數、margin 都過門檻。"""
        label = state.settled_label or state.pending_label
        if label is None:
            return False                # 放棄的軌跡沒有定論，外觀劇變照舊重設
        results = self.feature_lib.search_by_embedding(emb, top_k=SEARCH_TOP_K)
        if not results:
            return False
        top, _, score = results[0]
        rival = next((s for lbl, _, s in results if lbl != top), 0.0)
        return (top == label and score >= self.threshold
                and score - rival >= self.margin_threshold)

    def _set_reference(self, tid: int, state: _TrackState, emb: np.ndarray) -> None:
        """外觀確認的參考換成這次的樣子；去重用的送出紀錄一起換，籃內撥動換 ID 時才比得到。"""
        state.best_emb = emb
        state.last_emb = emb
        for r in self._recent_emits:
            if r.tid == tid:
                r.emb = emb

    def _detach_emit_records(self, tid: int) -> None:
        """這個 ID 不再代表當初送出的那件商品，送出紀錄的「最後出現」從此凍結。"""
        for r in self._recent_emits:
            if r.tid == tid:
                r.tid = None

    def _forget_track(self, tid: int) -> None:
        self._tracks.pop(tid, None)
        self._unrecognized.pop(tid, None)
        self.temporal_filter.forget(tid)
        self._detach_emit_records(tid)

    def _release_false_duplicates(self, frame_id: int,
                                  trial: Dict[str, str]) -> None:
        """
        被判定為重複的軌跡，後來與壓掉它的那一筆同時出現了——其實是兩件，補送。

        例如兩瓶相同的飲料：第一瓶被手擋住的期間第二瓶放進來，外觀幾乎一樣而被
        去重抑制；等第一瓶再露臉，兩者同框，才證明是兩件。
        """
        for tid, state in list(self._tracks.items()):
            r = state.suppressed_by
            if (r is None or r.tid is None or state.last_seen_frame != frame_id
                    or r.last_seen_frame != frame_id):
                continue
            state.suppressed_by = None
            if self._count_gate_on:
                # 同一件被拆成兩個框也會同框，由件數判斷要求連續同框才補送
                state.count_suppressed = True
                continue
            print(f"[dedup] [{tid}] 與先前視為同一件的 [{r.tid}] 同時出現，實為兩件，補送")
            self._note_event("dedup_reverted")
            self._emit_product(tid, r.label, state.best_scores.get(r.label, 0.0),
                               state.best_emb, frame_id=frame_id,
                               trial=trial, state=state)

    def process_frame(self, frame: np.ndarray,
                      capture_ts: Optional[float] = None) -> np.ndarray:
        rec = self.rec
        t_start = now_ns()
        self._apply_manual_adds()

        # 1. YOLO 推理。NMS 是否分類別依分流開關，理由見 YOLO_AGNOSTIC_NMS
        split = self.class_split
        yolo_result = self.yolo(frame, verbose=False, agnostic_nms=split.agnostic_nms)[0]
        t_yolo = now_ns()

        # 2. 分流後只有商品進 ByteTrack 指派追蹤 ID；ID 過期時連同本地狀態一起清掉。
        #    關閉分流時直接把 YOLO 結果交給追蹤器，和分流前完全相同
        if split.enabled:
            products, self.frame_hands = split_detections(
                sv.Detections.from_ultralytics(yolo_result), split)
            tracked = self.tracker.update(products)
        else:
            tracked = self.tracker.update(yolo_result)
        for dead_tid in self.id_tracker.tick():
            self._forget_track(dead_tid)
        t_track = now_ns()

        frame_id = self.id_tracker.frame
        trial = self.trials.fields_for_row() if self.trials is not None else {}

        if len(tracked) == 0 or tracked.tracker_id is None:
            if rec is not None:
                # 沒有偵測到任何東西的幀也要記。漏加的那幾次測試，特徵就是
                # 整段都沒有偵測；只記有偵測的幀會讓漏加在資料裡完全消失。
                rec.frame(
                    frame_id=frame_id, trial_id=trial.get("trial_id", ""),
                    ts=now_ts(), capture_ts=capture_ts,
                    yolo_ms=_ms(t_start, t_yolo), track_ms=_ms(t_yolo, t_track),
                    recog_ms=0.0, annotate_ms=0.0,
                    process_ms=_ms(t_start, now_ns()),
                    n_detections=0, n_sampled=0,
                    n_active_tracks=self.id_tracker.active_count,
                    n_hands=len(self.frame_hands),
                )
            if self.placement is not None:
                if self._count_gate_on:
                    self._visible.update({})
                    self._visible_trusted.update({})
                self._check_vanished(frame, frame_id, set(), None)
            return frame.copy()

        # 先登記這一幀看得到哪些軌跡，再做任何決策。去重要問「兩條軌跡有沒有
        # 同時出現」，答案不能取決於它們在這一幀裡誰先被處理。
        tids = [int(t) for t in tracked.tracker_id]
        self._frame_ctx = (frame, tracked, tids)     # 加入第二件前重新確認用
        for tid in tids:
            state = self._tracks.get(tid)
            if state is None:
                state = self._tracks[tid] = _TrackState(
                    first_seen_frame=frame_id, last_verified_frame=frame_id)
            state.last_seen_frame = frame_id
        for i, tid in enumerate(tids):
            self._tracks[tid].last_xyxy = np.asarray(tracked.xyxy[i], dtype=np.float64)
        seen = set(tids)
        for r in self._recent_emits:
            if r.tid in seen:
                r.last_seen_frame = frame_id

        display_labels: List[str] = []
        n_sampled = 0
        recog_ns = 0
        verified_this_frame = False

        # 放置確認：手先用籃框過濾，每幀一次；商品逐條在迴圈裡算
        geom = None
        if self.placement is not None:
            geom = self._geometry(frame.shape)
            fh, fw = frame.shape[:2]
            hand_masks = geom.hands_in_rim(
                placement_fsm.detection_masks(self.frame_hands, fh, fw))
            product_masks = placement_fsm.detection_masks(tracked, fh, fw)

        for i, tid in enumerate(tids):
            state = self._tracks[tid]

            obs = None
            if geom is not None:
                obs = geom.observe(product_masks[i], hand_masks, tracked.xyxy[i])
                if obs.contact >= self.placement.contact_min:
                    state.last_contact_frame = frame_id
                event = placement_fsm.step(state.place, obs, self.placement)
                # 最後一次看到時在不在籃框外
                state.last_seen_outside = obs.rim_ratio < self.placement.rim_inside_min
                state.last_rim_ratio = obs.rim_ratio
                self._on_zone_event(tid, state, event, frame_id, trial)

            reject = None
            if state.settled or state.pending_label is not None:
                # 3c. 定論後的外觀確認，每幀最多一次，把額外推論攤平
                if (self.verify_every > 0 and not verified_this_frame
                        and frame_id - state.last_verified_frame >= self.verify_every):
                    t_recog0 = now_ns()
                    if self._verify_settled(tid, state, tracked, i, frame, frame_id):
                        verified_this_frame = True
                        n_sampled += 1
                    recog_ns += now_ns() - t_recog0
                    state = self._tracks[tid]
            elif self._should_sample(state):
                t_recog0 = now_ns()
                crop = None
                # 3a. 先用便宜的數值檢查擋掉不值得推論的幀（太小、貼邊、信心低）
                reject = self._reject_reason(tracked, i, frame.shape)
                if (reject is None and obs is not None
                        and obs.occlusion > self.placement.occlusion_max):
                    # 手蓋住太多，裁切大半是手
                    reject = "hand_occluded"
                if reject is None:
                    mask = tracked.mask[i] if tracked.mask is not None else None
                    crop = self._crop_object(frame, tracked.xyxy[i], mask,
                                             padding=self.crop_padding)
                    if self._is_blurry(crop):
                        reject = "blurry"

                if reject is not None:
                    # 不合格的幀不消耗取樣預算，但仍照節奏等下一次再檢查
                    state.last_sampled_frame = self.id_tracker.frame
                    if rec is not None:
                        self._record_sample(rec, frame_id, trial, tid, state,
                                            tracked, i, crop, reject=reject, obs=obs)
                else:
                    label, score, margin, emb, cstats = self._classify(crop)
                    label, score, color_abstain = self._pair_color_vote(
                        label, score, cstats, frame, tracked, i,
                        hand_masks if geom is not None else None)
                    if label not in ("NEW", "?") and score > state.top_raw[1]:
                        state.top_raw = (label, float(score))
                    state.attempts += 1
                    state.last_sampled_frame = self.id_tracker.frame
                    n_sampled += 1

                    # 外觀突變代表 ByteTrack 的軌跡換到別的物體上了。多數決
                    # 假設同一個 ID 的觀測都來自同一件商品，這個假設一旦被打破，
                    # 先前累積的票就屬於另一個物體，必須作廢重來。
                    swapped = (emb is not None and state.last_emb is not None
                               and float(emb @ state.last_emb) < self.track_appearance_min)
                    if swapped:
                        print(f"[track] [{tid}] 外觀劇變，研判為 ID 交換，票數重置")
                        self.temporal_filter.forget(tid)
                        state.samples = 0
                        state.attempts_at_reset = state.attempts - 1
                        state.round_votes.clear()
                        state.best_scores.clear()
                        state.best_emb = None
                        # 原始最高分也屬於換號前的那件。不清的話，先框到水（0.80）
                        # 再換到牛奶糖，放棄時「最像的」還是水（B3 [133]、C7 預選多喝水）。
                        # 這次的觀測就是新的那件，從它算起
                        state.top_raw = ((label, float(score))
                                         if label not in ("NEW", "?") else ("", 0.0))
                    state.last_emb = emb

                    accepted = (score >= self.threshold and margin >= self.margin_threshold
                                and not color_abstain)
                    if accepted:
                        state.samples += 1
                        if score >= state.best_scores.get(label, 0.0):
                            state.best_emb = emb
                        state.best_scores[label] = max(score, state.best_scores.get(label, 0.0))
                        self.temporal_filter.update(tid, label)
                        state.round_votes[label] += 1

                    if rec is not None:
                        self._record_sample(
                            rec, frame_id, trial, tid, state, tracked, i, crop,
                            label=label, score=score, margin=margin,
                            accepted=accepted, cstats=cstats, id_swap=swapped,
                            obs=obs)
                recog_ns += now_ns() - t_recog0

            # 3b. 非取樣幀不得重複投票，一律讀取目前票數結果
            smoothed = self.temporal_filter.current(tid) or "?"
            self.id_tracker.mark_seen(tid, smoothed)

            # 4. 投票足以定論才送出（每個 ID 僅一次）；嘗試用完則放棄並記錄
            if not state.settled:
                self._settle(tid, state, frame_id, trial)

            flag = (" dup" if state.suppressed_by is not None else
                    " cnt" if state.count_suppressed else
                    " ✗" if state.gave_up else "")
            if geom is not None:
                flag += f" {state.zone.value[0]}" + (" ⏸" if state.pending_label else "")
            suffix = f" !{reject}" if reject else ""
            display_labels.append(
                f"[{tid}] {smoothed} ({state.samples}/{state.attempts}){flag}{suffix}")

        # 5. 被去重抑制的軌跡若與壓掉它的那筆同框，補送
        self._release_false_duplicates(frame_id, trial)
        if self._count_gate_on:
            self._update_visible(seen)
            self._release_count_suppressed(seen, frame_id, trial, frame, tracked, tids)
            self._drop_stale_removals()
            self._recheck_open_removals(seen, frame_id, trial, frame, tracked, tids)
        if self.placement is not None:
            self._flush_pending_left(frame_id)
        if self.placement is not None:
            self._check_vanished(frame, frame_id, seen, tracked)

        # 6. 繪製標註
        t_annot = now_ns()
        annotated = frame.copy()
        if tracked.mask is not None:
            annotated = self.mask_annotator.annotate(annotated, tracked)
        annotated = self.box_annotator.annotate(annotated, tracked)
        annotated = self.label_annotator.annotate(annotated, tracked, labels=display_labels)
        t_end = now_ns()

        if rec is not None:
            rec.frame(
                frame_id=frame_id, trial_id=trial.get("trial_id", ""),
                ts=now_ts(), capture_ts=capture_ts,
                yolo_ms=_ms(t_start, t_yolo), track_ms=_ms(t_yolo, t_track),
                recog_ms=round(recog_ns / 1e6, 3),
                annotate_ms=_ms(t_annot, t_end),
                process_ms=_ms(t_start, t_end),
                n_detections=len(tracked), n_sampled=n_sampled,
                n_active_tracks=self.id_tracker.active_count,
                n_hands=len(self.frame_hands),
            )
        return annotated

    # ── Socket.IO emit ────────────────────────────────────────────────────────

    def _emit_product(self, tid: int, label: str, score: float,
                      emb: Optional[np.ndarray] = None,
                      frame_id: int = -1,
                      trial: Optional[Dict[str, str]] = None,
                      state: Optional[_TrackState] = None) -> None:
        trial = trial or {}
        info = PRODUCT_MAP.get(label)
        if info is None:
            # 啟動時 check_library 已確認庫內標籤都在 PRODUCT_MAP，照理到不了這裡。
            # 真的到了也要留下紀錄，不能只印一行就讓這件商品消失。
            print(f"[WARN] '{label}' 不在 PRODUCT_MAP，無法送出")
            self._note_event("unmapped_label")
            if state is not None:
                self._record_suppressed(tid, state, label, "unmapped_label",
                                        frame_id, trial)
            return

        event_id = new_event_id()
        emit_ts = now_ts()

        payload = {
            "name":         info["db_key"],
            "display_name": info["display"],
            "confidence":   f"{int(score * 100)}%",
            # 以下為量測欄位，後端原封不動寫進 recognition_log 並在回覆中帶回。
            # similarity 是完整浮點數：confidence 那個整數百分比會把 0.704 與
            # 0.709 抹成同一個 "70%"，離線重算門檻時分不開，等於毀掉第四節
            # 「不用重跑實機就能換門檻」的前提。
            # emit_ts 同時是重送佇列判斷「這筆等太久了」的依據。
            "event_id":     event_id,
            "similarity":   float(score),
            "track_id":     int(tid),
            "trial_id":     trial.get("trial_id", ""),
            "emit_ts":      emit_ts,
        }

        if emb is not None and self.dedup_window > 0:
            self._recent_emits.append(_EmitRecord(
                t=time.monotonic(), label=label, emb=emb, tid=tid,
                last_seen_frame=self.id_tracker.frame))

        self.cart_ledger.note_emit(event_id, info["db_key"])

        # 先補送積壓，再送本筆；失敗一律入佇列等待重連
        self.flush_pending()
        sent = self._send(payload)
        if not sent:
            self.requeue(payload)
            print(f"[Socket.IO] 未連線，已入補送佇列({len(self._pending)}): {info['display']}")

        ref = self._unrecognized.pop(tid, None)
        if ref is not None and state is not None:
            # 先提示過認不出來，後來（外觀確認後重新辨識）認出來並加入了：收回提示，
            # 不然顧客會照提示再手動加一次
            self._send_prompt("ai_unrecognized_item_cancel", "unrecognized_cancel", tid,
                              state, frame_id, trial, ref_event_id=ref, label=label)

        if self.rec is not None:
            # 入佇列的那筆之後由 flush_pending 重送，payload 裡的 event_id 不變，
            # 因此 ack 仍然對得回這一列，端到端延遲會涵蓋等待重連的時間。
            self.rec.emit(
                event_id=event_id, emit_ts=emit_ts, frame_id=frame_id,
                track_id=tid, label=label, db_key=info["db_key"],
                display_name=info["display"],
                best_similarity=round(float(score), 6),
                samples=state.samples if state is not None else None,
                attempts=state.attempts if state is not None else None,
                votes=json.dumps(self.temporal_filter.votes(tid), ensure_ascii=False),
                suppressed=0, suppress_reason="", sent_ok=int(sent),
                queued=int(not sent),
                **(self._placement_fields(state) if state is not None else {}),
                **trial)

    def requeue(self, payload: Optional[dict], delay: float = 0.0) -> None:
        """
        把一筆訊號放回佇列。delay 用於後端暫時不收（未登入、結帳中）的情況。

        會從 Socket.IO 的事件執行緒呼叫，與主迴圈的 flush_pending 並行，所以要上鎖。
        """
        if payload:
            with self._pending_lock:
                if len(self._pending) == self._pending.maxlen:
                    print("[Socket.IO][WARN] 補送佇列已滿，最舊的一筆將被丟棄")
                self._pending.append((time.monotonic() + delay, payload))

    def _send(self, payload: dict) -> bool:
        """單筆送出。成功回 True。"""
        if self.sio is None or not self.sio.connected:
            return False
        try:
            self.sio.emit("ai_detected_product", payload)
            print(f"[Socket.IO] → {payload['display_name']}  ({payload['confidence']})")
            return True
        except Exception as e:
            print(f"[Socket.IO] emit 失敗: {e}")
            return False

    def _expire_pending(self) -> None:
        """
        丟掉等太久的訊號。

        等超過 retry_max_age 的訊號已經說不清屬於哪位顧客——沒人登入時偵測到的
        東西，會在下一位顧客登入的瞬間被寫進他的購物車。寧可漏收也不要收錯人。
        斷線期間的訊號同樣適用：後端恢復時站在推車前的可能已經換人了。
        """
        if self.retry_max_age <= 0:
            return
        now = now_ts()
        expired = []
        with self._pending_lock:
            keep = deque(maxlen=self._pending.maxlen)
            for ready_at, payload in self._pending:
                emitted_at = payload.get("emit_ts")
                if isinstance(emitted_at, (int, float)) and now - emitted_at > self.retry_max_age:
                    expired.append(payload)
                else:
                    keep.append((ready_at, payload))
            if expired:
                self._pending = keep
        for payload in expired:
            print(f"[Socket.IO] 訊號已等待超過 {self.retry_max_age:.0f} 秒，"
                  f"無法確定屬於哪位顧客，丟棄: {payload.get('display_name')}")
            self._note_event("retry_expired")
            if not self.ledger_local_only:
                self.cart_ledger.resolve(payload.get("event_id") or "")

    def flush_pending(self) -> None:
        """重連後補送積壓訊號（python-socketio 預設會自動重連）。"""
        self._expire_pending()
        now = time.monotonic()
        while self.sio is not None and self.sio.connected:
            with self._pending_lock:
                if not self._pending:
                    return
                ready_at, payload = self._pending[0]
                if ready_at > now:          # 還沒到重送時間，後面的也一樣要等
                    return
                self._pending.popleft()
            # 送出時不持鎖：emit 走網路，不該讓事件執行緒的 requeue 等它
            if not self._send(payload):
                with self._pending_lock:
                    self._pending.appendleft((ready_at, payload))
                return

    # ── 重置 ──────────────────────────────────────────────────────────────────

    def reset(self) -> None:
        # 補送佇列刻意不清：裡面是已經辨識完、等後端接收的訊號，與追蹤狀態無關。
        # 等太久的由 _expire_pending 依時間丟棄。
        self.tracker.reset()
        self.id_tracker.reset()
        self.temporal_filter.reset()
        self._tracks.clear()
        self._recent_emits.clear()
        self._vanished.clear()
        self._last_hand_frame = -10_000
        self._unrecognized.clear()
        self.reset_cart_ledger()


# ─────────────────────────────────────────────────────────────────────────────
# 多執行緒攝影機讀取器
# ─────────────────────────────────────────────────────────────────────────────

def _is_live_source(source) -> bool:
    """
    即時來源要「丟幀取最新」，影片檔要「逐幀不跳」，兩者策略相反。

    除了攝影機索引，Linux 上常見的 /dev/videoN 與 GStreamer pipeline 字串
    也都是即時來源——把它們當成影片檔會讓緩衝不斷累積、畫面越跑越慢。
    """
    if isinstance(source, int):
        return True
    text = str(source)
    if text.isdigit() or text.startswith("/dev/video"):
        return True
    return "!" in text and "appsink" in text          # GStreamer pipeline


def _open_camera(index, width: int, height: int, fps: int):
    """
    依平台挑可用的攝影機後端並實際驗證能讀到影像。

    原本寫死 cv2.CAP_V4L2，那是 Linux 專用——Windows 上沒有這個後端，會直接
    開啟失敗，導致本機完全無法用攝影機測試。
    """
    try:
        available = set(cv2.videoio_registry.getCameraBackends())
    except Exception:
        available = set()          # 舊版 OpenCV 沒有這個 registry
    preferred = [n for n in ("CAP_V4L2", "CAP_MSMF", "CAP_DSHOW", "CAP_AVFOUNDATION")
                 if getattr(cv2, n, None) in available]
    preferred.append("CAP_ANY")

    for name in preferred:
        backend = getattr(cv2, name, cv2.CAP_ANY)
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # 鎖定對焦以提升 DINOv2 穩定度
            ok, _ = cap.read()
            if ok:
                print(f"[camera] 使用後端 {name}")
                return cap
        cap.release()
        print(f"[camera] {name} 無法取得影像，改試下一個")
    names = [cv2.videoio_registry.getBackendName(b) for b in available] or ["(無法列舉)"]
    raise RuntimeError(f"無法開啟攝影機 {index}。本平台可用後端: {names}")


class ThreadedCamera:
    """
    攝影機讀取器。

    即時攝影機用背景執行緒全速讀取、只留最新一幀，避免 OpenCV 緩衝堆積造成延遲。
    影片檔則逐幀同步讀取——若也套用「只留最新」的策略，背景執行緒會全速跑完整支
    影片，主迴圈只看得到零星幾幀，拿來量測準確率會嚴重失真。
    """
    def __init__(self, source, width=1280, height=720, fps=30):
        self.is_camera = _is_live_source(source)
        text = str(source)

        if self.is_camera and ("!" in text and "appsink" in text):
            # GStreamer pipeline：參數已寫在字串裡，不要再去 set 解析度
            self.cap = cv2.VideoCapture(text, cv2.CAP_GSTREAMER)
            if not self.cap.isOpened():
                raise RuntimeError(f"無法開啟 GStreamer pipeline: {source!r}")
        elif self.is_camera:
            index = int(text) if text.isdigit() else text      # 可為索引或 /dev/videoN
            self.cap = _open_camera(index, width, height, fps)
        else:
            self.cap = cv2.VideoCapture(text)
            if not self.cap.isOpened():
                raise RuntimeError(f"無法開啟影片來源: {source!r}")

        self.ret, self.frame = self.cap.read()
        if not self.ret:
            raise RuntimeError(f"來源已開啟但無法讀取影像: {source!r}")
        # 這一幀是什麼時候從感測器拿到的。即時攝影機由背景執行緒全速讀取、
        # 主迴圈只取最新一幀，所以「主迴圈拿到的時間」比實際取像晚了不確定
        # 的一段；端到端延遲要從取像算起才誠實。
        self.capture_ts = now_ts()

        self.running = True
        self.lock = threading.Lock()
        self.thread = None
        self._first = True

        if self.is_camera:
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()

    def _update(self):
        """背景執行緒：不斷把最新的畫面刷進變數中（僅即時攝影機使用）"""
        while self.running:
            ret, frame = self.cap.read()
            ts = now_ts()
            with self.lock:
                self.ret = ret
                if ret:
                    self.frame = frame
                    self.capture_ts = ts
            if not ret:
                time.sleep(0.01)   # 鏡頭被拔除時避免 CPU 空轉

    def read(self):
        ret, frame, _ = self.read_with_ts()
        return ret, frame

    def read_with_ts(self):
        """
        (ret, frame, capture_ts)，三者在同一把鎖內取得。

        分開讀的話，背景執行緒可能在兩次讀取之間換了新的一幀，拿到的時間戳就
        屬於另一張畫面——主迴圈用時間戳判斷「這是不是新畫面」，那會讓它跳過
        真正的新幀。
        """
        if not self.is_camera:
            # 影片檔：逐幀讀，不跳幀。建構時已先讀掉一幀，這裡先把它交出去。
            if self._first:
                self._first = False
                return self.ret, self.frame, self.capture_ts
            self.capture_ts = now_ts()
            ret, frame = self.cap.read()
            return ret, frame, self.capture_ts
        with self.lock:
            frame = self.frame.copy() if self.frame is not None else None
            return self.ret, frame, self.capture_ts

    def get(self, propId):
        return self.cap.get(propId)

    def release(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            if self.thread.is_alive():
                print("[WARN] 攝影機背景讀取執行緒無法正常終止。")
        self.cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# 主迴圈
# ─────────────────────────────────────────────────────────────────────────────

def _advance_trial(trials: "TrialBook") -> None:
    """推進到下一筆測試場次，並把它印進終端機——終端機紀錄是對照 CSV 的備份。"""
    row = trials.advance()
    if row is None:
        print("[trial] 清單已全部跑完")
        return
    print(f"[trial] → {row['trial_id']}  expect={row['ground_truth']} "
          f"[{row['kind']}/{row['condition']}] {row.get('note', '')}")


def load_clip_rois(clips: List[dict]) -> Dict[str, "placement_fsm.BasketROI"]:
    """clips.csv 的 roi 欄位 → {路徑: BasketROI}。空白的不算。"""
    out: Dict[str, placement_fsm.BasketROI] = {}
    for row in clips:
        path = (row.get("roi") or "").strip()
        if path and path not in out:
            try:
                out[path] = placement_fsm.load_roi_file(path)
            except (OSError, ValueError) as e:
                raise ValueError(f"{row.get('trial_id')} 的 roi {path}：{e}") from e
    return out


class RawFrameWriter:
    """
    實機時把 vision 實際處理的每一幀原始畫面（沒畫框）存成 MJPG avi，之後可以 replay。

    vision 占著相機，沒辦法另外開程式錄。編碼放背景執行緒，不拖慢主迴圈；佇列滿了就丟幀
    並計數，丟過幀的錄影和實機對不齊，結束時會印警告。
    """

    def __init__(self, path: str, fps: float, size: Tuple[int, int], queue_frames: int = 300):
        import queue
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"無法開啟錄影檔 {path}")
        self._q: "queue.Queue" = queue.Queue(maxsize=queue_frames)
        self._full = queue.Full
        self.written = 0
        self.dropped = 0
        self._thread = threading.Thread(target=self._loop, name="raw-writer", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            f = self._q.get()
            if f is None:
                return
            self._writer.write(f)
            self.written += 1

    def write(self, frame: np.ndarray) -> None:
        try:
            self._q.put_nowait(frame.copy())
        except self._full:
            self.dropped += 1

    def close(self) -> None:
        self._q.put(None)
        self._thread.join()
        self._writer.release()
        msg = f"[record-raw] {self.path}：{self.written} 幀"
        if self.dropped:
            msg += f"，**丟了 {self.dropped} 幀**，replay 和實機對不齊"
        print(msg)


def run(
    source=0,
    pipeline: Optional[SmartCartPipeline] = None,
    show: bool = True,
    save: bool = False,
    output_path: str = "output.mp4",
    broadcaster: Optional["FrameBroadcaster"] = None,
    recorder: Optional["Recorder"] = None,
    trials: Optional["TrialBook"] = None,
    clips: Optional[List[dict]] = None,
    reset_between_clips: bool = False,
    record_raw: Optional[str] = None,
) -> None:
    """
    clips 給定時進入 replay 模式：依序播放錄好的片段，每段對應一筆場次。

    片段之間**不重置**管線狀態（除非 reset_between_clips）。去重窗是以
    time.monotonic() 計時、跨 tracker ID 的，重置會讓它測不到；而每段片子
    頭尾各留一秒空畫面，接縫看起來就跟「商品離開、下一件進來」一樣。
    """
    if pipeline is None:
        raise ValueError("pipeline 不能為 None")

    writer = None
    raw_writer: Optional[RawFrameWriter] = None
    prev_t = time.perf_counter()
    frame_count = 0
    camera_logged = False
    signal_path = recorder.dir / "next_trial" if recorder is not None else None

    def play(src) -> bool:
        """播放單一來源。回傳 True 表示使用者要求結束整場，而不只是這一段。"""
        nonlocal writer, raw_writer, prev_t, frame_count, camera_logged

        # 改用多執行緒攝影機
        cam_cfg = _RECOG_CFG.camera   # 預設 720p@30，和辨識參數校正時的解析度相同
        cap = ThreadedCamera(src, width=cam_cfg.width, height=cam_cfg.height, fps=cam_cfg.fps)

        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        print(f"Source: {src}  |  {w}x{h} @ {fps:.1f} fps")

        # 設定值與實際值常常不一樣（攝影機不一定接受要求的解析度與幀率），
        # baseline 要記的是實際值。replay 模式只記第一段，後面都一樣。
        if recorder is not None and not camera_logged:
            recorder.update_manifest(camera={
                "source": str(src), "width": w, "height": h,
                "reported_fps": fps, "requested": f"{cam_cfg.width}x{cam_cfg.height}@{cam_cfg.fps}",
                "mode": "replay" if clips else "live",
                "clips": len(clips) if clips else None,
            })
            camera_logged = True
            if clips is None:
                # 無頭執行（容器內、SSH）時沒有鍵盤可按，改由另一個終端機
                #     touch <measure_dir>/next_trial
                # 推進場次。每幀一次 exists() 的成本可忽略。
                print(f"[trial] 無頭推進場次: touch {signal_path}")

        if record_raw and clips is None and raw_writer is None:
            raw_writer = RawFrameWriter(record_raw, fps, (w, h))
            print(f"[record-raw] 錄原始畫面：{record_raw}（{w}x{h} @ {fps:.1f}）")

        if save and writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
            print(f"儲存至: {output_path}")

        consecutive_errors = 0
        quit_all = False
        last_capture_ts = None
        stalled = False
        try:
            while True:
                ret, frame, capture_ts = cap.read_with_ts()
                if not ret:
                    if clips is None:
                        print("串流結束。")
                    break

                if cap.is_camera:
                    # 背景執行緒只留最新一幀，主迴圈比相機快時會拿到同一張。
                    # 同一張畫面不能再送進管線：每送一次就多一票，卡住的相機會
                    # 被當成「辨識非常穩定」。
                    if capture_ts == last_capture_ts:
                        if not stalled and now_ts() - capture_ts > CAMERA_STALL_SEC:
                            stalled = True
                            print(f"[ERROR] 攝影機超過 {CAMERA_STALL_SEC:.0f} 秒沒有新畫面，"
                                  f"辨識暫停。檢查 USB 連線或相機是否被其他程式占用")
                            pipeline._note_event("camera_stall")
                        if show:
                            if cv2.waitKey(5) & 0xFF == ord("q"):
                                print("使用者退出。")
                                quit_all = True
                                break
                        else:
                            time.sleep(0.005)
                        continue
                    if stalled:
                        stalled = False
                        print("[camera] 攝影機恢復，繼續辨識")
                    last_capture_ts = capture_ts

                # replay 模式的場次由片段決定，不接受手動推進
                if (clips is None and trials is not None
                        and signal_path is not None and signal_path.exists()):
                    signal_path.unlink(missing_ok=True)
                    _advance_trial(trials)

                if raw_writer is not None:
                    raw_writer.write(frame)       # 送進管線之前，沒畫框

                try:
                    annotated = pipeline.process_frame(frame, capture_ts=capture_ts)
                    consecutive_errors = 0
                except Exception as e:
                    # 單一幀的異常不該讓整台 kiosk 停擺；連續失敗才是真的壞了
                    consecutive_errors += 1
                    print(f"[ERROR] process_frame 失敗（連續 {consecutive_errors} 次）: {e}")
                    if consecutive_errors >= 30:
                        print("[ERROR] 連續失敗過多，中止。")
                        raise
                    annotated = frame
                pipeline.flush_pending()       # 重連後補送積壓
                frame_count += 1

                now = time.perf_counter()
                loop_s = now - prev_t
                cur_fps = 1.0 / max(loop_s, 1e-9)
                prev_t = now
                cv2.putText(
                    annotated,
                    f"FPS: {cur_fps:.1f}  |  Active: {pipeline.id_tracker.active_count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2,
                )
                if trials is not None:
                    # 操作者靠這行確認手上的商品跟系統以為的那筆是同一件
                    cv2.putText(annotated, trials.overlay(), (10, 62),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
                if recorder is not None:
                    recorder.frame_done(loop_ms=round(loop_s * 1000, 3),
                                        fps_instant=round(cur_fps, 3))

                if writer:
                    writer.write(annotated)

                if broadcaster:
                    broadcaster.update(annotated)

                if show:
                    cv2.imshow("Smart Cart — AI Vision", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        print("使用者退出。")
                        quit_all = True
                        break
                    if key == ord("n") and trials is not None and clips is None:
                        _advance_trial(trials)
                    elif key == ord("r"):
                        # 手動清空追蹤狀態。不在換場次時自動做，是因為「舊 ID 會不會
                        # 被重用」正是第五節要量的東西，自動重置會把它藏起來。
                        pipeline.reset()
                        print("[trial] 已重置追蹤狀態")
        finally:
            cap.release()
        return quit_all

    try:
        if clips:
            note = "，每段之間重置管線" if reset_between_clips else "，不重置管線狀態"
            print(f"[replay] 共 {len(clips)} 段依序播放{note}")
            # clips.csv 選用的 roi 欄位：每段一個 ROI 檔。開始前全部讀一次，
            # 有壞檔就在播放前失敗，不要跑到一半才發現
            clip_rois = load_clip_rois(clips)
            used: Dict[str, str] = {}
            for i, row in enumerate(clips):
                path = row["clip"]
                if not Path(path).exists():
                    print(f"[replay][警告] 找不到 {path}，跳過 {row.get('trial_id')}")
                    continue
                if trials is not None:
                    trials.goto(i)
                print(f"[trial] → {row.get('trial_id')}  "
                      f"expect={row.get('ground_truth')} [{row.get('condition')}]  "
                      f"({i + 1}/{len(clips)})")
                pipeline.ledger_local_only = True
                pipeline.reset_cart_ledger()
                if reset_between_clips:
                    pipeline.reset()
                roi_path = (row.get("roi") or "").strip()
                pipeline.use_clip_roi(clip_rois.get(roi_path), roi_path or None)
                if recorder is not None:
                    used[row.get("trial_id", str(i))] = pipeline.placement_info["roi_source"]
                    recorder.update_manifest(clip_roi=used)
                if play(path):
                    print("[replay] 使用者中止，剩餘片段未播放。")
                    break
        else:
            play(source)
    finally:
        if writer:
            writer.release()
        if raw_writer is not None:
            raw_writer.close()
        if show:  # headless build（opencv-python-headless）呼叫任何 GUI 函式都會拋錯
            cv2.destroyAllWindows()
        print(f"共處理 {frame_count} 幀。")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Smart Cart AI 視覺端")
    p.add_argument("--source",        default="0",
                   help="攝影機索引 (0/1/2) 或影片路徑 (default: 0)")
    p.add_argument("--weights",       default=YOLO_WEIGHTS,         help="YOLOv8 .pt 模型路徑")
    p.add_argument("--features",      default=FEATURES_PKL,         help="特徵庫 .pkl 路徑")
    p.add_argument("--onnx",          default=ONNX_PATH,            help="DINOv2 ONNX 模型路徑")
    p.add_argument("--threshold",     default=SIMILARITY_THRESHOLD, type=float,
                   help="餘弦相似度門檻 (default: 0.70)")
    p.add_argument("--resample-every", default=RESAMPLE_EVERY, type=int,
                   help=f"每隔幾幀對同一 ID 重跑辨識 (default: {RESAMPLE_EVERY})")
    p.add_argument("--min-samples",    default=MIN_SAMPLES_TO_EMIT, type=int,
                   help=f"送出前至少累積幾次觀測 (default: {MIN_SAMPLES_TO_EMIT})")
    p.add_argument("--max-samples",    default=MAX_SAMPLES, type=int,
                   help=f"每個 ID 最多嘗試幾次，含棄權 (default: {MAX_SAMPLES})")
    p.add_argument("--min-crop-px",    default=MIN_CROP_PX, type=int,
                   help=f"裁切短邊下限，太小的偵測不辨識 (default: {MIN_CROP_PX})")
    p.add_argument("--min-det-conf",   default=MIN_DET_CONFIDENCE, type=float,
                   help=f"YOLO 偵測信心下限 (default: {MIN_DET_CONFIDENCE})")
    p.add_argument("--min-sharpness",  default=MIN_SHARPNESS, type=float,
                   help=f"Laplacian 變異數下限，0=停用 (default: {MIN_SHARPNESS})")
    p.add_argument("--crop-padding",   default=CROP_PADDING, type=float,
                   help=f"bbox 外擴比例 (default: {CROP_PADDING})")
    p.add_argument("--track-appearance-min", default=TRACK_APPEARANCE_MIN, type=float,
                   help=f"同軌跡前後觀測的最低相似度，低於此視為 ID 交換 (default: {TRACK_APPEARANCE_MIN})")
    p.add_argument("--dedup-window",   default=DEDUP_WINDOW_SEC, type=float,
                   help=f"幾秒內的相同商品視為同一件，0=關閉 (default: {DEDUP_WINDOW_SEC})")
    p.add_argument("--dedup-similarity", default=DEDUP_SIMILARITY, type=float,
                   help=f"去重的相似度門檻 (default: {DEDUP_SIMILARITY})")
    p.add_argument("--margin",         default=MARGIN_THRESHOLD, type=float,
                   help=f"冠軍需領先最佳異類多少才採信 (default: {MARGIN_THRESHOLD})")
    p.add_argument("--min-vote-share", default=MIN_VOTE_SHARE, type=float,
                   help=f"送出時第一名票數占嘗試次數的比例下限，0=停用 (default: {MIN_VOTE_SHARE})")
    p.add_argument("--verify-every",   default=VERIFY_EVERY, type=int,
                   help=f"定論後每隔幾幀確認一次外觀，0=停用 (default: {VERIFY_EVERY})")
    p.add_argument("--retry-max-age",  default=RETRY_MAX_AGE_SEC, type=float,
                   help=f"重送佇列中的訊號最多等幾秒，0=不限 (default: {RETRY_MAX_AGE_SEC})")
    p.add_argument("--server",        default=SERVER_URL,
                   help="後端 Socket.IO URL (default: http://127.0.0.1:5000)")
    p.add_argument("--build-library", action="store_true",
                   help="刪除並重建 features.pkl")
    p.add_argument("--save",          action="store_true",          help="儲存標註影片")
    p.add_argument("--output",        default="output.mp4",         help="輸出影片路徑")
    p.add_argument("--record-raw",    default=None,
                   help="實機時把每一幀原始畫面（沒畫框）存成這個 MJPG avi，之後可以 replay；replay 模式不錄")
    p.add_argument("--no-show",       action="store_true",          help="不顯示即時視窗")
    p.add_argument("--stream-port",   default=int(os.environ.get("STREAM_PORT", "0")), type=int,
                   help="MJPEG 串流埠（0=關閉；容器內建議 8080）")
    p.add_argument("--measure",       default="",
                   help="量測輸出目錄（留空=不量測）。啟用後寫出 manifest.json 與 "
                        "frames/samples/emits/acks 四個 CSV")
    p.add_argument("--trial-plan",    default="",
                   help="測試場次清單 CSV（量測模式用）")
    p.add_argument("--source-list",   default="",
                   help="replay 模式：scripts/record_trials.py 產生的 clips.csv。"
                        "依序播放每段錄影，場次由片段決定，模型只載入一次")
    p.add_argument("--reset-between-clips", action="store_true",
                   help="replay 時每段之間重置管線狀態。預設不重置，"
                        "因為去重窗跨 tracker ID 且以時間計，重置會讓它測不到")
    p.add_argument("--roi",           default="",
                   help="籃框／籃底 ROI 檔（格式同 config.yaml 的 basket_roi，可以是整份 config）。"
                        "覆寫 config 的 basket_roi 並寫進 manifest；replay 舊錄影時用錄影當時的 ROI")
    p.add_argument("--operator",      default="", help="操作者姓名，寫進 manifest")
    p.add_argument("--site-note",     default="",
                   help="場地、光線、背景的描述，寫進 manifest")
    args = p.parse_args()

    basket_roi, roi_source = _RECOG_CFG.basket_roi, "config.yaml"
    if args.roi:
        try:
            basket_roi = placement_fsm.load_roi_file(args.roi)
        except (OSError, ValueError) as e:
            print(f"[錯誤] --roi {args.roi}：{e}")
            raise SystemExit(1)
        roi_source = args.roi
        print(f"[roi] 使用 {args.roi}，不用 config.yaml 的 basket_roi")

    # ── 0. 量測儀表（預設關閉）────────────────────────────────────────────────
    recorder = None
    trials = None
    clips = None
    if args.source_list:
        # clips.csv 本身就帶齊場次欄位，所以 --source-list 單獨給就夠用；
        # 另外給 --trial-plan 時以 clips.csv 為準，避免兩份清單對不起來。
        clips = list(csv.DictReader(open(args.source_list, newline="", encoding="utf-8")))
        if not clips:
            print(f"[錯誤] 片段清單是空的: {args.source_list}")
            raise SystemExit(1)
        trials = TrialBook(clips)
        print(f"[replay] 已載入 {len(clips)} 段錄影: {args.source_list}")
    elif args.trial_plan:
        trials = TrialBook.load(args.trial_plan)
        print(f"[trial] 已載入 {len(trials.rows)} 筆測試場次: {args.trial_plan}")
    if args.measure:
        # 在算雜湊、載模型之前先講，操作者才來得及在開始收資料前改用容器
        warn_if_cpu_only()
        recorder = Recorder(args.measure)
        # 模型檔的 SHA-256 要在跑之前算。事後補算證明不了當時用的是同一份，
        # 而「修改前後比的是同一個 baseline」整個論證都靠這個。
        print("[measure] 計算模型檔 SHA-256（大檔需要數秒）…")
        recorder.write_manifest(build_manifest(
            params={
                "similarity_threshold": args.threshold,
                "margin_threshold": args.margin,
                "resample_every": args.resample_every,
                "min_samples_to_emit": args.min_samples,
                "max_samples": args.max_samples,
                "min_crop_px": args.min_crop_px,
                "min_det_confidence": args.min_det_conf,
                "min_sharpness": args.min_sharpness,
                "crop_padding": args.crop_padding,
                "track_appearance_min": args.track_appearance_min,
                "dedup_window_sec": args.dedup_window,
                "dedup_similarity": args.dedup_similarity,
                "min_vote_share": args.min_vote_share,
                "verify_every": args.verify_every,
                "retry_max_age_sec": args.retry_max_age,
                # 實際值要等權重載入後才知道，見下方的 update_manifest(class_split=…)
                "class_split": CLASS_SPLIT,
                # 設定值。實際開不開要看權重有沒有 hand 類別，見下方的
                # update_manifest(placement=…)
                "placement": placement_fsm.manifest_block(
                    _RECOG_CFG.placement, False, "權重載入前，尚未決定",
                    basket_roi, roi_source),
                "camera_stall_sec": CAMERA_STALL_SEC,
                "recognition_config": str(_RECOG_CFG.source_path),
                "temporal_window": TEMPORAL_WINDOW,
                "forget_after_frames": FORGET_AFTER_FRAMES,
                "search_top_k": SEARCH_TOP_K,
                "edge_margin_px": EDGE_MARGIN_PX,
                "edge_sides": list(EDGE_SIDES),
                "bytetrack": {
                    "track_activation_threshold": 0.50,
                    "minimum_matching_threshold": 0.8,
                    "minimum_consecutive_frames": 3,
                    "lost_track_buffer": FORGET_AFTER_FRAMES,
                    "frame_rate": 30,
                },
                "source": args.source,
                "server": args.server,
                "trial_plan": args.trial_plan,
            },
            artifacts={
                "yolo_weights": _artifact_for_manifest(args.weights, "pt"),
                "dinov2_onnx": _artifact_for_manifest(args.onnx, "onnx"),
                "feature_library": _artifact_for_manifest(args.features, "features"),
                "product_db": "smart_cart.db",
                # YOLO 若以 TensorRT engine 執行，真正跑的是這個檔而不是 .pt
                "yolo_engine": "models/pt/best.engine",
            },
            operator=args.operator,
            site_note=args.site_note,
        ))

    # ── 1. 連線至後端 ──────────────────────────────────────────────────────────
    sio = sio_lib.Client(reconnection=True, reconnection_delay=2)
    # 後端若設了 AI_TOKEN，未帶金鑰的連線送出的商品訊號會被拒絕
    # 一律帶上 client 標記，後端才認得出這是視覺端並回報驗證結果。
    # 少了這個，金鑰設錯時連線看似正常，但每一筆商品訊號都會被靜默丟棄。
    _auth = {"client": "vision", "token": os.environ.get("AI_TOKEN", "")}

    # 後端一連上就送購物車內容，要在連線之前註冊。pipeline 載入模型要十幾秒，先存著，
    # 否則重啟時籃內的商品會因為副本是空的又加一次
    cart_ledger = CartLedger()

    @sio.on("cart_counts")
    def _on_cart_counts(data):
        """後端購物車內容變了。"""
        cart_ledger.replace(data.get("counts") or {})


    @sio.on("ai_auth")
    def _on_ai_auth(data):
        if data.get("ok"):
            if data.get("enforced"):
                print("[Socket.IO] 金鑰驗證通過，已被後端認可為視覺端")
            else:
                print("[Socket.IO][WARN] 後端未設定 AI_TOKEN，任何人都能寫入購物車")
        else:
            print("=" * 68)
            print("[錯誤] 後端拒絕本視覺端的金鑰。")
            print("       連線看起來正常，但送出的商品訊號會被全部丟棄。")
            print("       請確認 main.py 與 app.py 兩邊的 AI_TOKEN 設成相同的值。")
            print("=" * 68)
    for attempt in range(1, 6):                       # 啟動時最多重試 5 次
        try:
            sio.connect(args.server, auth=_auth)
            print(f"已連線至後端: {args.server}")
            break
        except Exception as e:
            print(f"[WARN] 連線後端失敗 ({attempt}/5): {e}")
            time.sleep(3)
    else:
        # python-socketio 的自動重連只在「成功連過一次」之後才生效，初次就失敗
        # 的話它不會再嘗試，所以這裡自己開一條背景執行緒持續重試。
        # 注意：補送佇列在記憶體中，程序重啟不會保留，且滿 200 筆會丟棄最舊的。
        print("[WARN] 無法連線至後端，AI 辨識仍會執行，訊號暫存於記憶體佇列")
        print("[WARN] 佇列不跨重啟保存；將於背景持續嘗試連線")

        def _retry_connect():
            while not sio.connected:
                time.sleep(5)
                try:
                    sio.connect(args.server, auth=_auth)
                    print(f"已連線至後端: {args.server}")
                    return
                except Exception:
                    pass

        threading.Thread(target=_retry_connect, daemon=True).start()

    # ── 2. 初始化 pipeline ─────────────────────────────────────────────────────
    if args.build_library:
        lib_path = resolve_artifact_path(args.features, "features")
        lib_path.unlink(missing_ok=True)
        print(f"已刪除 {lib_path}，將從 '{PRODUCT_ROOT}' 重建")

    pipeline = SmartCartPipeline(
        sio=sio,
        yolo_weights=args.weights,
        features_pkl=args.features,
        onnx_path=args.onnx,
        similarity_threshold=args.threshold,
        resample_every=args.resample_every,
        min_samples_to_emit=args.min_samples,
        max_samples=args.max_samples,
        margin_threshold=args.margin,
        dedup_window=args.dedup_window,
        dedup_similarity=args.dedup_similarity,
        min_crop_px=args.min_crop_px,
        min_det_confidence=args.min_det_conf,
        min_sharpness=args.min_sharpness,
        crop_padding=args.crop_padding,
        track_appearance_min=args.track_appearance_min,
        min_vote_share=args.min_vote_share,
        verify_every=args.verify_every,
        retry_max_age=args.retry_max_age,
        recorder=recorder,
        trials=trials,
        basket_roi=basket_roi,
        roi_source=roi_source,
    )
    pipeline.cart_ledger = cart_ledger

    if recorder is not None:
        # 模型已經載好，這裡拿到的是真正在跑的 provider，比啟動前那次檢查權威。
        # 寫進 manifest 之後，事後看數據就能分辨這批是 GPU 還是 CPU 量的。
        ort_info = describe_session(
            getattr(pipeline.feature_lib.embedder, "ort_session", None))
        recorder.update_manifest(onnx_runtime=ort_info)
        warn_if_session_is_cpu(ort_info)
        recorder.update_manifest(
            class_split=pipeline.class_split.describe(pipeline.yolo.names),
            yolo_agnostic_nms=pipeline.class_split.agnostic_nms,
            placement=pipeline.placement_info)

    @sio.on("manual_item_added")
    def _on_manual_item_added(data):
        """顧客從無法辨識提示手動加入。主迴圈下一幀才套用。"""
        if data.get("event_id") and data.get("db_key"):
            pipeline.note_manual_add(data["event_id"], data["db_key"])

    @sio.on("ai_signal_result")
    def _on_signal_result(data):
        """
        emit 是射後不理的，後端把訊號丟掉時視覺端原本無從得知，而該物件已被標記
        為已送出、永遠不會再試——顧客在登入前或結帳中放入的商品就這樣消失了。
        暫時性的拒絕改成排入佇列稍後重送。
        """
        if recorder is not None:
            # 後端把送出時帶的量測欄位原樣回拋，event_id 讓這筆回覆對得回
            # emits.csv 的某一列；沒有它就只能靠時間猜，同一秒內兩筆就分不清。
            echoed = data.get("payload") or {}
            event_id = echoed.get("event_id") or ""
            if event_id:
                recorder.ack(
                    event_id=event_id, ack_ts=now_ts(),
                    trial_id=echoed.get("trial_id", ""),
                    added=int(bool(data.get("added"))),
                    note=data.get("note") or "",
                    backend_recv_ts=data.get("recv_ts"),
                    backend_db_done_ts=data.get("db_done_ts"),
                    backend_db_ms=data.get("db_ms"),
                )

        event_id = (data.get("payload") or {}).get("event_id") or ""
        if data.get("added"):
            # 後端先送 cart_counts 才回這一筆，副本不會有少算的空檔
            pipeline.cart_ledger.resolve(event_id)
            return
        note = data.get("note")
        if note in ("no_active_cart", "cart_checking_out"):
            pipeline.requeue(data.get("payload"), delay=5.0)
            print(f"[Socket.IO] 後端暫時無法接收（{note}），5 秒後重送")
        else:
            pipeline.cart_ledger.resolve(event_id)
            print(f"[Socket.IO] 後端拒絕此訊號（{note}），不重送")

    source = int(args.source) if args.source.isdigit() else args.source

    broadcaster = None
    if args.stream_port > 0:
        broadcaster = FrameBroadcaster()
        start_mjpeg_server(broadcaster, args.stream_port)

    # ── 3. 執行 ───────────────────────────────────────────────────────────────
    try:
        run(
            source=source,
            pipeline=pipeline,
            show=not args.no_show,
            save=args.save,
            output_path=args.output,
            broadcaster=broadcaster,
            recorder=recorder,
            trials=trials,
            clips=clips,
            reset_between_clips=args.reset_between_clips,
            record_raw=args.record_raw,
        )
    finally:
        if sio and sio.connected:
            # 先斷線再收檔：在途的 ack 還有機會進到 acks.csv
            sio.disconnect()
            print("Socket.IO 已斷線。")
        if recorder is not None:
            recorder.close()
