"""ReID: OSNet embeddings plus the gallery-max matching scheme.

Gallery-max (compare a probe against every stored sample and take the best) is
what the offline evaluation validated: it separated same/different far better
than matching against a single enrolment shot.
"""

from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
from typing import Literal, Optional, Protocol, Sequence

import numpy as np

from .config import Config
from .types import Person

TARGET_SIZE = (128, 256)  # (w, h) expected by the exported OSNet
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# 誰要求把這一張存進 gallery。錨點只收前兩者，見 AnchoredScorer。
# "enroll" 是綁定後建檔期（ENROLLING）收的樣本，和 "bind" 一樣進錨點區。
EnrollSource = Literal["bind", "window", "enroll", "auto"]
ANCHOR_SOURCES = ("bind", "window", "enroll")

# COCO-17：頭部取鼻子與雙眼，與 analysis_g1 的 `head 可見` 定義一致。
NOSE, L_EYE, R_EYE = 0, 1, 2
L_SHOULDER_KP, R_SHOULDER_KP = 5, 6
# 判斷頭／肩是否可見的關鍵點信心門檻，以及 bbox 距畫面上緣的容差（px）。
# anchored 模式的品質閘與 state_machine 的 verify 品質閘（規則 Q）共用這一份。
QUALITY_KP_CONF = 0.5
TOP_EDGE_TOL_PX = 2.0
# nose 低於這個值才算背對，沿用 analysis_g1 的定義。
NOSE_BACK_MAX = 0.3


def keypoint_conf(person: Person) -> Optional[np.ndarray]:
    """回傳 (17,) 的關鍵點信心；拿不到或形狀不對時回 None。"""
    kp = getattr(person, "keypoints", None)
    if kp is None:
        return None
    kp = np.asarray(kp, dtype=np.float32)
    if kp.ndim != 2 or kp.shape[0] <= R_SHOULDER_KP or kp.shape[1] < 3:
        return None
    return kp[:, 2]


def head_visible(conf: np.ndarray) -> bool:
    return bool(conf[NOSE] > QUALITY_KP_CONF or conf[L_EYE] > QUALITY_KP_CONF
                or conf[R_EYE] > QUALITY_KP_CONF)


def shoulders_visible(conf: np.ndarray) -> bool:
    return bool(conf[L_SHOULDER_KP] > QUALITY_KP_CONF
                and conf[R_SHOULDER_KP] > QUALITY_KP_CONF)


def bbox_touches_top(person: Person) -> bool:
    return float(person.bbox[1]) <= TOP_EDGE_TOL_PX


def orientation(person: Person) -> str:
    """analysis_g1 的朝向分類：front / back / unknown。

    注意這條規則只要 nose > 0.5 就判 front，會把側面算成正面——
    見 `docs/b0_findings.md` 第 6 節的但書。
    """
    conf = keypoint_conf(person)
    if conf is None:
        return "unknown"
    if head_visible(conf) and conf[NOSE] > QUALITY_KP_CONF:
        return "front"
    if shoulders_visible(conf) and conf[NOSE] < NOSE_BACK_MAX:
        return "back"
    return "unknown"


def is_truncated(person: Person) -> Optional[bool]:
    """analysis_g1 的截斷定義：頭與雙肩都不可見，或 bbox 碰到畫面上緣。

    判斷不出來（沒有 bbox 或關鍵點）時回 None，由呼叫端決定怎麼處理。
    """
    bbox = getattr(person, "bbox", None)
    if bbox is None or len(bbox) != 4:
        return None
    conf = keypoint_conf(person)
    if conf is None:
        return None
    hidden = not head_visible(conf) and not shoulders_visible(conf)
    return bool(hidden or bbox_touches_top(person))


def verify_defer_reason(person: Person) -> Optional[str]:
    """規則 Q：verify 輪到時該不該延後。回傳原因，None 代表可以正常比對。

    「截斷」或「朝向 unknown」就延後。判斷不出來時（沒有 bbox、沒有關鍵點）
    一樣延後——這種畫面本來就不該拿來決定要不要放掉目標。
    """
    bbox = getattr(person, "bbox", None)
    if bbox is None or len(bbox) != 4:
        return "no_bbox"
    if keypoint_conf(person) is None:
        return "no_keypoints"
    if is_truncated(person):
        return "truncated"
    if orientation(person) == "unknown":
        return "orientation_unknown"
    return None


def quality_reject_reason(person: Person) -> Optional[str]:
    """anchored 模式的畫面品質閘：回傳拒收原因，None 代表通過。

    條件是「頭可見或雙肩可見（conf > 0.5），而且 bbox 沒有碰到畫面上緣」。
    判斷不出來時（沒有 bbox、沒有關鍵點）一律拒收而不是放行——收進一張
    品質不明的樣本，正是 FIFO gallery 現在會踩的坑。
    """
    bbox = getattr(person, "bbox", None)
    if bbox is None or len(bbox) != 4:
        return "no_bbox"
    conf = keypoint_conf(person)
    if conf is None:
        return "no_keypoints"
    if not (head_visible(conf) or shoulders_visible(conf)):
        return "head_and_shoulders_hidden"
    if bbox_touches_top(person):
        return "bbox_touches_top"
    return None


def l2_normalize(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 1:
        return emb / max(float(np.linalg.norm(emb)), 1e-12)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def crop_person(frame: np.ndarray, person: Person) -> Optional[np.ndarray]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in person.bbox]
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2].copy()


def embed_person(encoder, frame: np.ndarray, person: Person) -> Optional[np.ndarray]:
    """Crop `person` out of `frame` and embed it; None when there is nothing to embed."""
    if frame is None:
        return None
    crop = crop_person(frame, person)
    if crop is None or crop.size == 0:
        return None
    return encoder.embed(crop)


class Gallery:
    """Bounded FIFO of embeddings for one identity."""

    def __init__(self, max_samples: int = 20):
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        self.max_samples = max_samples
        self._samples: deque[np.ndarray] = deque(maxlen=max_samples)

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def is_empty(self) -> bool:
        return not self._samples

    def clear(self) -> None:
        self._samples.clear()

    def add_sample(self, embedding: np.ndarray) -> None:
        """Store one L2-normalised embedding, evicting the oldest past capacity."""
        emb = l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
        self._samples.append(emb)

    def max_similarity(self, embedding: np.ndarray) -> float:
        """Best cosine similarity against any stored sample; 0.0 when empty."""
        if not self._samples:
            return 0.0
        probe = l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
        return float(np.max(np.stack(self._samples) @ probe))

    def similarities(self, embedding: np.ndarray) -> np.ndarray:
        if not self._samples:
            return np.zeros((0,), dtype=np.float32)
        probe = l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
        return (np.stack(self._samples) @ probe).astype(np.float32)


class ReidEncoder:
    """OSNet ONNX wrapper. Imports cv2/onnxruntime lazily so the rest of the
    package stays importable in environments that lack them."""

    def __init__(self, onnx_path: Path | str, providers: Sequence[str] | None = None):
        import onnxruntime as ort  # noqa: PLC0415 - lazy on purpose

        self.onnx_path = str(onnx_path)
        self.session = ort.InferenceSession(
            self.onnx_path,
            providers=list(providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        )
        self.input_name = self.session.get_inputs()[0].name

    @property
    def providers(self) -> list[str]:
        return list(self.session.get_providers())

    @staticmethod
    def preprocess(image_bgr: np.ndarray) -> np.ndarray:
        import cv2  # noqa: PLC0415 - lazy on purpose

        img = cv2.resize(image_bgr, TARGET_SIZE)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.transpose((img - _MEAN) / _STD, (2, 0, 1))

    def embed_batch(self, images_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if not images_bgr:
            return np.zeros((0, 512), dtype=np.float32)
        batch = np.stack([self.preprocess(im) for im in images_bgr]).astype(np.float32)
        out = self.session.run(None, {self.input_name: batch})[0].astype(np.float32)
        return l2_normalize(out)

    def embed(self, image_bgr: np.ndarray) -> np.ndarray:
        return self.embed_batch([image_bgr])[0]


class ReidScorer(Protocol):
    """What the state machine needs from ReID; lets tests inject a fake."""

    def enroll(
        self, frame: np.ndarray, person: Person, *, source: EnrollSource = "auto"
    ) -> bool: ...

    def score(self, frame: np.ndarray, person: Person) -> Optional[float]: ...

    def reset(self) -> None: ...

    @property
    def sample_count(self) -> int: ...


class OsnetScorer:
    """ReidScorer backed by a real encoder and one Gallery."""

    def __init__(self, encoder: ReidEncoder, config: Config):
        self.encoder = encoder
        self.config = config
        self.gallery = Gallery(max_samples=config.gallery_max_samples)

    @property
    def sample_count(self) -> int:
        return len(self.gallery)

    def reset(self) -> None:
        self.gallery.clear()

    def _embed_person(self, frame: np.ndarray, person: Person) -> Optional[np.ndarray]:
        return embed_person(self.encoder, frame, person)

    def enroll(
        self, frame: np.ndarray, person: Person, *, source: EnrollSource = "auto"
    ) -> bool:
        """`source` is accepted for interface parity with AnchoredScorer and
        deliberately ignored here: FIFO treats every enrolment the same."""
        emb = self._embed_person(frame, person)
        if emb is None:
            return False
        self.gallery.add_sample(emb)
        return True

    def score(self, frame: np.ndarray, person: Person) -> Optional[float]:
        if self.gallery.is_empty:
            return None
        emb = self._embed_person(frame, person)
        if emb is None:
            return None
        return self.gallery.max_similarity(emb)


class AnchoredScorer:
    """實驗性的 anchored gallery，預設不啟用（`Config.gallery_mode == "fifo"`）。

    FIFO gallery 在實車錄影上量到的問題：verify 通過就自動補一張，間隔等於
    `verify_interval_s`，於是綁定時建檔的那張約 23 秒後就被擠出去，之後每次
    verify 都只是在跟 1.5 秒前的自己比對。

    這裡把 gallery 拆成兩區：

    - **錨點區**：只收綁定時的 enroll 與明確的建檔呼叫（runner 的
      `--enroll-windows`）。自動補入永遠進不了這一區，所以錨點不會被擠掉；
      錨點區滿了才在錨點之間做 FIFO。
    - **短期區**：只收「verify 通過後自動補入」的樣本，而且要同時通過
      「只對錨點區算出的分數 >= `reid_reacquire_th`」與 `quality_reject_reason`
      的畫面品質閘。滿了就在短期樣本之間做 FIFO。

    verify 與 reacquire 的分數是兩區的最大值，算法與 FIFO 版相同。拒收原因
    累積在 `counters` 裡，供離線分析取用；決策 CSV 的欄位不受影響。
    """

    def __init__(self, encoder: ReidEncoder, config: Config):
        self.encoder = encoder
        self.config = config
        self.anchor = Gallery(max_samples=config.anchor_max_samples)
        self.rolling = Gallery(max_samples=config.rolling_max_samples)
        self.counters: Counter[str] = Counter()
        self.last_reject_reason: Optional[str] = None

    @property
    def sample_count(self) -> int:
        return len(self.anchor) + len(self.rolling)

    @property
    def anchor_count(self) -> int:
        return len(self.anchor)

    @property
    def rolling_count(self) -> int:
        return len(self.rolling)

    def reset(self) -> None:
        self.anchor.clear()
        self.rolling.clear()

    def _embed_person(self, frame: np.ndarray, person: Person) -> Optional[np.ndarray]:
        return embed_person(self.encoder, frame, person)

    def _reject(self, reason: str) -> bool:
        self.counters[f"rejected_{reason}"] += 1
        self.last_reject_reason = reason
        return False

    def enroll(
        self, frame: np.ndarray, person: Person, *, source: EnrollSource = "auto"
    ) -> bool:
        if source in ANCHOR_SOURCES:
            emb = self._embed_person(frame, person)
            if emb is None:
                return self._reject("no_crop")
            self.anchor.add_sample(emb)
            self.counters["admitted_anchor"] += 1
            self.last_reject_reason = None
            return True

        # 自動補入。品質閘先判：不合格就不必付一次 ONNX 推論的代價，
        # 拒收原因取第一個不成立的條件。
        reason = quality_reject_reason(person)
        if reason is not None:
            return self._reject(reason)
        if self.anchor.is_empty:
            return self._reject("anchor_empty")
        emb = self._embed_person(frame, person)
        if emb is None:
            return self._reject("no_crop")
        anchor_score = self.anchor.max_similarity(emb)
        if anchor_score < self.config.reid_reacquire_th:
            return self._reject("below_anchor_threshold")
        self.rolling.add_sample(emb)
        self.counters["admitted_rolling"] += 1
        self.last_reject_reason = None
        return True

    def score(self, frame: np.ndarray, person: Person) -> Optional[float]:
        if self.anchor.is_empty and self.rolling.is_empty:
            return None
        emb = self._embed_person(frame, person)
        if emb is None:
            return None
        scores = [g.max_similarity(emb) for g in (self.anchor, self.rolling) if not g.is_empty]
        return float(max(scores))


def build_gallery_scorer(encoder: ReidEncoder, config: Config):
    """Pick the scorer implementation named by `config.gallery_mode`."""
    if config.gallery_mode == "anchored":
        return AnchoredScorer(encoder, config)
    return OsnetScorer(encoder, config)
