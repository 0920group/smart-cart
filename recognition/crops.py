"""偵測框 → 裁切圖，以及推論前的品質閘。

抽出來的理由很實際：評估用的裁切必須和現場跑的裁切一模一樣，否則量到的
數字描述的是另一套系統。main.py 與 tools/make_eval_crops.py 共用這裡，
參數來自 config.yaml 的 detect 區塊。

品質閘全部是數值比較，成本可忽略，所以放在推論之前——不合格的幀不該消耗
GPU，也不該消耗取樣預算。門檻的來歷見 config.yaml 的註解。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CropSettings:
    min_crop_px: int = 96
    edge_margin_px: int = 8
    min_det_confidence: float = 0.50
    min_sharpness: float = 0.0
    crop_padding: float = 0.08
    # 哪幾邊貼著算 at_edge。預設四邊（原本的行為）。拿掉 top 可以救回瓶頂超出上緣的
    # 高瓶子，但目前的 Library 下加錯變多，先不開
    edge_sides: tuple = ("left", "right", "top", "bottom")


def crop_object(
    frame: np.ndarray,
    bbox: Sequence[float],
    mask: Optional[np.ndarray] = None,
    padding: float = 0.0,
) -> Optional[Image.Image]:
    """BGR 影格 + bbox → RGB 的 PIL 裁切圖；框無效時回 None。

    padding 是往外擴，不是往內縮：實測補中性邊框反而 +1.2~2.4pp，推測 YOLO
    的框會略微切掉商品邊緣。
    """
    import cv2

    x1, y1, x2, y2 = map(float, bbox)
    if padding > 0:
        dw, dh = (x2 - x1) * padding, (y2 - y1) * padding
        x1, y1, x2, y2 = x1 - dw, y1 - dh, x2 + dw, y2 + dh
    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    if mask is not None:
        canvas = frame.copy()
        canvas[~mask] = 255          # 背景填白，讓主幹看到乾淨輪廓
        crop_bgr = canvas[y1:y2, x1:x2]
    else:
        crop_bgr = frame[y1:y2, x1:x2]
    return Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))


def reject_reason(
    bbox: Sequence[float],
    frame_shape: Sequence[int],
    settings: CropSettings,
    confidence: Optional[float] = None,
) -> Optional[str]:
    """這個偵測值不值得花一次主幹推論？回傳拒絕原因，None 代表可用。"""
    if confidence is not None and confidence < settings.min_det_confidence:
        return f"conf{confidence:.2f}"

    x1, y1, x2, y2 = map(float, bbox)
    h, w = frame_shape[:2]
    if min(x2 - x1, y2 - y1) < settings.min_crop_px:
        return "too_small"
    m = settings.edge_margin_px
    touch = {"left": x1 <= m, "top": y1 <= m, "right": x2 >= w - m, "bottom": y2 >= h - m}
    if any(touch[side] for side in settings.edge_sides):
        return "at_edge"             # 貼著畫面邊緣，商品多半只露出一部分
    return None


def is_blurry(crop: Optional[Image.Image], min_sharpness: float) -> bool:
    """Laplacian 變異數低於門檻視為模糊。min_sharpness <= 0 代表停用。"""
    import cv2

    if crop is None or min_sharpness <= 0:
        return False
    gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
    # bool() 不是裝飾：numpy 的比較回傳 np.bool_，呼叫端拿去和 True 比對會失敗
    return bool(cv2.Laplacian(gray, cv2.CV_64F).var() < min_sharpness)


def sharpness(crop: Image.Image) -> float:
    """Laplacian 變異數本身，供產生裁切時挑最清楚的幾張。"""
    import cv2

    gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
