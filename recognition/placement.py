"""放置判斷的幾何計算：純函式，沒有狀態、沒有副作用。

放置確認（決策 #3）＝商品在籃底 ROI 內、**而且**連續 N 幀沒碰到手、**而且**位置
靜止。狀態機在 placement_fsm.py；這裡只回答「這一幀的幾何是什麼」，所以狀態機出錯時
可以先排除幾何計算。

座標慣例：
- mask 是 H×W 的 bool 陣列，和 YOLO-seg 輸出的解析度相同（等於畫面解析度）
- 多邊形在設定檔裡是 0–1 正規化座標（`basket_roi`，順序遠左、遠右、近右、近左），
  用 `poly_to_pixels` 換成像素後，再交給這裡的函式
- 點是 (x, y) 像素，x 向右、y 向下

門檻都在 config.yaml 的 placement 區塊，**全部未校正**。
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

from .roi import point_in_quad

Point = Tuple[float, float]

# hand_contact 先把 mask 縮小這麼多倍再算。膨脹與求交集是每幀、每條軌跡都要做的，
# 1280x720 的 mask 縮成 320x180，成本降到 1/16；接觸判斷只需要知道「有沒有碰到、
# 碰到多少」，4 px 的誤差不影響結果
CONTACT_DOWNSCALE = 4


def poly_to_pixels(poly: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    """0–1 正規化的多邊形 → 像素座標，形狀 (N, 2) 的 float 陣列。"""
    if width <= 0 or height <= 0:
        raise ValueError(f"畫面尺寸不合理：{width}x{height}")
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    return pts * np.array([width, height], dtype=np.float64)


def _union(masks: Sequence[np.ndarray], shape: Tuple[int, ...]) -> np.ndarray:
    out = np.zeros(shape[:2], dtype=bool)
    for m in masks:
        out |= m
    return out


def hand_contact(product_mask: np.ndarray, hand_masks: Sequence[np.ndarray],
                 dilate_px: float) -> float:
    """
    手部 mask 膨脹 dilate_px 之後，和商品 mask 重疊的面積 ÷ 商品面積（0–1）。

    膨脹是因為手抓著商品時，兩個 mask 的邊界常常差幾個像素沒有真的重疊。
    mask 先縮成 1/CONTACT_DOWNSCALE 再算，dilate_px 用原解析度的像素表示。
    沒有手或商品 mask 是空的，回傳 0。
    """
    if not hand_masks:
        return 0.0
    s = CONTACT_DOWNSCALE
    prod = product_mask[::s, ::s]
    area = int(prod.sum())
    if area == 0:
        return 0.0
    hands = _union([h[::s, ::s] for h in hand_masks], prod.shape)
    if not hands.any():
        return 0.0
    r = int(math.ceil(max(0.0, dilate_px) / s))
    if r > 0:
        import cv2

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        hands = cv2.dilate(hands.astype(np.uint8), kernel).astype(bool)
    return float((hands & prod).sum()) / area


def _bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """mask 的外接框 (x1, y1, x2, y2)，x2／y2 不含；空 mask 回 None。"""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def hand_occlusion(product_mask: np.ndarray, hand_masks: Sequence[np.ndarray]) -> float:
    """
    手蓋住商品外接框的比例（0–1）。

    用框不用商品 mask：手蓋住的那一塊，商品 mask 本來就不會有（被手擋住了），
    只看 mask 會以為沒被遮。這個值高的時候，商品 mask 不完整，接地點與靜止判斷都不可靠。
    """
    box = _bbox(product_mask)
    if box is None or not hand_masks:
        return 0.0
    x1, y1, x2, y2 = box
    hands = _union([h[y1:y2, x1:x2] for h in hand_masks], (y2 - y1, x2 - x1))
    return float(hands.sum()) / ((x2 - x1) * (y2 - y1))


def footpoint(mask: np.ndarray) -> Optional[Point]:
    """
    mask 最底部那一列的中點 (x, y)。斜俯拍時代表商品的接地點：框的中心會往遠端偏，
    底緣比較接近實際位置（tools/shot_judge.py 的 anchor 用框的底邊中點，這裡用 mask，
    不受框的外擴影響）。空 mask 回 None。
    """
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    y = int(rows[-1])
    xs = np.flatnonzero(mask[y])
    return (float(xs[0] + xs[-1]) / 2.0, float(y))


def in_polygon(pt: Point, poly: Sequence[Sequence[float]]) -> bool:
    """點是否在多邊形內（射線法，凸凹都可以）。點和多邊形要用同一種座標。"""
    return point_in_quad((float(pt[0]), float(pt[1])),
                         [(float(x), float(y)) for x, y in poly])


def inside_ratio(mask: np.ndarray, poly: Sequence[Sequence[float]]) -> float:
    """mask 有多少比例落在多邊形（像素座標）內（0–1）。空 mask 回傳 0。"""
    area = int(mask.sum())
    if area == 0:
        return 0.0
    import cv2

    region = np.zeros(mask.shape[:2], dtype=np.uint8)
    cv2.fillPoly(region, [np.round(np.asarray(poly, dtype=np.float64)).astype(np.int32)], 1)
    return float((mask & region.astype(bool)).sum()) / area


class MotionWindow:
    """
    最近 n 幀的中心點，判斷這段時間內有沒有在動。

    門檻以畫面對角線的比例表示（`still_frac`），換解析度不用重調。「靜止」＝窗內
    所有點的外接框對角線 ≤ still_frac × 畫面對角線；窗還沒滿之前一律不算靜止，
    剛出現的軌跡不能直接被當成放好了。
    """

    def __init__(self, n: int, still_frac: float, width: int, height: int):
        if n < 2:
            raise ValueError(f"MotionWindow 至少要 2 幀，收到 {n}")
        if width <= 0 or height <= 0:
            raise ValueError(f"畫面尺寸不合理：{width}x{height}")
        self.n = n
        self.threshold_px = still_frac * math.hypot(width, height)
        self._pts: Deque[Point] = deque(maxlen=n)

    def push(self, pt: Point) -> None:
        self._pts.append((float(pt[0]), float(pt[1])))

    def reset(self) -> None:
        self._pts.clear()

    @property
    def full(self) -> bool:
        return len(self._pts) == self.n

    def span(self) -> float:
        """窗內所有點的外接框對角線（像素）；不到 2 點時是 0。"""
        if len(self._pts) < 2:
            return 0.0
        xs: List[float] = [p[0] for p in self._pts]
        ys: List[float] = [p[1] for p in self._pts]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys))

    def is_still(self) -> bool:
        return self.full and self.span() <= self.threshold_px
