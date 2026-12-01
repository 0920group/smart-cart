"""
外觀幾乎一樣、只差顏色的兩款商品，用顏色輔助判斷（米漿、豆漿）。

光泉原味米漿和原味鮮豆漿的紙盒版面幾乎相同，DINOv2 的分數差常常只有 0.01–0.1，認錯和
認對時差不多。米漿整盒是米橘色，豆漿是白底帶綠。

只看商品本身：YOLO 的 mask 內、扣掉手的 mask（皮膚的色相和米橘色很近）。裁切的背景
已經填白，不算進去。這裡只放不碰模型的部分。
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class PairColor:
    """顏色判斷的設定。enabled=False 時完全不介入（舊設定檔沒有這一節，照舊）。"""

    enabled: bool = False
    warm: str = "rice milk"              # 米橘色的那一款
    cool: str = "soy milk"               # 白底的那一款
    hue_range: Tuple[int, int] = (8, 25)     # OpenCV HSV 的 H（0–179），米橘色
    sat_min: int = 50
    val_min: int = 80
    warm_min: float = 0.5                # 米橘色比例 ≥ 這個值 → warm
    cool_max: float = 0.2                # ≤ 這個值 → cool；中間不投票
    min_pixels: int = 400                # 商品像素太少（大半被擋住）不判斷

    @property
    def labels(self) -> Tuple[str, str]:
        return (self.warm, self.cool)

    def applies(self, top: str, runner_up: Optional[str] = None) -> bool:
        """
        第一名是這一對的其中一款就判斷。不要求第二名是另一款（米漿常常第一名是
        豆漿、第二名是別的商品，只看第二名的話顏色不會介入，每次都投回豆漿）。runner_up 只為相容保留。
        """
        return self.enabled and top in self.labels


def warm_fraction(crop_bgr: np.ndarray, obj: np.ndarray, hand: Optional[np.ndarray],
                  cfg: PairColor) -> Optional[float]:
    """商品像素裡米橘色的比例；像素太少回 None。"""
    import cv2

    px = obj.astype(bool)
    if hand is not None:
        px &= ~hand.astype(bool)
    if int(px.sum()) < cfg.min_pixels:
        return None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0][px], hsv[..., 1][px], hsv[..., 2][px]
    lo, hi = cfg.hue_range
    warm = (h >= lo) & (h <= hi) & (s >= cfg.sat_min) & (v >= cfg.val_min)
    return float(warm.mean())


def decide(frac: Optional[float], cfg: PairColor) -> Optional[str]:
    """這一票投哪一款；看不清楚（中間、像素不夠）回 None＝不投票。"""
    if frac is None:
        return None
    if frac >= cfg.warm_min:
        return cfg.warm
    if frac <= cfg.cool_max:
        return cfg.cool
    return None
