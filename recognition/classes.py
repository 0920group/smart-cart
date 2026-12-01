"""偵測結果依類別分流。

兩類權重（`hand`、`product`）的手也會被框出來。不分流的話，手會被追蹤、
送去 DINOv2 辨識，可能被當成商品加進購物車。main.py 與評估裁切工具共用
這裡的判斷，評估量到的才是同一套系統。

分流由 `detect.class_split` 明確開關，不從類別名稱猜：退路版本的 best.pt
是 32 類商品偵測器，「找不到 hand 就報錯」會讓它一啟動就失敗。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

HAND = "hand"
PRODUCT = "product"


class ClassSplitError(ValueError):
    """開啟分流，但權重的類別裡沒有 hand 或 product。"""


@dataclass(frozen=True)
class ClassSplit:
    enabled: bool
    # NMS 是否不分類別。關閉分流時 NMS 不分類別（32 類權重會把同一件
    # 商品框成 milk 與 rice milk 兩個框）；開啟時要分類別，手拿著商品時兩個
    # 框大量重疊，不分類別會把其中一個刪掉
    agnostic_nms: bool
    product_id: Optional[int] = None
    hand_id: Optional[int] = None

    def describe(self, names: Optional[Mapping[int, str]] = None) -> Dict[str, object]:
        """寫進 manifest 的內容。"""
        info: Dict[str, object] = {
            "enabled": self.enabled,
            "agnostic_nms": self.agnostic_nms,
            "product_id": self.product_id,
            "hand_id": self.hand_id,
        }
        if names is not None:
            info["model_names"] = {int(k): str(v) for k, v in names.items()}
        return info


DISABLED = ClassSplit(enabled=False, agnostic_nms=True)


def resolve_class_split(names: Mapping[int, str], enabled: bool) -> ClassSplit:
    """依開關與 `model.names` 決定分流方式。類別編號一律查名稱，不寫死。"""
    if not enabled:
        return DISABLED
    by_name = {str(v): int(k) for k, v in names.items()}
    missing = [c for c in (HAND, PRODUCT) if c not in by_name]
    if missing:
        raise ClassSplitError(
            f"detect.class_split 已開啟，但權重沒有類別 {missing}"
            f"（model.names = {dict(names)}）。退路版本的 32 類 best.pt 要關閉分流")
    return ClassSplit(enabled=True, agnostic_nms=False,
                      product_id=by_name[PRODUCT], hand_id=by_name[HAND])


def split_detections(detections, split: ClassSplit) -> Tuple[object, object]:
    """
    回傳 (要追蹤的商品, 手)。都是 supervision.Detections，mask 跟著一起篩。
    關閉分流時全部當商品、手是空的，和分流前的行為相同。
    """
    import supervision as sv

    if not split.enabled:
        return detections, sv.Detections.empty()
    if len(detections) == 0:
        return detections, sv.Detections.empty()
    class_id = np.asarray(detections.class_id)
    return (detections[class_id == split.product_id],
            detections[class_id == split.hand_id])
