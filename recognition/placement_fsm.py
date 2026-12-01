"""放置狀態機：每條商品軌跡在 OUTSIDE／HELD／PLACED 之間的轉換。

不依賴 YOLO、DINOv2。輸入是這一幀的商品 mask、過濾後的手部 mask、ROI，輸出是
新狀態與轉換事件；main.py 只負責把事件接到送出流程上。幾何計算在
recognition/placement.py，這裡不重算。

```
OUTSIDE ──mask 過半在籃框內──→ HELD ──連續 N 幀沒碰到手＋靜止＋接地點在籃底──→ PLACED
   ↑                              │
   └──── 還在手上就離開籃框：放棄（abandoned），回到 OUTSIDE，票數保留
```

- 進出籃框用 mask 面積比例（`rim_inside_min`），不用接地點：斜拍有視差，籃底近端的
  商品，接地點會投影到籃框外面
- 放下只看接地點在籃底 ROI。`floor_inside_min` 不參與判斷：
  站立的高瓶子 mask 會往上超出籃底，面積比例容易永遠不夠
- hand 漏偵時 contact 是 0，放手計數照常累加，但靜止條件仍然要成立，所以拿在手上
  晃動的商品不會因為手沒被偵測到就算放下
- HELD 時離開籃框回到 OUTSIDE 而不是結束軌跡：顧客猶豫一下、
  同一個追蹤 ID 再放回來時，結束軌跡會變成漏加
- PLACED 離開籃框也回到 OUTSIDE（事件 `left`），取出提示由 main.py 處理

參數在 config.yaml 的 placement 區塊，**全部未校正**。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Placement
from .placement import (CONTACT_DOWNSCALE, MotionWindow, footpoint, hand_contact,
                        hand_occlusion, in_polygon, poly_to_pixels)
from .roi import BasketROI


class Zone(str, Enum):
    OUTSIDE = "OUTSIDE"
    HELD = "HELD"
    PLACED = "PLACED"


# step() 回傳的轉換事件
ENTERED = "entered"          # OUTSIDE → HELD
PLACED_EVENT = "placed"      # HELD → PLACED
ABANDONED = "abandoned"      # HELD → OUTSIDE（還在手上就離開籃框）
LEFT = "left"                # PLACED → OUTSIDE（的取出提示接在這裡）
# PLACED 看起來出框但最近沒碰手，維持 PLACED。每次出框只回報一次
STAYED = "stayed_without_contact"


def resolve(placement: Placement, roi: BasketROI,
            class_split_enabled: bool) -> Tuple[bool, str]:
    """
    放置確認實際上開不開。回傳 (是否開啟, 說明)。

    開啟需要三個條件：config 開啟、ROI 已校正、偵測分流開啟。沒有 hand 類別時完全
    沒有手部資訊，手拿著停在籃子上方的商品也會被當成放下。
    """
    if not placement.enabled:
        return False, "placement.enabled 關閉"
    if not roi.calibrated:
        return False, "沒有 basket_roi，放置確認自動關閉"
    if not class_split_enabled:
        return False, "detect.class_split 關閉（沒有 hand 類別），放置確認自動關閉"
    return True, "開啟"


@dataclass
class Observation:
    """這一幀、這條軌跡的放置幾何。"""

    rim_ratio: float                 # 商品 mask 落在籃框內的比例
    foot_in_floor: bool              # 接地點在籃底 ROI 內
    contact: float                   # hand_contact（只算籃框內的手）
    occlusion: float                 # hand_occlusion（只算籃框內的手）
    center: Tuple[float, float]      # 給靜止判斷用的框中心
    frame_wh: Tuple[int, int]


class Geometry:
    """
    某個解析度下的 ROI 像素座標與預先畫好的籃框遮罩。

    inside_ratio 每幀每條軌跡都要算，720p 時每次重畫多邊形約 2 ms（LOG），
    所以籃框遮罩只畫一次，並且和 hand_contact 一樣縮成 1/CONTACT_DOWNSCALE 再算。
    """

    def __init__(self, roi: BasketROI, params: Placement, width: int, height: int):
        import cv2

        self.params = params
        self.width, self.height = width, height
        self.rim_px = poly_to_pixels(roi.rim, width, height)
        self.floor_px = poly_to_pixels(roi.floor, width, height)
        region = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(region, [np.round(self.rim_px).astype(np.int32)], 1)
        s = CONTACT_DOWNSCALE
        self._rim_small = region.astype(bool)[::s, ::s]
        self.dilate_px = params.contact_dilate_frac * math.hypot(width, height)

    def rim_ratio(self, mask: np.ndarray) -> float:
        s = CONTACT_DOWNSCALE
        small = mask[::s, ::s]
        area = int(small.sum())
        if area == 0:
            return 0.0
        return float((small & self._rim_small).sum()) / area

    def hands_in_rim(self, hand_masks: Sequence[np.ndarray]) -> List[np.ndarray]:
        """
        只留下和籃框多邊形有重疊的手。籃框外的偵測不可靠：旁觀者的腿
        會被框成 hand（信心可以高到 0.9）；籃框內的手部偵測則很可靠。
        """
        s = CONTACT_DOWNSCALE
        return [h for h in hand_masks if (h[::s, ::s] & self._rim_small).any()]

    def observe(self, product_mask: np.ndarray, hands: Sequence[np.ndarray],
                xyxy: Sequence[float]) -> Observation:
        """hands 要先經過 hands_in_rim。"""
        fp = footpoint(product_mask)
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        return Observation(
            rim_ratio=self.rim_ratio(product_mask),
            foot_in_floor=fp is not None and in_polygon(fp, self.floor_px),
            contact=hand_contact(product_mask, hands, self.dilate_px),
            occlusion=hand_occlusion(product_mask, hands),
            center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            frame_wh=(self.width, self.height),
        )


def box_mask(xyxy: Sequence[float], height: int, width: int) -> np.ndarray:
    """沒有 seg mask 時用框代替（偵測權重、或腳本化測試）。"""
    m = np.zeros((height, width), dtype=bool)
    x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy)
    m[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
    return m


def detection_masks(det, height: int, width: int) -> List[np.ndarray]:
    """supervision.Detections → 每個偵測一張 bool mask；沒有 mask 就用框。"""
    if det is None or len(det) == 0:
        return []
    if getattr(det, "mask", None) is not None:
        return [np.asarray(m, dtype=bool) for m in det.mask]
    return [box_mask(b, height, width) for b in det.xyxy]


@dataclass
class PlacementState:
    """一條軌跡的放置狀態。observed=False 代表還沒看過第一幀。"""

    zone: Zone = Zone.OUTSIDE
    observed: bool = False
    release_count: int = 0           # 連續幾幀沒碰到手
    # 是否從 OUTSIDE 經過籃框進來。False＝在籃內出生（撥動換 ID、手遮住時斷軌），
    # 這種才走去重窗（決策 #14，暫定）
    entered_via_rim: bool = False
    motion: Optional[MotionWindow] = None
    # 連續幾幀沒碰到手（不論 zone）；這次出框是否已經回報過 STAYED
    frames_since_contact: int = 1_000_000
    stayed_reported: bool = False

    def _reset_hold(self, params: Placement, frame_wh: Tuple[int, int]) -> None:
        self.release_count = 0
        if self.motion is None:
            # 窗長和放手幀數相同：放手的那段時間內都要靜止
            self.motion = MotionWindow(max(2, params.release_frames), params.still_frac,
                                       frame_wh[0], frame_wh[1])
        self.motion.reset()


def step(st: PlacementState, obs: Observation, params: Placement) -> Optional[str]:
    """用這一幀的觀測更新狀態，回傳轉換事件（沒有轉換時 None）。"""
    inside = obs.rim_ratio >= params.rim_inside_min
    st.frames_since_contact = 0 if obs.contact >= params.contact_min else st.frames_since_contact + 1

    if not st.observed:
        # 第一幀：籃內出生的直接算 HELD（還沒確認放下），entered_via_rim 維持 False
        st.observed = True
        st._reset_hold(params, obs.frame_wh)
        st.zone = Zone.HELD if inside else Zone.OUTSIDE
        if inside:
            _accumulate(st, obs, params)
        return None

    if st.zone is Zone.OUTSIDE:
        if not inside:
            return None
        st.zone = Zone.HELD
        st.entered_via_rim = True
        st._reset_hold(params, obs.frame_wh)
        _accumulate(st, obs, params)
        return ENTERED

    if not inside:
        if (st.zone is Zone.PLACED and params.placed_leave_contact_frames > 0
                and st.frames_since_contact > params.placed_leave_contact_frames):
            # 放好之後沒人碰卻出框，多半是放下一件時被擋住、擠動（機制 1）。
            # 判成 OUTSIDE 的話，之後真的拿走時兩條取出提示路徑都不會問
            if st.stayed_reported:
                return None
            st.stayed_reported = True
            return STAYED
        prev = st.zone
        st.zone = Zone.OUTSIDE
        st._reset_hold(params, obs.frame_wh)
        return ABANDONED if prev is Zone.HELD else LEFT

    if st.zone is Zone.PLACED:
        st.stayed_reported = False
        return None

    return PLACED_EVENT if _accumulate(st, obs, params) else None


def _accumulate(st: PlacementState, obs: Observation, params: Placement) -> bool:
    """HELD 的一幀：更新放手計數與靜止窗，條件都成立就轉成 PLACED，回傳 True。"""
    if obs.occlusion > params.occlusion_max:
        # 手蓋住太多，mask 不完整，接地點與位移都不可靠，這一幀不做判斷
        return False
    st.release_count = 0 if obs.contact >= params.contact_min else st.release_count + 1
    st.motion.push(obs.center)
    if (st.release_count >= params.release_frames and st.motion.is_still()
            and obs.foot_in_floor):
        st.zone = Zone.PLACED
        return True
    return False


def manifest_block(params: Placement, active: bool, reason: str,
                   roi: BasketROI, roi_source: str) -> Dict[str, object]:
    """manifest 的 params.placement。ROI 也寫進去，replay 不同時期的錄影時要知道用了哪一組。"""
    return {
        "enabled": params.enabled,
        "active": active,
        "status": reason,
        "rim_inside_min": params.rim_inside_min,
        "contact_dilate_frac": params.contact_dilate_frac,
        "contact_min": params.contact_min,
        "release_frames": params.release_frames,
        "still_frac": params.still_frac,
        "floor_inside_min": params.floor_inside_min,
        "floor_inside_min_used": False,
        "occlusion_max": params.occlusion_max,
        "removal_contact_frames": params.removal_contact_frames,
        "removal_grace_frames": params.removal_grace_frames,
        "removal_reappear_iou": params.removal_reappear_iou,
        "placed_leave_contact_frames": params.placed_leave_contact_frames,
        "vanish_outside_prompt": params.vanish_outside_prompt,
        "vanish_outside_rim_max": params.vanish_outside_rim_max,
        "vanish_outside_extra_frames": params.vanish_outside_extra_frames,
        "vanish_hand_frames": params.vanish_hand_frames,
        "orphan_prompt": params.orphan_prompt,
        "orphan_need_drop": params.orphan_need_drop,
        "visible_count_gate": params.visible_count_gate,
        "covisible_frames": params.covisible_frames,
        "covisible_overlap": params.covisible_overlap,
        "count_release_trusted": params.count_release_trusted,
        "removal_left_delay_frames": params.removal_left_delay_frames,
        "reappear_check_appearance": params.reappear_check_appearance,
        "reappear_wait_frames": params.reappear_wait_frames,
        "manual_keep_on_change": params.manual_keep_on_change,
        "left_check_now_visible": params.left_check_now_visible,
        "left_wait_voting_frames": params.left_wait_voting_frames,
        "vanish_outside_inherited": params.vanish_outside_inherited,
        "removal_recheck_frames": params.removal_recheck_frames,
        "removal_recheck_hits": params.removal_recheck_hits,
        "roi_source": roi_source,
        "basket_roi": {
            "rim": None if roi.rim is None else [list(p) for p in roi.rim],
            "floor": None if roi.floor is None else [list(p) for p in roi.floor],
            "calibrated_at": roi.calibrated_at,
            "resolution": None if roi.resolution is None else list(roi.resolution),
        },
    }


def load_roi_file(path) -> BasketROI:
    """
    `--roi` 的檔案：格式和 config.yaml 的 basket_roi 相同。可以是整份 config（有
    basket_roi 這個鍵），也可以只有 basket_roi 的內容。
    """
    from pathlib import Path

    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}：ROI 檔要是 mapping，收到 {type(raw).__name__}")
    if "basket_roi" in raw:
        raw = raw["basket_roi"] or {}
    roi = BasketROI.from_dict(raw)
    if not roi.calibrated:
        raise ValueError(f"{path}：沒有 rim／floor")
    return roi
