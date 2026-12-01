"""放置判斷的幾何計算（recognition/placement.py）。

輸入都是小的合成 mask。每個函式都要涵蓋：空 mask、沒有手、多隻手、mask 貼著畫面邊緣。
放置狀態機出錯時，這些測試要能先排除幾何計算。
"""

import math
import time

import numpy as np
import pytest

from recognition import placement as pl
from recognition.config import Config, ConfigError
from recognition.roi import replace_block

H, W = 100, 100


def rect(x1, y1, x2, y2, h=H, w=W):
    """[x1, x2) × [y1, y2) 為 True 的 mask。"""
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


EMPTY = np.zeros((H, W), dtype=bool)
SQUARE = [(20, 20), (80, 20), (80, 80), (20, 80)]       # 像素，遠左、遠右、近右、近左


# ── poly_to_pixels ───────────────────────────────────────────────────────────

def test_poly_to_pixels_scales_x_by_width_and_y_by_height():
    px = pl.poly_to_pixels([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.25]], 1280, 720)
    assert px.shape == (4, 2)
    assert px.tolist() == [[0, 0], [1280, 0], [1280, 720], [640, 180]]


def test_poly_to_pixels_rejects_bad_size():
    with pytest.raises(ValueError):
        pl.poly_to_pixels([[0, 0]], 0, 720)


def test_repo_basket_roi_converts_to_pixels_inside_frame():
    roi = Config.load().basket_roi
    for quad in (roi.rim, roi.floor):
        px = pl.poly_to_pixels(quad, 1280, 720)
        assert (px[:, 0] >= 0).all() and (px[:, 0] <= 1280).all()
        assert (px[:, 1] >= 0).all() and (px[:, 1] <= 720).all()


# ── hand_contact ─────────────────────────────────────────────────────────────

def test_contact_no_hands_is_zero():
    assert pl.hand_contact(rect(20, 20, 60, 60), [], dilate_px=8) == 0.0


def test_contact_empty_product_is_zero():
    assert pl.hand_contact(EMPTY, [rect(0, 0, 100, 100)], dilate_px=8) == 0.0


def test_contact_empty_hand_mask_is_zero():
    assert pl.hand_contact(rect(20, 20, 60, 60), [EMPTY], dilate_px=8) == 0.0


def test_contact_full_overlap_is_one():
    prod = rect(20, 20, 60, 60)
    assert pl.hand_contact(prod, [rect(0, 0, 100, 100)], dilate_px=0) == pytest.approx(1.0)


def test_contact_nearby_hand_counts_only_after_dilation():
    """手和商品之間隔 8 px：不膨脹不算碰到，膨脹 12 px 就碰到了。"""
    prod = rect(20, 20, 60, 60)
    hand = rect(68, 20, 90, 60)
    assert pl.hand_contact(prod, [hand], dilate_px=0) == 0.0
    assert pl.hand_contact(prod, [hand], dilate_px=12) > 0.0


def test_contact_far_hand_stays_zero_with_dilation():
    assert pl.hand_contact(rect(0, 0, 20, 20), [rect(80, 80, 100, 100)], dilate_px=12) == 0.0


def test_contact_multiple_hands_are_unioned_not_summed():
    """兩隻手蓋住同一塊，比例不能超過 1，也不能重複計算。"""
    prod = rect(20, 20, 60, 60)
    left, right = rect(20, 20, 40, 60), rect(40, 20, 60, 60)
    both = pl.hand_contact(prod, [left, right], dilate_px=0)
    assert both == pytest.approx(1.0)
    one = pl.hand_contact(prod, [left], dilate_px=0)
    assert one == pytest.approx(0.5)
    assert pl.hand_contact(prod, [left, left], dilate_px=0) == pytest.approx(one)


def test_contact_at_frame_edge():
    """商品和手都貼著畫面右緣，膨脹時不能越界出錯。"""
    prod = rect(80, 40, 100, 80)
    hand = rect(80, 0, 100, 36)
    v = pl.hand_contact(prod, [hand], dilate_px=12)
    assert 0.0 < v <= 1.0


def test_contact_is_between_zero_and_one():
    prod = rect(10, 10, 90, 90)
    v = pl.hand_contact(prod, [rect(0, 0, 50, 50)], dilate_px=20)
    assert 0.0 <= v <= 1.0


# ── hand_occlusion ───────────────────────────────────────────────────────────

def test_occlusion_no_hands_is_zero():
    assert pl.hand_occlusion(rect(20, 20, 60, 60), []) == 0.0


def test_occlusion_empty_product_is_zero():
    assert pl.hand_occlusion(EMPTY, [rect(0, 0, 100, 100)]) == 0.0


def test_occlusion_counts_hand_over_bbox_even_where_product_mask_is_missing():
    """手蓋住的地方，商品 mask 本來就是空的；比例要用框算，不然會以為沒被遮。"""
    prod = rect(20, 20, 60, 60) & ~rect(20, 20, 40, 60)     # 左半被手擋掉
    prod[20, 20] = True                                      # 框仍是 20–60
    hand = rect(20, 20, 40, 60)
    assert pl.hand_occlusion(prod, [hand]) == pytest.approx(0.5)


def test_occlusion_multiple_hands_union():
    prod = rect(20, 20, 60, 60)
    v = pl.hand_occlusion(prod, [rect(20, 20, 40, 60), rect(30, 20, 60, 60)])
    assert v == pytest.approx(1.0)


def test_occlusion_at_frame_edge():
    prod = rect(0, 0, 20, 20)
    assert pl.hand_occlusion(prod, [rect(0, 0, 10, 20)]) == pytest.approx(0.5)


# ── footpoint ────────────────────────────────────────────────────────────────

def test_footpoint_empty_is_none():
    assert pl.footpoint(EMPTY) is None


def test_footpoint_is_middle_of_bottom_row():
    m = rect(20, 20, 60, 60)
    assert pl.footpoint(m) == (39.5, 59.0)


def test_footpoint_uses_bottom_row_not_bbox():
    """斜放的商品：最底那一列只在右邊，接地點要在右邊，不是框的底邊中點。"""
    m = rect(10, 10, 50, 50)
    m[50:56, 40:50] = True
    assert pl.footpoint(m) == (44.5, 55.0)


def test_footpoint_at_frame_bottom_edge():
    assert pl.footpoint(rect(30, 90, 50, 100)) == (39.5, 99.0)


# ── in_polygon ───────────────────────────────────────────────────────────────

def test_in_polygon_inside_and_outside():
    assert pl.in_polygon((50, 50), SQUARE)
    assert not pl.in_polygon((10, 50), SQUARE)
    assert not pl.in_polygon((50, 95), SQUARE)


def test_in_polygon_trapezoid_like_oblique_basket():
    """斜拍的籃底是上窄下寬的梯形：遠端角落外側的點不能算進來。"""
    trap = [(40, 20), (60, 20), (90, 80), (10, 80)]
    assert pl.in_polygon((50, 30), trap)
    assert not pl.in_polygon((25, 25), trap)
    assert pl.in_polygon((20, 75), trap)


def test_in_polygon_accepts_numpy_points():
    poly = pl.poly_to_pixels([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], W, H)
    assert pl.in_polygon(np.array([50.0, 50.0]), poly)


# ── inside_ratio ─────────────────────────────────────────────────────────────

def test_inside_ratio_empty_mask_is_zero():
    assert pl.inside_ratio(EMPTY, SQUARE) == 0.0


def test_inside_ratio_fully_inside_and_outside():
    assert pl.inside_ratio(rect(30, 30, 70, 70), SQUARE) == pytest.approx(1.0)
    assert pl.inside_ratio(rect(0, 0, 10, 10), SQUARE) == 0.0


def test_inside_ratio_half_inside():
    """一半在多邊形裡。fillPoly 包含邊界那一列，所以容許 1 列的誤差。"""
    v = pl.inside_ratio(rect(0, 30, 40, 70), SQUARE)
    assert v == pytest.approx(0.5, abs=0.03)


def test_inside_ratio_at_frame_edge_and_polygon_past_frame():
    """多邊形超出畫面（籃底近端常在畫面下緣外）也要算得出來。"""
    poly = [(10, 50), (90, 50), (110, 130), (-10, 130)]
    assert pl.inside_ratio(rect(20, 80, 80, 100), poly) == pytest.approx(1.0)


# ── MotionWindow ─────────────────────────────────────────────────────────────

def test_motion_window_not_still_until_full():
    mw = pl.MotionWindow(5, still_frac=0.02, width=1280, height=720)
    for _ in range(4):
        mw.push((100, 100))
        assert not mw.is_still()
    mw.push((100, 100))
    assert mw.is_still()


def test_motion_window_threshold_is_fraction_of_diagonal():
    mw = pl.MotionWindow(3, still_frac=0.02, width=1280, height=720)
    assert mw.threshold_px == pytest.approx(0.02 * math.hypot(1280, 720))
    t = mw.threshold_px
    for x in (100, 100 + t * 0.5, 100 + t * 0.9):
        mw.push((x, 200))
    assert mw.is_still()
    mw.push((100 + t * 1.5, 200))           # 窗內最左 100+0.5t → 最右 100+1.5t，剛好 t
    assert mw.is_still()
    mw.push((100 + t * 3.0, 200))
    assert not mw.is_still()


def test_motion_window_old_points_fall_out():
    mw = pl.MotionWindow(3, still_frac=0.02, width=1280, height=720)
    mw.push((0, 0))
    for _ in range(3):
        mw.push((500, 500))
    assert mw.is_still(), "超過 n 幀的舊位置不該再算"


def test_motion_window_reset():
    mw = pl.MotionWindow(2, still_frac=0.02, width=1280, height=720)
    mw.push((1, 1))
    mw.push((1, 1))
    assert mw.is_still()
    mw.reset()
    assert not mw.full and mw.span() == 0.0


def test_motion_window_rejects_bad_args():
    with pytest.raises(ValueError):
        pl.MotionWindow(1, 0.02, 1280, 720)
    with pytest.raises(ValueError):
        pl.MotionWindow(5, 0.02, 0, 720)


# ── 設定 ─────────────────────────────────────────────────────────────────────

def test_repo_config_has_uncalibrated_placement_defaults():
    p = Config.load().placement
    assert (p.contact_dilate_frac, p.contact_min, p.release_frames, p.still_frac,
            p.floor_inside_min, p.occlusion_max) == (0.015, 0.02, 15, 0.02, 0.7, 0.3)


def _raw_config():
    import yaml

    return yaml.safe_load(open(Config.load().source_path, encoding="utf-8"))


def test_placement_block_is_optional():
    raw = _raw_config()
    raw.pop("placement")
    assert Config.from_dict(raw).placement == pl_defaults()


def pl_defaults():
    from recognition.config import Placement

    return Placement()


@pytest.mark.parametrize("key,value", [("contact_min", 1.5), ("still_frac", -0.1),
                                       ("release_frames", 0)])
def test_placement_rejects_out_of_range(key, value):
    raw = _raw_config()
    raw["placement"][key] = value
    with pytest.raises(ConfigError, match=key):
        Config.from_dict(raw)


def test_calibrate_roi_rewrite_keeps_placement_block():
    """calibrate_roi.py 只換 basket_roi 區塊；緊接在後面的 placement 不能被吃掉。"""
    text = open(Config.load().source_path, encoding="utf-8").read()
    block = "basket_roi:\n  rim: [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]\n"
    out = replace_block(text, "basket_roi", block)
    assert "placement:\n  enabled: true" in out
    assert "  contact_dilate_frac: 0.015" in out
    assert "# 放置確認與取出提示的參數" in out


# ── 效能（要用這個數字）──────────────────────────────────────────────────

def test_performance_640x480_1000_calls():
    """640×480 每個函式各呼叫 1000 次。上限放很寬，只防數量級的退化；實際數字寫在 LOG。"""
    h, w = 480, 640
    prod = rect(200, 150, 400, 350, h, w)
    hands = [rect(380, 100, 500, 300, h, w), rect(100, 300, 220, 420, h, w)]
    poly = [(100, 100), (540, 100), (600, 460), (40, 460)]
    mw = pl.MotionWindow(15, 0.02, w, h)
    calls = {
        "hand_contact": lambda: pl.hand_contact(prod, hands, dilate_px=12),
        "hand_occlusion": lambda: pl.hand_occlusion(prod, hands),
        "footpoint": lambda: pl.footpoint(prod),
        "in_polygon": lambda: pl.in_polygon((300, 350), poly),
        "inside_ratio": lambda: pl.inside_ratio(prod, poly),
        "motion_window": lambda: (mw.push((300, 250)), mw.is_still()),
    }
    timings = {}
    for name, fn in calls.items():
        t0 = time.perf_counter()
        for _ in range(1000):
            fn()
        timings[name] = (time.perf_counter() - t0)
    print("\n[placement perf] 640x480, 1000 次（ms／次）: " +
          ", ".join(f"{k}={v:.4f}" for k, v in timings.items()))
    assert sum(timings.values()) < 10.0
