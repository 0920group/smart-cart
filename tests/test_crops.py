"""裁切與品質閘。

main.py 與 tools/make_eval_crops.py 共用這一份；兩邊一旦不同，評估量到的
就不是現場跑的那套系統。這些測試釘住的是那份共用的行為。
"""

import numpy as np
import pytest

from recognition.crops import (CropSettings, crop_object, is_blurry, iou,
                               reject_reason, sharpness)


@pytest.fixture
def frame():
    f = np.zeros((720, 1280, 3), dtype=np.uint8)
    f[:] = (10, 20, 30)          # BGR
    return f


def test_crop_returns_rgb_in_pil_order(frame):
    crop = crop_object(frame, [100, 100, 200, 300])
    assert crop.size == (100, 200)
    assert crop.getpixel((0, 0)) == (30, 20, 10)     # BGR → RGB


def test_padding_expands_outward(frame):
    plain = crop_object(frame, [100, 100, 200, 200])
    padded = crop_object(frame, [100, 100, 200, 200], padding=0.10)
    assert padded.size[0] > plain.size[0]
    assert padded.size == (120, 120)


def test_crop_is_clipped_to_the_frame_not_wrapped(frame):
    crop = crop_object(frame, [-50, -50, 100, 100])
    assert crop.size == (100, 100)
    crop = crop_object(frame, [1200, 650, 1400, 900], padding=0.5)
    assert crop.size[0] <= 1280 and crop.size[1] <= 720


def test_degenerate_box_returns_none_instead_of_an_empty_image(frame):
    assert crop_object(frame, [100, 100, 100, 100]) is None
    assert crop_object(frame, [200, 200, 100, 100]) is None


def test_mask_fills_background_white(frame):
    mask = np.zeros(frame.shape[:2], dtype=bool)
    mask[100:200, 100:200] = True
    crop = crop_object(frame, [100, 100, 220, 220], mask=mask)
    assert crop.getpixel((110, 110)) == (255, 255, 255)   # 遮罩外 → 白
    assert crop.getpixel((10, 10)) == (30, 20, 10)        # 遮罩內 → 原色


def test_reject_reasons_cover_each_gate(frame):
    s = CropSettings()
    assert reject_reason([400, 300, 600, 500], frame.shape, s, 0.9) is None
    assert reject_reason([400, 300, 450, 340], frame.shape, s, 0.9) == "too_small"
    assert reject_reason([2, 300, 600, 500], frame.shape, s, 0.9) == "at_edge"
    assert reject_reason([400, 300, 600, 500], frame.shape, s, 0.3) == "conf0.30"


def test_missing_confidence_does_not_reject(frame):
    """偵測器沒給信心值時不該被當成低信心擋掉。"""
    assert reject_reason([400, 300, 600, 500], frame.shape, CropSettings(),
                         confidence=None) is None


def test_edge_gate_uses_the_configured_margin(frame):
    loose = CropSettings(edge_margin_px=0)
    assert reject_reason([0, 300, 600, 500], frame.shape, loose, 0.9) == "at_edge"
    assert reject_reason([1, 300, 600, 500], frame.shape, loose, 0.9) is None


def test_blur_gate_is_disabled_at_zero(frame):
    crop = crop_object(frame, [400, 300, 600, 500])      # 純色 → 變異數 0
    assert is_blurry(crop, 0.0) is False
    assert is_blurry(crop, 10.0) is True
    assert is_blurry(None, 10.0) is False


def test_sharpness_separates_flat_from_textured(frame):
    flat = crop_object(frame, [400, 300, 600, 500])
    noisy = frame.copy()
    rng = np.random.default_rng(0)
    noisy[300:500, 400:600] = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    textured = crop_object(noisy, [400, 300, 600, 500])
    assert sharpness(textured) > sharpness(flat)


def test_iou_matches_hand_computation():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert iou([0, 0, 10, 10], [5, 5, 15, 15]) == pytest.approx(25 / 175)


# ── at_edge 可以不看畫面上緣 ──────────────────────────────────────────
# 斜俯拍時畫面上方是籃子遠端。站立的高瓶子瓶頂超出上緣，標籤還在畫面裡；四邊都看的話
# 每次取樣都被 at_edge 擋掉、整段漏加。
# 但拿掉上緣在目前的 Library 下加錯變多，預設維持四邊

NO_TOP = ("left", "right", "bottom")


def test_without_top_ignores_top_edge(frame):
    s = CropSettings(edge_sides=NO_TOP)
    assert reject_reason([400, 0, 600, 300], frame.shape, s, 0.9) is None


def test_other_edges_still_reject(frame):
    s = CropSettings(edge_sides=NO_TOP)
    h, w = frame.shape[:2]
    assert reject_reason([2, 300, 600, 500], frame.shape, s, 0.9) == "at_edge"          # 左
    assert reject_reason([400, 300, w - 2, 500], frame.shape, s, 0.9) == "at_edge"      # 右
    assert reject_reason([400, 300, 600, h - 2], frame.shape, s, 0.9) == "at_edge"      # 下


def test_default_is_all_four_sides_the_old_behaviour(frame):
    """預設四邊，和原本完全一樣。"""
    s = CropSettings()
    assert s.edge_sides == ("left", "right", "top", "bottom")
    assert reject_reason([400, 0, 600, 300], frame.shape, s, 0.9) == "at_edge"
    assert reject_reason([400, 300, 600, 500], frame.shape, s, 0.9) is None


def test_edge_sides_from_config_and_validation(tmp_path):
    import yaml
    from recognition.config import DEFAULT_CONFIG_PATH, Config, ConfigError
    cfg = Config.load()
    # config.yaml 改成不看上緣（重跑，決定）；程式預設仍是四邊
    assert cfg.detect.edge_sides == ("left", "right", "bottom")
    assert cfg.detect.crop_settings().edge_sides == ("left", "right", "bottom")
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["detect"]["edge_sides"] = ["left", "rigth"]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match="rigth"):
        Config.load(p)


def test_pipeline_uses_configured_edge_sides():
    import main
    from recognition.config import Config
    assert main.EDGE_SIDES == Config.load().detect.edge_sides
