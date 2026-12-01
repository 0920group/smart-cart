"""籃框／籃底 ROI 的設定讀寫與多邊形驗證（recognition/roi.py、tools/calibrate_roi.py）。

ROI 點錯不會有任何執行期錯誤，只會讓放置確認（P2）靜靜地判錯：
籃底點成籃框，商品永遠「沒放到底」；順序點反，左右顛倒。
所以點的順序、形狀、籃底與籃框的關係都要在寫檔前擋下來，並說清楚哪裡點錯。

正常案例用實機量到的點（1280x720，籃框來自拍攝工具的 basket.json，
籃底由畫面讀出）：55° 時籃底近端比籃框近端還低，正確的校正不能被擋掉。
"""

import sys
from pathlib import Path

import pytest
import yaml

from recognition.config import Config, ConfigError
from recognition.roi import (
    BasketROI, ClickSequence, ROIError, is_self_intersecting, normalise, point_in_quad,
    render_block, replace_block, signed_area, validate_pair, validate_quad,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import calibrate_roi as cr  # noqa: E402

W, H = 1280, 720
RIM_50 = [(345, 245), (1000, 264), (1155, 676), (252, 688)]
FLOOR_50 = [(400, 438), (922, 455), (975, 695), (345, 695)]
RIM_55 = [(368, 290), (912, 300), (1038, 602), (292, 600)]
FLOOR_55 = [(403, 465), (858, 470), (910, 668), (365, 670)]


def n(pts):
    return normalise(pts, W, H)


# ── 幾何 ──────────────────────────────────────────────────────────────────────

def test_signed_area_positive_in_click_order():
    assert signed_area([(0, 0), (1, 0), (1, 1), (0, 1)]) == pytest.approx(1.0)
    assert signed_area([(0, 0), (0, 1), (1, 1), (1, 0)]) == pytest.approx(-1.0)


def test_self_intersection_detects_figure_eight():
    assert not is_self_intersecting([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert is_self_intersecting([(0, 0), (1, 0), (0, 1), (1, 1)])     # 近右、近左點反


def test_point_in_quad_with_margin():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert point_in_quad((0.5, 0.5), sq)
    assert not point_in_quad((1.01, 0.5), sq)
    assert point_in_quad((1.01, 0.5), sq, margin=0.02)


# ── 驗證：正常案例 ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("rim,floor", [(RIM_50, FLOOR_50), (RIM_55, FLOOR_55)])
def test_real_calibrations_pass(rim, floor):
    validate_pair(n(rim), n(floor))


def test_55deg_floor_near_corners_are_outside_rim_but_still_valid():
    """斜俯拍時籃底近端投影在籃框外，這是透視，不是點錯。"""
    rim, floor = n(RIM_55), n(FLOOR_55)
    assert not point_in_quad(floor[2], rim) and not point_in_quad(floor[3], rim)
    validate_pair(rim, floor)


# ── 驗證：點錯的案例 ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,msg", [
    ([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]], "剛好 4 個點"),
    ([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9], [0.5, 0.5]], "剛好 4 個點"),
    ([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [100, 500]], "超出 0–1"),
    ([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1]], "格式"),
    ([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], ["a", 0.5]], "不是數字"),
])
def test_bad_point_lists(raw, msg):
    with pytest.raises(ROIError, match=msg):
        BasketROI.from_dict({"rim": raw, "floor": raw})


def test_figure_eight_order():
    rim = n([RIM_50[0], RIM_50[1], RIM_50[3], RIM_50[2]])
    with pytest.raises(ROIError, match="8 字形"):
        validate_quad(rim, "rim")


def test_counter_clockwise_order():
    rim = n([RIM_50[1], RIM_50[0], RIM_50[3], RIM_50[2]])      # 先點了右邊
    with pytest.raises(ROIError, match="逆著點"):
        validate_quad(rim, "rim")


def test_started_from_near_side():
    rim = n([RIM_50[3], RIM_50[2], RIM_50[1], RIM_50[0]])      # 近左、近右、遠右、遠左
    with pytest.raises(ROIError, match="從近端開始點"):
        validate_quad(rim, "rim")


def test_far_and_near_rotated():
    rim = n([RIM_50[2], RIM_50[3], RIM_50[0], RIM_50[1]])      # 整組轉了 180°：方向對，但遠近顛倒
    with pytest.raises(ROIError, match="遠端"):
        validate_quad(rim, "rim")


def test_tiny_quad():
    with pytest.raises(ROIError, match="太小"):
        validate_quad(n([(600, 300), (610, 300), (610, 305), (600, 305)]), "floor")


def test_rim_and_floor_swapped():
    with pytest.raises(ROIError, match="點反"):
        validate_pair(n(FLOOR_50), n(RIM_50))


def test_floor_far_corner_outside_rim():
    floor = list(FLOOR_50)
    floor[0] = (300, 200)                                     # 遠左點到籃框外
    with pytest.raises(ROIError, match="籃底第 1 點（遠左）在籃框外面"):
        validate_pair(n(RIM_50), n(floor))


def test_floor_outside_rim_entirely():
    floor = [(x + 700, y) for x, y in FLOOR_55]
    floor = [(min(x, 1279), y) for x, y in floor]
    with pytest.raises(ROIError):
        validate_pair(n(RIM_55), n(floor))


# ── 設定區塊 ─────────────────────────────────────────────────────────────────

def test_missing_block_means_uncalibrated():
    roi = BasketROI.from_dict(None)
    assert not roi.calibrated and roi.max_shift_px == 15


def test_half_calibrated_rejected():
    with pytest.raises(ROIError, match="只有一半"):
        BasketROI.from_dict({"rim": [list(p) for p in n(RIM_50)]})


@pytest.mark.parametrize("bad", [{"max_shift_px": 0}, {"resolution": [1280]}])
def test_bad_scalars(bad):
    with pytest.raises(ROIError):
        BasketROI.from_dict(bad)


def test_to_pixels_round_trip():
    roi = BasketROI.from_dict({"rim": n(RIM_50), "floor": n(FLOOR_50)})
    px = roi.to_pixels(W, H)
    flat = [v for p in px["rim"] for v in p]
    assert flat == pytest.approx([float(v) for p in RIM_50 for v in p], abs=0.01)


def test_repo_config_has_roi_block_and_loads():
    """config.yaml 有 basket_roi 區塊（目前未校正），而且整份載得起來。"""
    c = Config.load()
    assert c.basket_roi.max_shift_px == 15


def test_invalid_roi_in_config_is_config_error():
    from test_recognition_config import BASE
    raw = {k: dict(v) for k, v in BASE.items()}
    raw["basket_roi"] = {"rim": n(FLOOR_50), "floor": n(RIM_50)}
    with pytest.raises(ConfigError, match="basket_roi"):
        Config.from_dict(raw)


# ── 點選流程 ─────────────────────────────────────────────────────────────────

def test_click_sequence_prompts_undo_reset():
    seq = ClickSequence()
    assert "籃框第 1 個角（遠左）" in seq.prompt()
    for p in RIM_55:
        seq.add(*p)
    assert "籃底第 1 個角（遠左）" in seq.prompt()
    seq.add(0, 0)
    seq.undo()
    assert len(seq.points) == 4
    for p in FLOOR_55:
        seq.add(*p)
    assert seq.complete and not seq.add(1, 1)
    rim, floor = seq.result(W, H)
    assert rim == n(RIM_55) and floor == n(FLOOR_55)
    seq.reset()
    assert seq.points == [] and "1/8" in seq.prompt()


def test_click_sequence_incomplete_or_invalid():
    seq = ClickSequence()
    for p in RIM_50:
        seq.add(*p)
    with pytest.raises(ROIError, match="4/8"):
        seq.result(W, H)
    for p in RIM_50:                                          # 籃底又點成籃框
        seq.add(*p)
    with pytest.raises(ROIError):
        seq.result(W, H)


# ── 寫回 config.yaml ─────────────────────────────────────────────────────────

YAML_TEXT = """\
# 開頭註解
paths:
  a: 1                      # 行尾註解

# basket_roi 的說明註解
basket_roi:
  max_shift_px: 20          # 未校正

# 下一段的說明
detect:
  b: 2
"""


def test_replace_block_keeps_everything_else():
    block = "basket_roi:\n  max_shift_px: 99\n"
    out = replace_block(YAML_TEXT, "basket_roi", block)
    assert "# 開頭註解" in out and "# 行尾註解" in out
    assert "# basket_roi 的說明註解\nbasket_roi:\n  max_shift_px: 99\n\n# 下一段的說明\ndetect:" in out
    assert yaml.safe_load(out) == {"paths": {"a": 1}, "basket_roi": {"max_shift_px": 99}, "detect": {"b": 2}}


def test_replace_block_at_end_and_missing():
    text = "paths:\n  a: 1\nbasket_roi:\n  max_shift_px: 15\n"
    assert replace_block(text, "basket_roi", "basket_roi:\n  x: 1\n") == "paths:\n  a: 1\nbasket_roi:\n  x: 1\n"
    appended = replace_block("paths:\n  a: 1\n", "basket_roi", "basket_roi:\n  x: 1\n")
    assert yaml.safe_load(appended) == {"paths": {"a": 1}, "basket_roi": {"x": 1}}


def test_write_config_round_trip(tmp_path):
    """寫入之後讀回來，數值不變；其他區塊與註解保留；max_shift_px 沿用原值。"""
    src = Path(__file__).resolve().parent.parent / "config.yaml"
    cfg = tmp_path / "config.yaml"
    text = src.read_text(encoding="utf-8").replace("max_shift_px: 15", "max_shift_px: 21")
    cfg.write_text(text, encoding="utf-8")
    rim, floor = n(RIM_55), n(FLOOR_55)
    cr.write_config(cfg, rim, floor, "<AGX_DATA>/roi/ref_20261018.png", (W, H), now="2026-10-18 20:00:00")
    out = cfg.read_text(encoding="utf-8")
    assert out.split("basket_roi:")[0] == text.split("basket_roi:")[0]
    roi = Config.load(cfg).basket_roi
    assert roi.calibrated and roi.rim == rim and roi.floor == floor
    assert roi.resolution == (W, H) and roi.max_shift_px == 21
    assert roi.reference_image == "<AGX_DATA>/roi/ref_20261018.png"
    assert roi.calibrated_at == "2026-10-18 20:00:00"
    # 再寫一次，區塊只有一份
    cr.write_config(cfg, rim, floor, "x.png", (W, H))
    assert cfg.read_text(encoding="utf-8").count("basket_roi:") == 1


def test_write_config_refuses_invalid(tmp_path):
    cfg = tmp_path / "config.yaml"
    src = Path(__file__).resolve().parent.parent / "config.yaml"
    cfg.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    before = cfg.read_text(encoding="utf-8")
    with pytest.raises(ConfigError):
        cr.write_config(cfg, n(FLOOR_50), n(RIM_50), "x.png", (W, H))
    assert cfg.read_text(encoding="utf-8") == before


def test_render_block_marks_max_shift_uncalibrated():
    block = render_block(n(RIM_50), n(FLOOR_50), "x.png", "t", (W, H), 15)
    assert "max_shift_px: 15" in block and "未校正" in block


# ── 指令 ─────────────────────────────────────────────────────────────────────

def test_parse_points():
    assert cr.parse_points("345,245; 1000,264；1155,676; 252,688") == [
        (345, 245), (1000, 264), (1155, 676), (252, 688)]
    with pytest.raises(ROIError):
        cr.parse_points("1,2; 3,4")


def test_portable_path(tmp_path):
    assert cr.portable_path(cr.REPO / "artifacts" / "roi" / "ref.png") == "artifacts/roi/ref.png"
    assert cr.portable_path(tmp_path / "roi" / "ref.png", str(tmp_path)) == "<AGX_DATA>/roi/ref.png"
    with pytest.raises(ROIError, match="AGX_DATA"):
        cr.portable_path(tmp_path / "ref.png", None)


def test_set_command_writes_config(tmp_path):
    import cv2
    import numpy as np
    img = tmp_path / "roi" / "ref.png"
    img.parent.mkdir()
    cv2.imwrite(str(img), np.zeros((H, W, 3), np.uint8))
    cfg = tmp_path / "config.yaml"
    cfg.write_text((cr.REPO / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    pts = lambda q: "; ".join(f"{x},{y}" for x, y in q)
    rc = cr.main(["set", "--image", str(img), "--config", str(cfg), "--data-root", str(tmp_path),
                  "--rim", pts(RIM_50), "--floor", pts(FLOOR_50)])
    assert rc == 0
    roi = Config.load(cfg).basket_roi
    assert roi.calibrated and roi.reference_image == "<AGX_DATA>/roi/ref.png"
    # 籃框籃底點反：不寫檔，回傳 2
    before = cfg.read_text(encoding="utf-8")
    rc = cr.main(["set", "--image", str(img), "--config", str(cfg), "--data-root", str(tmp_path),
                  "--rim", pts(FLOOR_50), "--floor", pts(RIM_50)])
    assert rc == 2 and cfg.read_text(encoding="utf-8") == before


def test_click_refuses_without_display(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(cr.sys, "platform", "linux")
    assert cr.main(["click", "--image", str(tmp_path / "x.png")]) == 2
    assert "DISPLAY" in capsys.readouterr().err
