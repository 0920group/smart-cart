"""相機對位工具的參考畫面讀取與疊圖（tools/camera_align.py）。

疊圖錯了不會報錯，只會讓人照著歪掉的紅線調相機：參考畫面沒縮到相機解析度，
紅線就整片偏移；疊圖改到原始畫面，後面的模式會帶著上一張的紅線。
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import camera_align as ca  # noqa: E402

W, H = 320, 180


def box_image(w=W, h=H):
    """白底上一個黑色方框，邊緣位置已知。"""
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.rectangle(img, (80, 40), (240, 140), (0, 0, 0), 3)
    return img


# ── 參考畫面 ─────────────────────────────────────────────────────────────────

def test_load_reference_image_resized_to_camera(tmp_path):
    p = tmp_path / "ref.png"
    cv2.imwrite(str(p), box_image(640, 360))
    ref = ca.load_reference(p, W, H)
    assert ref.shape == (H, W, 3)


def test_load_reference_video_takes_first_frame(tmp_path):
    p = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
    vw.write(box_image())
    vw.write(np.zeros((H, W, 3), np.uint8))
    vw.release()
    ref = ca.load_reference(p, W, H)
    assert ref.mean() > 200          # 第一幀是白底，不是第二幀的全黑


def test_load_reference_missing_file_raises(tmp_path):
    with pytest.raises(ValueError, match="讀不到參考畫面"):
        ca.load_reference(tmp_path / "nope.png", W, H)


def test_edge_mask_follows_box_outline():
    m = ca.edge_mask(box_image())
    assert m.dtype == bool and m.shape == (H, W)
    assert m[40, 160] or m[39, 160] or m[41, 160] or m[38, 160] or m[42, 160]
    assert not m[90, 160]            # 方框內部沒有邊緣
    assert not m[5, 5]


# ── 疊圖 ─────────────────────────────────────────────────────────────────────

def test_compose_edge_paints_reference_edges_red_without_touching_input():
    ref = box_image()
    edges = ca.edge_mask(ref)
    frame = np.full((H, W, 3), 128, np.uint8)
    before = frame.copy()
    out = ca.compose(frame, ref, edges, "edge", margin=0, near_rim_y=None, label="")
    ys, xs = np.nonzero(edges & (np.arange(W)[None, :] != W // 2))
    assert (out[ys[0], xs[0]] == ca.RED).all()
    assert np.array_equal(frame, before)


def test_compose_raw_has_no_red_edges():
    ref = box_image()
    edges = ca.edge_mask(ref)
    frame = np.full((H, W, 3), 128, np.uint8)
    out = ca.compose(frame, ref, edges, "raw", margin=0, near_rim_y=None, label="")
    ys, xs = np.nonzero(edges & (np.arange(W)[None, :] != W // 2))
    assert (out[ys[0], xs[0]] == 128).all()


def test_compose_blend_is_half_and_half():
    ref = np.zeros((H, W, 3), np.uint8)
    frame = np.full((H, W, 3), 200, np.uint8)
    out = ca.compose(frame, ref, ca.edge_mask(ref), "blend", margin=0, near_rim_y=None, label="")
    assert out[10, 10, 0] == 100


def test_compose_resizes_frame_to_reference():
    ref = box_image()
    frame = np.full((H * 2, W * 2, 3), 128, np.uint8)
    out = ca.compose(frame, ref, ca.edge_mask(ref), "edge", margin=0, near_rim_y=None, label="")
    assert out.shape == ref.shape


def test_compose_rejects_unknown_mode():
    ref = box_image()
    with pytest.raises(ValueError, match="mode"):
        ca.compose(ref, ref, ca.edge_mask(ref), "overlay", 0, None, "")


def test_guides_center_margin_and_near_rim():
    img = np.zeros((H, W, 3), np.uint8)
    ca.draw_guides(img, margin=50, near_rim_y=150, label="")
    assert (img[100, W // 2] == ca.GREEN).all()
    assert (img[100, 50] == ca.ORANGE).all()
    assert (img[100, W - 50] == ca.ORANGE).all()
    assert (img[150, 5] == ca.PURPLE).all()


def test_guides_skip_out_of_range_values():
    img = np.zeros((H, W, 3), np.uint8)
    ca.draw_guides(img, margin=0, near_rim_y=H + 10, label="")
    assert not (img[:, 0] == ca.ORANGE).all(axis=1).any()
    assert not (img == ca.PURPLE).all(axis=2).any()


# ── 參數 ─────────────────────────────────────────────────────────────────────

def test_parser_defaults():
    a = ca.build_parser().parse_args(["serve", "--ref", "x.png"])
    assert a.port == 8092 and a.margin == 150 and a.near_rim_y is None
    assert (a.width, a.height) == (1280, 720)
    assert a.device.startswith("/dev/v4l/by-id/")


def test_snap_rejects_non_image_out(tmp_path):
    assert ca.main(["snap", "--out", str(tmp_path / "ref.txt")]) == 2


def test_page_polls_single_frames_and_keeps_last_frame_on_error():
    # multipart 串流在 Wi-Fi 上常整片黑掉，改成一張張抓、載入完成才換
    page = ca.PAGE.format(label="ref", width=1280, interval=200)
    assert "/frame.jpg?mode=" in page
    assert "im.onload" in page and "v.src = im.src" in page
    assert "setTimeout(next, 200)" in page


def test_parser_view_defaults():
    a = ca.build_parser().parse_args(["serve", "--ref", "x.png"])
    assert a.view_fps == 5 and a.quality == 70
