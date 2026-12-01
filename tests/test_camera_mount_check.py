"""tools/analysis/camera_mount_check.py：純計算，不開相機。"""
import math
import subprocess
import sys
from pathlib import Path

import pytest

from follow.geometry import CameraExtrinsics, camera_point_to_body
from follow.runner import Intrinsics
from tools.analysis import camera_mount_check as M

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools/analysis/camera_mount_check.py"
SYMMETRIC = Intrinsics(width=1280, height=720, fx=908.5, fy=908.5, ppx=640.0, ppy=360.0)


def mount(pitch=30.0, height=0.18, forward=-0.064, lateral=0.0, yaw=0.0):
    return CameraExtrinsics(pitch_deg=pitch, height_m=height, forward_m=forward, lateral_m=lateral, yaw_deg=yaw)


def test_pitch_zero_edges_symmetric_about_lens_height():
    m = mount(pitch=0.0)
    bottom, top = M.frame_edge_elevations(m, SYMMETRIC)
    assert bottom == pytest.approx(-top)
    low, high = M.visible_height_range(2.0, m, SYMMETRIC)
    assert (high - m.height_m) == pytest.approx(m.height_m - low)


def test_real_intrinsics_are_not_symmetric():
    """這台相機的 ppy 是 345.7，不是 360：俯仰 30° 時下緣是 +7.6°，不是對稱內參算出來的 +8.4°。"""
    bottom, top = M.frame_edge_elevations(mount())
    assert bottom == pytest.approx(7.62, abs=0.02)
    assert top == pytest.approx(50.83, abs=0.02)


def test_higher_camera_raises_bottom_edge():
    lows = [M.visible_height_range(1.5, mount(height=h))[0] for h in (0.15, 0.18, 0.22)]
    assert lows == sorted(lows) and lows[2] - lows[0] == pytest.approx(0.07)


def test_more_pitch_loosens_onboard_occlusion_threshold():
    for ahead in M.OCCLUSION_DISTANCES:
        vals = [M.occlusion_height(ahead, mount(pitch=p)) for p in (25.0, 30.0, 35.0)]
        assert vals == sorted(vals) and vals[0] < vals[2]


def test_occlusion_table_flags_below_min_depth():
    rows = M.occlusion_table(mount())
    assert [r["below_min_z"] for r in rows] == [True] * 4 + [False]     # 0.05～0.20 比 0.28 近


def test_edge_pixels_land_on_frame_edges():
    """visible_height_range 的高度投影回去，v 必須剛好是畫面上下緣。"""
    m = mount(lateral=0.0)
    low, high = M.visible_height_range(1.5, m)
    assert M.body_point_to_pixel(1.5, 0.0, high, m)[1] == pytest.approx(0.0, abs=1e-6)
    assert M.body_point_to_pixel(1.5, 0.0, low, m)[1] == pytest.approx(720.0, abs=1e-6)


@pytest.mark.parametrize("x,y,h", [(1.5, 0.0, 0.9), (2.0, 0.5, 1.1), (1.0, -0.4, 0.8)])
@pytest.mark.parametrize("yaw", [-5.0, 0.0, 4.0])
def test_projection_is_inverse_of_project_function(x, y, h, yaw):
    m = mount(lateral=0.07, yaw=yaw)
    i = M.D435_COLOR
    u, v, z = M.body_point_to_pixel(x, y, h, m)
    assert camera_point_to_body(u, v, z, i.fx, i.fy, i.ppx, i.ppy, m) == (
        pytest.approx(x, abs=1e-9), pytest.approx(y, abs=1e-9))


def test_view_table_head_and_feet():
    rows = {r["distance_m"]: r for r in M.view_table(mount())}
    assert not rows[1.0]["head_in_frame"][1.60]     # 1.0 m 時 1.60 m 的人頭頂切掉
    assert rows[1.5]["head_in_frame"][1.75]
    assert not any(r["feet_in_frame"] for r in rows.values())    # 下緣往上仰，腳永遠不入鏡
    assert M.view_table(mount(pitch=10.0), distances=(3.0,))[0]["feet_in_frame"]


def test_min_distance_matches_view_table():
    m = mount()
    d = M.min_distance_head_in_frame(1.60, m)
    assert M.visible_height_range(d, m)[1] == pytest.approx(1.60)


def _cell(table, name, d):
    return next(r for r in table if r["name"] == name)["cells"][d]


def test_sensitivity_signs_and_sizes():
    t = M.sensitivity_table(mount(lateral=0.0))
    # 高度不進換算
    for name in ("高度 +0.05 m", "高度 −0.05 m"):
        assert _cell(t, name, 1.5)["distance_err_m"] == pytest.approx(0.0, abs=1e-12)
        assert _cell(t, name, 1.5)["bearing_err_deg"] == pytest.approx(0.0, abs=1e-12)
    # 前後：直接加到距離上
    assert _cell(t, "前後 +0.05 m", 1.5)["distance_err_m"] == pytest.approx(0.05, abs=1e-6)
    # 偏航：方位角約多 3°；鏡頭在輪軸後方 0.064 m，所以再乘上 (d + 0.064) / d
    assert _cell(t, "偏航 +3°", 2.0)["bearing_err_deg"] == pytest.approx(3.0 * 2.064 / 2.0, abs=0.01)
    # 左右：設定多填 → y 變大 → 方位角往左
    assert _cell(t, "左右 +0.10 m", 1.0)["bearing_err_deg"] == pytest.approx(math.degrees(math.atan(0.1)), abs=0.01)
    # 俯仰多填：把錨點算得更高，水平距離變短；約 (錨點高 − 鏡頭高) × 5°
    expect = -(M.ANCHOR_HEIGHT_M - 0.18) * math.radians(5.0)
    assert _cell(t, "俯仰 +5°", 2.0)["distance_err_m"] == pytest.approx(expect, abs=0.015)
    assert _cell(t, "俯仰 −5°", 2.0)["distance_err_m"] > 0
    # 實際在左 0.07、設定填 0：人在中線 → 看起來偏右（方位角為負）
    assert _cell(t, "實際在左 0.07 m、設定填 0", 1.0)["bearing_err_deg"] == pytest.approx(-4.0, abs=0.1)


def test_parse_car_env(tmp_path):
    env = tmp_path / "car.env"
    env.write_text("# export CAMERA_PITCH_DEG=99\nexport CAMERA_PITCH_DEG=28.5  # 量角器\n"
                   "CAMERA_HEIGHT_M=\"0.2\"\nexport CAMERA_FORWARD_M=-0.05\nexport ROS_DOMAIN_ID=30\n")
    assert M.parse_car_env(env) == {"pitch_deg": 28.5, "height_m": 0.2, "forward_m": -0.05}
    assert M.extrinsics_from_env(env).yaw_deg == 0.0
    env.write_text("export CAMERA_PITCH_DEG=REPLACE_ME\n")
    with pytest.raises(ValueError, match="REPLACE_ME"):
        M.parse_car_env(env)


def _cli(*args, env=None):
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True, env=env, cwd="/")


def test_cli_prints_three_tables():
    p = _cli("--height", "0.15", "--pitch", "30")
    assert p.returncode == 0, p.stderr
    for word in ("可視範圍", "車上遮擋", "敏感度", "俯仰 30°", "高度 0.15 m"):
        assert word in p.stdout


def test_cli_from_env_is_read_only_and_flags_win(tmp_path):
    env = tmp_path / "car.env"
    text = "export CAMERA_PITCH_DEG=28\nexport CAMERA_HEIGHT_M=0.2\n"
    env.write_text(text)
    p = _cli("--from-env", "--height", "0.19", env={"CAR_ENV": str(env), "PATH": "/usr/bin:/bin"})
    assert p.returncode == 0, p.stderr
    assert "俯仰 28°" in p.stdout and "高度 0.19 m" in p.stdout
    assert env.read_text() == text


def test_cli_rejects_bad_env(tmp_path):
    env = tmp_path / "car.env"
    env.write_text("export CAMERA_PITCH_DEG=REPLACE_ME\n")
    p = _cli("--from-env", env={"CAR_ENV": str(env), "PATH": "/usr/bin:/bin"})
    assert p.returncode == 2 and "REPLACE_ME" in p.stderr
