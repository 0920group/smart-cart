"""tools/robot/mount_snapshot.py：純計算用合成資料測，相機用假的 SDK 物件，不開真的相機。"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from follow.geometry import CameraExtrinsics, camera_point_to_body
from follow.runner import Intrinsics, RunnerError
from tools.robot import mount_snapshot as M

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools/robot/mount_snapshot.py"
# 真實內參：彩色來自場次 meta.json；深度串流來自實車錄影（SnapshotSource.depth_intrinsics 讀到的值）
COLOR = Intrinsics(width=1280, height=720, fx=908.5234375, fy=908.73291015625,
                   ppx=627.243408203125, ppy=345.74609375)
DEPTH = Intrinsics(width=1280, height=720, fx=635.629638671875, fy=635.629638671875,
                   ppx=644.21240234375, ppy=355.5935363769531)
W, H = 1280, 720


def wall_depth(pitch, yaw, dist, intr=DEPTH, noise=0.0, outliers=0.0, seed=1):
    """已知姿態的牆面（Z 公尺）。平面 n·p = dist，n 由 pose_from_normal 的定義展開。"""
    th, psi = math.radians(pitch), math.radians(yaw)
    n = np.array([math.sin(psi), math.cos(psi) * math.sin(th), math.cos(psi) * math.cos(th)])
    vv, uu = np.mgrid[0:intr.height, 0:intr.width]
    rx, ry = (uu - intr.ppx) / intr.fx, (vv - intr.ppy) / intr.fy
    z = dist / (n[0] * rx + n[1] * ry + n[2])
    rng = np.random.default_rng(seed)
    if noise:
        z = z + rng.normal(0.0, noise, z.shape)
    if outliers:
        mask = rng.random(z.shape) < outliers
        z[mask] = rng.uniform(0.3, 4.0, int(mask.sum()))
    return z


@pytest.mark.parametrize("pitch", [20.0, 30.0, 35.0])
@pytest.mark.parametrize("yaw", [-3.0, 0.0, 3.0])
@pytest.mark.parametrize("dist", [1.0, 1.3, 1.5])
def test_fit_recovers_pose_with_noise_and_outliers(pitch, yaw, dist):
    fit = M.fit_wall_pose(wall_depth(pitch, yaw, dist, noise=0.003, outliers=0.20), DEPTH)
    assert abs(fit.pitch_deg - pitch) <= 0.3
    assert abs(fit.yaw_deg - yaw) <= 0.3
    assert abs(fit.distance_m - dist) <= 0.01
    assert fit.warnings == []
    assert fit.inlier_ratio > 0.6


def test_signs_match_project_conversion():
    """把擬合結果交給 follow.geometry.camera_point_to_body：牆上的點都要落在同一個 x、y 只隨視線變，
    也就是牆面正對車頭。這條確保俯仰與偏航的正負號和 car.env 的定義相同，不是只和合成資料自己一致。"""
    pitch, yaw, dist = 28.0, 2.5, 1.3
    z = wall_depth(pitch, yaw, dist)
    fit = M.fit_wall_pose(z, DEPTH)
    ext = CameraExtrinsics(pitch_deg=fit.pitch_deg, yaw_deg=fit.yaw_deg)
    xs = []
    for u, v in [(300, 200), (640, 360), (900, 500), (500, 600)]:
        x, _ = camera_point_to_body(u, v, z[v, u], DEPTH.fx, DEPTH.fy, DEPTH.ppx, DEPTH.ppy, ext)
        xs.append(x)
    assert np.ptp(xs) < 1e-6 and xs[0] == pytest.approx(dist, abs=1e-6)
    wrong = CameraExtrinsics(pitch_deg=-fit.pitch_deg, yaw_deg=-fit.yaw_deg)
    ws = [camera_point_to_body(u, v, z[v, u], DEPTH.fx, DEPTH.fy, DEPTH.ppx, DEPTH.ppy, wrong)[0]
          for u, v in [(300, 200), (640, 360), (900, 500), (500, 600)]]
    assert np.ptp(ws) > 0.1


def test_tilting_up_means_positive_pitch_and_turning_left_positive_yaw():
    assert M.pose_from_normal((0.0, 0.5, math.sqrt(0.75)))[0] == pytest.approx(30.0)
    assert M.pose_from_normal((math.sin(math.radians(4)), 0.0, math.cos(math.radians(4))))[1] == pytest.approx(4.0)


def test_wrong_intrinsics_changes_answer():
    """深度串流的內參和彩色差很多，用錯就會差到看得出來：這是規定用深度串流內參的原因。"""
    z = wall_depth(30.0, 2.0, 1.3, intr=DEPTH)
    right = M.fit_wall_pose(z, DEPTH)
    wrong = M.fit_wall_pose(z, COLOR)
    assert abs(right.pitch_deg - 30.0) < 0.05
    assert abs(wrong.pitch_deg - 30.0) > 3.0


def test_cluttered_wall_warns():
    z = wall_depth(30.0, 0.0, 1.3, noise=0.003)
    rng = np.random.default_rng(3)
    mask = rng.random(z.shape) < 0.6
    z[mask] = rng.uniform(0.3, 4.0, int(mask.sum()))
    fit = M.fit_wall_pose(z, DEPTH)
    assert any("內點比例" in w for w in fit.warnings)


def test_noisy_wall_warns_on_residual():
    fit = M.fit_wall_pose(wall_depth(30.0, 0.0, 3.0, noise=0.05), DEPTH)
    assert any("殘差" in w for w in fit.warnings)


def test_no_valid_depth_returns_none():
    assert M.fit_wall_pose(np.zeros((H, W)), DEPTH) is None
    assert "有效深度點" in M.wall_failure_message(np.zeros((H, W)))


def test_camera_forward_formula():
    assert M.camera_forward_from_wall(1.25, 1.31) == pytest.approx(-0.06)


# --- 邊緣遮擋 -------------------------------------------------------------------------------
def clean():
    return wall_depth(30.0, 0.0, 1.3, intr=COLOR)


def test_clean_wall_does_not_warn():
    r = M.edge_occlusion(clean())
    assert not r["warn"] and r["warnings"] == [] and r["center_invalid_frac"] == 0.0


def test_bottom_15_percent_invalid_warns():
    d = clean()
    d[int(H * 0.85):, :] = 0.0
    r = M.edge_occlusion(d)
    assert r["sides"]["bottom"]["invalid_warn"] and not r["sides"]["bottom"]["near_warn"]
    assert not r["sides"]["top"]["invalid_warn"]
    assert r["warn"] and "下側邊緣" in r["warnings"][0] and "無效" in r["warnings"][0]


def test_bottom_near_object_warns():
    d = clean()
    d[int(H * 0.95):, 400:900] = 0.2
    r = M.edge_occlusion(d)
    assert r["sides"]["bottom"]["near_warn"] and not r["sides"]["bottom"]["invalid_warn"]
    assert "下側邊緣" in r["warnings"][0] and "0.35 m" in r["warnings"][0]


def test_invalid_compared_against_center():
    """中央也一樣無效時不算是邊緣遮擋，但要提醒對照失準。"""
    d = np.zeros((H, W))
    r = M.edge_occlusion(d)
    assert not any(s["invalid_warn"] for s in r["sides"].values())
    assert r["notes"] and "對照" in r["notes"][0]


def test_left_right_top_bands_reported_by_name():
    d = clean()
    d[:, :60] = 0.2
    d[:40, :] = 0.0
    r = M.edge_occlusion(d)
    assert r["sides"]["left"]["near_warn"] and r["sides"]["top"]["invalid_warn"]
    assert any("左側" in w for w in r["warnings"]) and any("上側" in w for w in r["warnings"])


def test_ascii_map_levels_and_size():
    d = np.full((H, W), 3.0)
    d[:, :W // 4] = 1.5
    d[:, W // 4:W // 2] = 0.6
    d[int(H * 0.8):, :] = 0.0
    lines = M.ascii_depth_map(d, cols=48, rows=18).splitlines()
    grid = [l[1:-1] for l in lines[1:19]]
    assert len(grid) == 18 and all(len(g) == 48 for g in grid)
    assert grid[0][2] == "." and grid[0][18] == "+" and grid[0][40] == " "
    assert set(grid[-1]) == {"#"} and set(grid[-2]) == {"#"}
    assert "#" in lines[-1]


def test_ascii_map_treats_nan_as_invalid():
    d = np.full((H, W), np.nan)
    assert set(M.ascii_depth_map(d).splitlines()[1][1:-1]) == {"#"}


def test_median_depth_ignores_zero_and_rejects_mostly_invalid():
    stack = np.zeros((5, 1, 3), np.uint16)
    stack[:, 0, 0] = [1000, 0, 1010, 1020, 0]       # 3/5 有效，中位數取有效值
    stack[:, 0, 1] = [0, 0, 0, 0, 1500]             # 只有一幀有效 → 無效
    stack[:, 0, 2] = [1000, 1001, 1002, 1003, 1004]
    assert M.median_depth(stack).tolist() == [[1010, 0, 1002]]


def test_median_depth_all_invalid_pixel():
    """真實錄影驗出來的：整段都是 0 的像素不能索引超界。"""
    stack = np.zeros((4, 2, 2), np.uint16)
    stack[:, 0, 0] = 1000
    assert M.median_depth(stack).tolist() == [[1000, 0], [0, 0]]


# --- 分析與建議 ------------------------------------------------------------------------------
def z16(depth_m, scale=0.001):
    return np.round(np.nan_to_num(depth_m) / scale).astype(np.uint16)


def test_analyze_and_suggestion_never_touch_env_file(tmp_path):
    env = {"pitch_deg": 30.0, "height_m": 0.26, "forward_m": -0.045, "lateral_m": 0.0}
    raw = z16(wall_depth(31.0, -2.0, 1.31))
    aligned = z16(wall_depth(31.0, -2.0, 1.31, intr=COLOR))
    r = M.analyze(raw, DEPTH, 0.001, aligned_depth=aligned, aligned_intr=COLOR, wall=True, wall_dist_m=1.25, car_env=env)
    assert r["wall"]["pitch_deg"] == pytest.approx(31.0, abs=0.1)
    assert r["forward"]["forward_m"] == pytest.approx(-0.06, abs=0.002)
    assert r["forward"]["diff_m"] == pytest.approx(-0.015, abs=0.002)
    assert abs(r["aligned_check"]["pitch_diff_deg"]) < 0.1 and not r["aligned_check"]["warn"]
    lines = M.suggested_env_lines(r, env)
    assert "export CAMERA_PITCH_DEG=31.0" in lines and "export CAMERA_YAW_DEG=-2.0" in lines
    assert any(l.startswith("export CAMERA_FORWARD_M=-0.06") for l in lines)
    text = M.render_summary(r, env)
    assert "滾轉 2°" in text and "1.5 cm" in text and "沒有寫入" in text


def test_no_wall_no_suggestion():
    r = M.analyze(z16(clean()), COLOR, 0.001)
    assert r["wall"] is None and M.suggested_env_lines(r) == []
    assert "不提供外參建議" in M.render_summary(r)


# --- 輸出目錄 --------------------------------------------------------------------------------
def test_requires_b0_rec():
    with pytest.raises(M.SnapshotError, match="B0_REC"):
        M.resolve_output_root({})


def test_refuses_when_disk_low(tmp_path):
    class U:
        free = 900_000_000
    with pytest.raises(M.SnapshotError, match="1 GB"):
        M.resolve_output_root({"B0_REC": str(tmp_path)}, disk_usage=lambda p: U)
    U.free = 2_000_000_000
    assert M.resolve_output_root({"B0_REC": str(tmp_path)}, disk_usage=lambda p: U) == str(tmp_path)


def test_refuses_output_inside_repo():
    from tools.analysis.common import OutputInRepoError
    with pytest.raises(OutputInRepoError):
        M.resolve_output_root({"B0_REC": str(REPO / "tests")})


# --- --from-files ---------------------------------------------------------------------------
def write_snapshot(tmp_path, raw_m, aligned_m=None):
    d = tmp_path / "snap"
    M.save_snapshot(str(d), np.zeros((H, W, 3), np.uint8), z16(raw_m),
                    z16(raw_m if aligned_m is None else aligned_m),
                    {"depth_scale": 0.001, "depth_intrinsics": M._intr_to_dict(DEPTH),
                     "aligned_intrinsics": M._intr_to_dict(COLOR)})
    return d


def test_from_files_never_opens_camera(tmp_path, monkeypatch, capsys):
    d = write_snapshot(tmp_path, wall_depth(30.0, 3.0, 1.3), wall_depth(30.0, 3.0, 1.3, intr=COLOR))
    env = tmp_path / "car.env"
    env.write_text("export CAMERA_PITCH_DEG=30\nexport CAMERA_HEIGHT_M=0.2\nexport CAMERA_FORWARD_M=-0.045\n"
                   "export CAMERA_LATERAL_M=0.07\n")
    before = env.read_text()
    monkeypatch.setenv("CAR_ENV", str(env))
    monkeypatch.delenv("B0_REC", raising=False)

    def boom(*a, **k):
        raise AssertionError("--from-files 不准開相機")
    monkeypatch.setattr(M, "capture", boom)
    monkeypatch.setattr(M, "SnapshotSource", boom)
    code = M.main(["--from-files", str(d), "--wall", "--wall-dist-m", "1.24"])
    out = capsys.readouterr().out
    assert code == 0
    assert "偏航 +3.0" in out and "export CAMERA_YAW_DEG=3.0" in out and "export CAMERA_FORWARD_M=-0.060" in out
    assert env.read_text() == before
    assert sorted(p.name for p in d.iterdir()) == ["color.png", "depth.png", "depth_aligned.png", "result.json"]


def test_from_files_warns_on_occlusion(tmp_path, monkeypatch, capsys):
    aligned = wall_depth(30.0, 0.0, 1.3, intr=COLOR)
    aligned[int(H * 0.85):, :] = 0.0
    d = write_snapshot(tmp_path, wall_depth(30.0, 0.0, 1.3), aligned)
    monkeypatch.setenv("CAR_ENV", str(tmp_path / "missing.env"))
    assert M.main(["--from-files", str(d)]) == 0
    captured = capsys.readouterr()
    assert "下側邊緣" in captured.out and "#" in captured.out
    assert "不提供外參建議" in captured.out


def test_from_files_bad_dir(tmp_path, capsys):
    assert M.main(["--from-files", str(tmp_path)]) == 3
    assert "depth.png" in capsys.readouterr().err


def test_from_files_rejects_8bit_depth(tmp_path, capsys):
    import cv2
    d = write_snapshot(tmp_path, wall_depth(30.0, 0.0, 1.3))
    cv2.imwrite(str(d / "depth.png"), np.zeros((H, W), np.uint8))
    assert M.main(["--from-files", str(d)]) == 3
    assert "16 位元" in capsys.readouterr().err


def test_wall_failure_exit_code(tmp_path, monkeypatch, capsys):
    d = write_snapshot(tmp_path, np.zeros((H, W)))
    monkeypatch.setenv("CAR_ENV", str(tmp_path / "missing.env"))
    assert M.main(["--from-files", str(d), "--wall"]) == 1
    assert "牆面擬合失敗" in capsys.readouterr().out


def test_wall_dist_needs_wall(capsys):
    with pytest.raises(SystemExit) as e:
        M.main(["--wall-dist-m", "1.3"])
    assert e.value.code == 2


# --- 相機 I/O（假的來源）---------------------------------------------------------------------
class FakeSource:
    intrinsics = COLOR
    depth_scale = 0.001

    def __init__(self, fail=None):
        self.closed = False
        self.reads = 0
        self.fail = fail

    def read_pair(self):
        self.reads += 1
        if self.fail == "timeout":
            raise RuntimeError("Frame didn't arrive within 5000")
        if self.fail == "none":
            return None
        return (np.full((H, W), 1300, np.uint16), np.full((H, W), 1310, np.uint16),
                np.zeros((H, W, 3), np.uint8))

    def depth_intrinsics(self):
        return DEPTH

    def close(self):
        self.closed = True


def test_capture_collects_after_warmup(monkeypatch):
    monkeypatch.setattr(M, "other_camera_users", lambda: [])
    src = FakeSource()
    cap = M.capture(5, source_factory=lambda: src)
    assert src.reads == M.WARMUP_FRAMES + 5 and src.closed
    assert cap["raw"].shape == (H, W) and cap["raw"][0, 0] == 1300 and cap["aligned"][0, 0] == 1310
    assert cap["raw_intr"] is DEPTH and cap["aligned_intr"] is COLOR


def test_capture_busy_process_refuses_before_opening(monkeypatch):
    monkeypatch.setattr(M, "other_camera_users", lambda: ["123 python3 -m follow.runner --live"])

    def boom():
        raise AssertionError("不該去開相機")
    with pytest.raises(M.SnapshotError, match="被占用"):
        M.capture(5, source_factory=boom)


def test_capture_device_busy_message(monkeypatch):
    monkeypatch.setattr(M, "other_camera_users", lambda: [])

    def busy():
        raise RunnerError("無法開啟 RealSense 串流（1280x720@30）：Device or resource busy")
    with pytest.raises(M.SnapshotError, match="占用"):
        M.capture(5, source_factory=busy)


def test_capture_sdk_exception_message(monkeypatch):
    monkeypatch.setattr(M, "other_camera_users", lambda: [])

    def missing():
        raise ImportError("No module named pyrealsense2")
    with pytest.raises(M.SnapshotError, match="pyrealsense2"):
        M.capture(5, source_factory=missing)


@pytest.mark.parametrize("fail,word", [("timeout", "收不到影像"), ("none", "不完整")])
def test_capture_read_failures_end_quickly_and_close(monkeypatch, fail, word):
    monkeypatch.setattr(M, "other_camera_users", lambda: [])
    src = FakeSource(fail=fail)
    with pytest.raises(M.SnapshotError, match=word):
        M.capture(5, source_factory=lambda: src)
    assert src.closed


def test_run_capture_writes_only_under_b0_rec(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("B0_REC", str(tmp_path))
    monkeypatch.setenv("CAR_ENV", str(tmp_path / "missing.env"))
    monkeypatch.setattr(M, "other_camera_users", lambda: [])
    src = FakeSource()
    real = M.capture
    monkeypatch.setattr(M, "capture", lambda n: real(n, source_factory=lambda: src))
    assert M.main(["--frames", "2"]) == 0
    dirs = list((tmp_path / "mount_check").iterdir())
    assert len(dirs) == 1
    assert sorted(p.name for p in dirs[0].iterdir()) == ["color.png", "depth.png", "depth_aligned.png", "result.json"]
    meta = json.loads((dirs[0] / "result.json").read_text())
    assert meta["depth_intrinsics"]["fx"] == DEPTH.fx and meta["aligned_intrinsics"]["fx"] == COLOR.fx
    import cv2
    assert cv2.imread(str(dirs[0] / "depth.png"), cv2.IMREAD_UNCHANGED).dtype == np.uint16
    assert "已存檔" in capsys.readouterr().out


def test_no_b0_rec_exits_before_camera(monkeypatch, capsys):
    monkeypatch.delenv("B0_REC", raising=False)

    def boom(*a, **k):
        raise AssertionError("不該去開相機")
    monkeypatch.setattr(M, "capture", boom)
    assert M.main([]) == 3
    assert "B0_REC" in capsys.readouterr().err


def test_snapshot_source_uses_same_streams_as_runner():
    """重用 LiveRealSenseSource，不另寫串流設定。"""
    from follow import runner as R
    assert issubclass(M.SnapshotSource, R.LiveRealSenseSource)
    assert "enable_stream" not in Path(TOOL).read_text(encoding="utf-8")


def test_cli_runs_from_any_cwd_without_camera():
    p = subprocess.run([sys.executable, str(TOOL), "--help"], capture_output=True, text=True, cwd="/")
    assert p.returncode == 0 and "--wall-dist-m" in p.stdout and "--from-files" in p.stdout
