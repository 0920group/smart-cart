"""車身附屬物遮罩：--scan-mask 的「角度＋距離上限」語法，護欄與規劃器移植版共用 self_mask.conf。

(a) 遮罩為空時，護欄與規劃器輸出和 pre-selfmask-1118（159d72b）逐筆相同；沒有 @ 的舊語法行為也不變。
(b) 遮罩區間內距離上限以內的點被忽略，同角度更遠的點照樣觸發。
(c) 移植版與真護欄在相同遮罩、相同掃描下判斷一致。
(d) deploy_guard.sh 寫進 rpi_start_guard.sh 的遮罩與規劃器讀到的相同（都來自 self_mask.conf）。
全部用假資料，不碰 ROS。
"""
import importlib.util
import math
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from follow import swept_geom as sg
from follow.local_planner import PlannerParams, plan

REPO = Path(__file__).resolve().parents[1]
BASELINE_REV = "159d72b"            # = 本機 tag pre-selfmask-1118


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod             # dataclass 需要在 sys.modules 找得到模組
    spec.loader.exec_module(mod)
    return mod


guard = _load("cmd_vel_guard_selfmask", REPO / "tools/robot/cmd_vel_guard.py")


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    """pre-selfmask-1118 版的護欄與 swept_geom（git show 取出，獨立載入）。"""
    d = tmp_path_factory.mktemp("baseline")
    out = {}
    for name, rel in (("guard", "tools/robot/cmd_vel_guard.py"), ("sg", "follow/swept_geom.py")):
        try:
            src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASELINE_REV}:{rel}"],
                                 capture_output=True, text=True, check=True).stdout
        except (subprocess.CalledProcessError, FileNotFoundError):
            pytest.skip(f"拿不到 {BASELINE_REV}:{rel}")
        p = d / f"base_{name}.py"
        p.write_text(src)
        out[name] = _load(f"base_{name}_selfmask", p)
    return out


N_RAYS = 360
A_MIN = -math.pi
A_INC = 2 * math.pi / N_RAYS
R_MIN, R_MAX = 0.0, 100.0           # 實車 /scan 的 range_min=0、range_max=100
NOMASK = sg.Footprint(scan_mask=())


def _random_scan(rng):
    ranges = np.full(N_RAYS, math.inf)
    for _ in range(rng.integers(1, 6)):
        c = rng.integers(0, N_RAYS)
        width = rng.integers(3, 40)
        r0 = rng.uniform(0.15, 1.8)
        for k in range(c - width // 2, c + width // 2):
            ranges[k % N_RAYS] = r0 + rng.uniform(-0.02, 0.02)
    ranges[rng.integers(0, N_RAYS, 5)] = rng.choice([0.0, np.nan, 0.05, 150.0])
    return list(ranges)


def _guard_geom(mod):
    return mod.ObstacleGeometry(front=sg.DEPLOYED_FRONT_M, rear=sg.DEPLOYED_REAR_M,
                                half_width=sg.DEPLOYED_HALF_WIDTH_M, lidar_x=sg.DEPLOYED_LIDAR_X_M,
                                lidar_y=sg.DEPLOYED_LIDAR_Y_M, lidar_yaw_deg=sg.DEPLOYED_LIDAR_YAW_DEG)


def _guard(mod, mask=(), rotate=False, memory=0.0):
    return mod.ObstacleGuard(geom=_guard_geom(mod), mask=mask, swept_path=True,
                             swept_margin_m=sg.DEPLOYED_SWEPT_MARGIN_M, side_margin_m=sg.DEPLOYED_SIDE_MARGIN_M,
                             side_stop_m=sg.DEPLOYED_SIDE_STOP_M, stop_below_mps=sg.DEPLOYED_STOP_BELOW_MPS,
                             scan_memory_s=memory, rotate_check=rotate)


def _ray(deg):
    """光達角度（度，[0, 360)）→ 這組假掃描的射線索引。"""
    return int(round((math.radians(deg if deg <= 180 else deg - 360) - A_MIN) / A_INC)) % N_RAYS


# --- 語法 ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("spec", ["", "150:210,85:95", "355:5", "-10:10", "255:268@0.25", "-105:-92@0.24,150:210"])
def test_parse_same_in_guard_and_port(spec):
    assert sg.parse_scan_mask(spec) == guard.parse_scan_mask(spec)


def test_parse_range_syntax():
    assert guard.parse_scan_mask("255:268@0.25") == [(255.0, 268.0, 0.25)]
    assert guard.parse_scan_mask("-105:-92@0.24") == [(255.0, 268.0, 0.24)]
    assert guard.parse_scan_mask("150:210") == [(150.0, 210.0)]          # 舊語法仍是兩元素
    for bad in ("255:268@", "255:268@-0.1", "255:268@0", "255:268@nan", "255@0.2"):
        with pytest.raises(ValueError):
            guard.parse_scan_mask(bad)
        with pytest.raises(ValueError):
            sg.parse_scan_mask(bad)


# --- (a) 遮罩為空／舊語法：和 pre-selfmask-1118 逐筆相同 -------------------------------------------

@pytest.mark.parametrize("spec", ["", "150:210,85:95", "350:10"])
def test_a_guard_unchanged_vs_baseline(baseline, spec):
    old = baseline["guard"]
    assert guard.parse_scan_mask(spec) == old.parse_scan_mask(spec)
    rng = np.random.default_rng(11)
    for rotate in (False, True):
        g_new = _guard(guard, guard.parse_scan_mask(spec), rotate=rotate)
        g_old = _guard(old, old.parse_scan_mask(spec), rotate=rotate)
        for k in range(200):
            ranges = _random_scan(rng)
            t = 0.1 * k
            g_new.on_scan(ranges, A_MIN, A_INC, R_MIN, R_MAX, t)
            g_old.on_scan(ranges, A_MIN, A_INC, R_MIN, R_MAX, t)
            assert g_new._points == g_old._points
            assert g_new.front_invalid == g_old.front_invalid
            v, w = float(rng.choice([0.0, rng.uniform(0.02, 0.22)])), float(rng.uniform(-1.2, 1.2))
            assert g_new.apply(v, w, t) == g_old.apply(v, w, t)
            assert g_new.status(t) == g_old.status(t)


def test_a_port_and_planner_unchanged_vs_baseline(baseline):
    old = baseline["sg"]
    old_geom = old.Footprint()
    rng = np.random.default_rng(12)
    p = PlannerParams(geom=NOMASK)
    for _ in range(150):
        ranges = _random_scan(rng)
        new_pts = sg.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, NOMASK)
        old_pts = old.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, old_geom)
        assert np.array_equal(new_pts, old_pts)
        v, w = float(rng.uniform(0.02, 0.22)), float(rng.uniform(-1.0, 1.0))
        assert sg.guard_motion(new_pts, NOMASK, sg.GuardParams(), v, w) == \
            old.guard_motion(old_pts, old_geom, old.GuardParams(), v, w)
        tgt = (float(rng.uniform(1.0, 3.0)), float(rng.uniform(-0.4, 0.4)))
        assert plan(new_pts, tgt, v, w, p) == plan(old_pts, tgt, v, w, replace(p, geom=NOMASK))


def test_a_empty_conf_means_no_mask(tmp_path):
    f = tmp_path / "self_mask.conf"
    f.write_text("# 註解\nSELF_MASK=''\n")
    assert sg.load_self_mask(f) == ()
    assert sg.load_self_mask(tmp_path / "missing.conf") == ()


# --- (b) 距離上限以內忽略、更遠照樣觸發 --------------------------------------------------------------

def _single(deg, r):
    ranges = [math.inf] * N_RAYS
    ranges[_ray(deg)] = r
    return ranges


def test_b_points_masked_only_within_range():
    mask = guard.parse_scan_mask("255:268@0.25")
    geom = sg.Footprint(scan_mask=tuple(mask))
    gg = _guard_geom(guard)
    for deg, r, kept in ((262, 0.19, False), (262, 0.25, False), (262, 0.40, True), (250, 0.19, True)):
        ranges = _single(deg, r)
        assert (len(guard.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, gg, mask)) == 1) == kept
        assert (sg.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, geom).shape[0] == 1) == kept


def test_b_side_stop_ignored_near_but_far_still_seen():
    """情境：右側 262°、0.19 m（離車殼 ~2 cm）→ 沒遮罩時 side stop，遮罩後放行；
    同角度 0.40 m 的點仍留在點集合（側邊外圈外，不擋直行，但規劃器／護欄的弧線判斷照樣看得到）。"""
    mask = guard.parse_scan_mask("255:268@0.25")
    near = _single(262, 0.19)
    g0 = _guard(guard)
    g0.on_scan(near, A_MIN, A_INC, R_MIN, R_MAX, 0.0)
    assert g0.apply(0.15, 0.0, 0.0)[0] == 0.0 and g0.last_reason == "side"
    g1 = _guard(guard, mask)
    g1.on_scan(near, A_MIN, A_INC, R_MIN, R_MAX, 0.0)
    assert g1.apply(0.15, 0.0, 0.0) == (0.15, 0.0)
    far = _single(262, 0.40)
    g1.on_scan(far, A_MIN, A_INC, R_MIN, R_MAX, 0.0)
    assert len(g1._points) == 1


def test_b_far_point_same_angle_triggers_front():
    """遮罩放在正前方 355°–5°、上限 0.25 m：0.20 m 的點被忽略；同角度 0.40 m 的點照樣讓護欄停車、規劃器介入。"""
    mask = guard.parse_scan_mask("355:5@0.25")
    geom = sg.Footprint(scan_mask=tuple(mask))
    p = PlannerParams(geom=geom)
    for r, blocked in ((0.20, False), (0.40, True)):
        ranges = _single(0, r)
        g = _guard(guard, mask)
        g.on_scan(ranges, A_MIN, A_INC, R_MIN, R_MAX, 0.0)
        lin, _ = g.apply(0.15, 0.0, 0.0)
        assert (lin < 0.15) == blocked
        pts = sg.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, geom)
        assert (sg.guard_motion(pts, geom, sg.GuardParams(), 0.15, 0.0)[2] is not None) == blocked
        assert (plan(pts, None, 0.15, 0.0, p).reason != "clear") == blocked


def test_b_masked_self_hit_not_added_to_memory():
    """記憶點只來自遮罩後的點：262°（可靠角度範圍外）的車身附屬物不會變成記憶點擋車。"""
    mask = guard.parse_scan_mask("255:268@0.25")
    for m, expect_mem in (((), True), (mask, False)):
        g = _guard(guard, m, memory=5.0)
        for k in range(40):
            t = 0.1 * k
            g.on_odom(0.0, 0.0, 0.0, t)
            g.on_scan(_single(262, 0.19), A_MIN, A_INC, R_MIN, R_MAX, t)
        assert bool(g.memory.blind_points(4.0)) == expect_mem


# --- (c) 移植版與真護欄在相同遮罩、相同掃描下一致 ---------------------------------------------------

@pytest.mark.parametrize("spec", ["255:268@0.25", "255:268@0.25,150:210", "355:5@0.5"])
def test_c_port_matches_guard_with_mask(spec):
    mask = guard.parse_scan_mask(spec)
    geom = sg.Footprint(scan_mask=tuple(mask))
    gg = _guard_geom(guard)
    rng = np.random.default_rng(13)
    changed = unchanged = 0
    for _ in range(300):
        ranges = _random_scan(rng)
        mine = sg.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, geom)
        ref = np.array(guard.scan_to_points(ranges, A_MIN, A_INC, R_MIN, R_MAX, gg, mask)).reshape(-1, 2)
        assert mine.shape == ref.shape and np.allclose(mine, ref, atol=1e-12)
        v, w = float(rng.uniform(0.02, 0.22)), float(rng.uniform(-1.2, 1.2))
        lin, ang, reason = sg.guard_motion(mine, geom, sg.GuardParams(), v, w)
        g = _guard(guard, mask)
        g.on_scan(ranges, A_MIN, A_INC, R_MIN, R_MAX, 0.0)
        g_lin, g_ang = g.apply(v, w, 0.0)
        assert lin == pytest.approx(g_lin, abs=1e-9)
        assert (reason is None) == (g_lin == v and g_ang == w)
        changed += reason is not None
        unchanged += reason is None
    assert changed > 30 and unchanged > 30


# --- (d) deploy_guard.sh 與規劃器讀到同一份遮罩 -----------------------------------------------------

def test_d_deploy_script_and_planner_read_same_conf():
    spec = sg.read_self_mask_spec()
    assert sg.DEPLOYED_SCAN_MASK == tuple(guard.parse_scan_mask(spec))
    assert sg.Footprint().scan_mask == sg.DEPLOYED_SCAN_MASK
    assert PlannerParams().geom.scan_mask == sg.DEPLOYED_SCAN_MASK
    r = subprocess.run([str(REPO / "tools/robot/deploy_guard.sh"), "--dry-run"], capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 0, r.stderr
    got = re.search(r"^\s*SELF_MASK='([^']*)'", r.stdout, re.M)
    assert got and got.group(1) == spec
    assert '"${MASK[@]}"' in r.stdout and "--scan-mask \"$SELF_MASK\"" in r.stdout


def test_d_numbers_only_in_conf():
    """數字只寫在 self_mask.conf：deploy_guard.sh 與 follow/ 裡不准另外寫一份 --scan-mask 數值。"""
    deploy = (REPO / "tools/robot/deploy_guard.sh").read_text()
    assert re.search(r"--scan-mask\s+['\"]?[0-9-]", deploy) is None
    assert "self_mask.conf" in deploy
    for f in (REPO / "follow").glob("*.py"):
        assert re.search(r"[0-9]+:[0-9]+@[0-9.]+", f.read_text()) is None, f
