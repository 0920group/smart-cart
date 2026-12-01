"""護欄原地轉向防撞 --rotate-check（預設關閉）。合成掃描；旗標關閉時與 4f787f4 版（sha256 74cb099f7bb2）逐筆相同。"""
import hashlib
import importlib.util
import math
import random
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GUARD = REPO / "tools/robot/cmd_vel_guard.py"
OLD_REV = "4f787f4"
OLD_SHA12 = "74cb099f7bb2"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g = _load(GUARD, "cmd_vel_guard_rot")
GEOM = dict(front=0.09, rear=0.275, half_width=0.16, lidar_x=-0.025, lidar_y=0.0, lidar_yaw_deg=0.0, margin=0.05)
NEW = dict(swept_path=True, swept_margin_m=0.15, side_margin_m=0.15, side_stop_m=0.05, stop_below_mps=0.01)


@pytest.fixture(scope="module")
def old():
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{OLD_REV}:tools/robot/cmd_vel_guard.py"],
                             check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"拿不到 {OLD_REV} 版：{exc}")
    assert hashlib.sha256(src).hexdigest()[:12] == OLD_SHA12
    return src


@pytest.fixture
def old_mod(old, tmp_path):
    p = tmp_path / "cmd_vel_guard_old.py"
    p.write_bytes(old)
    return _load(p, "cmd_vel_guard_old")


def ranges_for(points_body, geom, n=360):
    """把車體座標的點轉成一圈 LaserScan（光達在 geom.lidar_x），每 1° 一條、取最近。"""
    rs = [math.inf] * n
    for x, y in points_body:
        dx, dy = x - geom.lidar_x, y - geom.lidar_y
        a = math.atan2(dy, dx) % (2 * math.pi)
        i = int(round(a / (2 * math.pi / n))) % n
        rs[i] = min(rs[i], math.hypot(dx, dy))
    return rs


def wall(x0, x1, y0, y1, n=40):
    return [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n + 1)]


def guard_with(points, **kw):
    geom = g.ObstacleGeometry(**GEOM)
    ob = g.ObstacleGuard(geom, rotate_check=True, **kw)
    ob.on_scan(ranges_for(points, geom), 0.0, 2 * math.pi / 360, 0.05, 12.0, 0.0)
    return ob


def test_defaults_off_and_cli():
    ob = g.ObstacleGuard(g.ObstacleGeometry())
    assert ob.rotate_check is False and g.ROTATE_HORIZON_S == 0.5 and g.ROTATE_MARGIN_M == 0.05
    with pytest.raises(ValueError):
        g.ObstacleGuard(g.ObstacleGeometry(), rotate_check=True, rotate_horizon_s=0.0)


def test_box_0p3m_ahead_does_not_block_rotation():
    """箱子在車前緣前方 0.3 m 正前方：前進被擋，但原地轉掃不到 → ω 照放行。"""
    ob = guard_with(wall(0.39, 0.39, -0.25, 0.25))
    for w in (0.4, -0.4, 1.0, -1.0):
        lin, ang = ob.apply(0.0, w, 0.1)
        assert ang == w and not ob.last_rot_block
    assert ob.status(0.1)["rot_block"] is False


def test_left_front_corner_blocks_right_turn_only():
    ob = guard_with([(0.15, 0.14), (0.15, 0.17), (0.15, 0.20), (0.16, 0.12)])
    lin, ang = ob.apply(0.0, -0.4, 0.1)          # 右轉：左前角掃進障礙
    assert ang == 0.0 and ob.last_rot_block and ob.last_rot_block_dir == -1
    st = ob.status(0.1)
    assert st["rot_block"] is True and st["rot_block_dir"] == -1 and st["omega_scale"] == 0.0
    lin, ang = ob.apply(0.0, 0.4, 0.2)           # 左轉：轉開
    assert ang == 0.4 and not ob.last_rot_block
    assert ob.status(0.2)["rot_block"] is False


def test_right_side_wall():
    """右側 0.2 m 的牆：搜尋速度（0.4 rad/s）兩向都不擋；只剩 0.1 m 時快速左轉（1.0 rad/s）車尾右角會掃到。"""
    ob = guard_with(wall(-0.4, 0.2, -0.36, -0.36))
    for w in (0.4, -0.4):
        assert ob.apply(0.0, w, 0.1)[1] == w
    ob2 = guard_with(wall(-0.4, 0.2, -0.26, -0.26))
    assert ob2.apply(0.0, 1.0, 0.1)[1] == 0.0 and ob2.last_rot_block_dir == 1
    assert ob2.apply(0.0, -1.0, 0.2)[1] == -1.0


def test_rear_obstacle_only_in_memory():
    """後方（光達被車體遮住）只靠遮蔽區記憶：沒有記憶點時看不到、不擋；記憶點在就擋。"""
    rear = wall(-0.33, -0.33, -0.1, 0.1)
    geom = g.ObstacleGeometry(**GEOM)
    ob = g.ObstacleGuard(geom, rotate_check=True, scan_memory_s=5.0)
    ob.on_scan([math.inf] * 360, 0.0, 2 * math.pi / 360, 0.05, 12.0, 0.0)   # 即時掃描看不到後方
    assert ob.apply(0.0, 0.4, 0.1)[1] == 0.4

    class _Mem:
        def blind_points(self, now):
            return rear

        def stats(self, now):
            return len(rear), 1.0

        def on_scan(self, *a, **k):
            pass

        def on_odom(self, *a, **k):
            pass

    ob.memory = _Mem()
    assert ob.apply(0.0, 0.4, 0.2)[1] == 0.0 and ob.last_rot_block
    assert ob.apply(0.0, -0.4, 0.3)[1] == 0.0


def test_moving_forward_is_not_rotate_checked():
    """實際轉發的 |v| ≥ 0.02（前方走廊淨空）：不是原地轉，不做這項檢查。"""
    ob = guard_with(wall(-0.4, 0.2, -0.26, -0.26))
    lin, ang = ob.apply(0.10, 1.0, 0.1)
    assert lin == 0.10 and ang == 1.0
    assert not ob.last_rot_block and ob.last_rotate_check_s is None


def test_corridor_stop_turns_into_rotation_and_is_checked():
    """前進被走廊擋成 0 的那一拍，實際上就是原地轉：照樣檢查。"""
    ob = guard_with([(0.15, 0.14), (0.15, 0.17), (0.15, 0.20), (0.16, 0.12)])
    lin, ang = ob.apply(0.10, -0.4, 0.1)
    assert lin == 0.0 and ang == 0.0 and ob.last_rot_block


def test_rotate_check_runtime_under_5ms():
    pts = wall(-1.0, 1.0, -0.6, -0.6, 300) + wall(-1.0, 1.0, 0.6, 0.6, 300) + wall(0.6, 0.6, -0.6, 0.6, 200)
    ob = guard_with(pts)
    worst = 0.0
    for k in range(50):
        ob.apply(0.0, 0.4 if k % 2 else -0.4, 0.1 + k * 0.05)
        worst = max(worst, ob.last_rotate_check_s or 0.0)
    assert worst < 0.005


def _random_run(mod, seed, **kw):
    rng = random.Random(seed)
    geom = mod.ObstacleGeometry(**GEOM)
    ob = mod.ObstacleGuard(geom, **kw)
    out = []
    t = 0.0
    for k in range(400):
        t += 0.05
        if k % 4 == 0:
            pts = [(rng.uniform(-0.8, 1.2), rng.uniform(-0.8, 0.8)) for _ in range(rng.randint(0, 25))]
            ob.on_scan(ranges_for(pts, geom), 0.0, 2 * math.pi / 360, 0.05, 12.0, t)
            ob.on_odom(0.0, 0.0, 0.0, t)
        lin = rng.choice([0.0, 0.0, 0.01, 0.05, 0.15, -0.05])
        ang = rng.choice([0.0, 0.4, -0.4, 1.0, -0.2])
        out.append((ob.apply(lin, ang, t), ob.status(t), dict(ob.counts)))
    return out


@pytest.mark.parametrize("kw", [dict(), NEW, dict(NEW, scan_memory_s=5.0)], ids=["base", "new", "new_mem"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_flag_off_identical_to_old_version(old_mod, kw, seed):
    assert _random_run(old_mod, seed, **kw) == _random_run(g, seed, **kw)


def test_flag_on_only_adds_fields(old_mod):
    """開啟後：沒觸發 rot_block 的拍，線速度與既有 status 欄位不變；只多 rot_block、rot_block_dir（omega_scale 原本就有）。"""
    a = _random_run(old_mod, 5, **NEW)
    b = _random_run(g, 5, rotate_check=True, **NEW)
    differ = 0
    for (oa, sa, ca), (ob_, sb, cb) in zip(a, b):
        assert oa[0] == ob_[0]
        assert set(sb) - set(sa) == {"rot_block", "rot_block_dir"}
        if sb["rot_block"]:
            differ += 1
            assert ob_[1] == 0.0
        else:
            assert oa[1] == ob_[1]
    assert differ > 0
