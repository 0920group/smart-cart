"""避障承諾（AVOID_COMMIT）與遮擋扇區單點過濾（AVOID_SPECKLE_SECTOR）。假資料，不碰 ROS。"""
import math
from dataclasses import replace

import numpy as np
import pytest

from follow.config import Config
from follow.local_planner import LocalPlanner, PlannerParams, drop_speckle, parse_sector, plan


def box_points(x0, x1, y0, y1, step=0.02):
    """矩形外框取樣點（車體座標）。"""
    xs = np.arange(x0, x1 + 1e-9, step)
    ys = np.arange(y0, y1 + 1e-9, step)
    pts = [(x, y0) for x in xs] + [(x, y1) for x in xs] + [(x0, y) for y in ys] + [(x1, y) for y in ys]
    return np.array(pts, dtype=float)


TARGET = (2.5, 0.0)                  # 人在正前方 2.5 m
BOX = box_points(0.95, 1.25, -0.05, 0.20)   # 正前方偏左的箱子 → 規劃器選右


def base_params(**kw):
    return replace(PlannerParams(), **kw)


def test_defaults_are_off():
    p = PlannerParams()
    assert p.commit_frames == 0 and p.speckle_sector_deg == ()
    cfg = Config()
    assert cfg.avoid_commit == 0 and cfg.avoid_speckle_sector == ""
    p2 = PlannerParams.from_config(cfg)
    assert p2.commit_frames == 0 and p2.speckle_sector_deg == ()


def test_from_config_reads_flags():
    cfg = replace(Config(), avoid_commit=12, avoid_commit_max_s=4.0, avoid_speckle_sector="9:52")
    p = PlannerParams.from_config(cfg)
    assert p.commit_frames == 12 and p.commit_max_s == 4.0 and p.speckle_sector_deg == (9.0, 52.0)


def test_parse_sector():
    assert parse_sector("") == () and parse_sector(None) == ()
    assert parse_sector(" 9:52 ") == (9.0, 52.0)
    with pytest.raises(ValueError):
        parse_sector("52:9")
    with pytest.raises(ValueError):
        parse_sector("abc")


def test_flags_off_step_equals_plan():
    """旗標關：LocalPlanner.step 與加入前一樣直接呼叫 plan()。"""
    p = PlannerParams()
    lp = LocalPlanner(p)
    for k in range(5):
        d = lp.step(0.1 * k, BOX, 0.01, (TARGET[0], 0.0), 0.15, 0.02)
        ref = plan(BOX, (TARGET[0], 0.0), 0.15, 0.02, p, 0 if k == 0 else -1)
        assert (d.reason, d.v, d.w) == (ref.reason, ref.v, ref.w)


def test_speckle_isolated_point_in_sector_dropped():
    p = base_params(speckle_sector_deg=(9.0, 52.0))
    lone = np.array([[1.0, 0.24]])                  # 約 +13.8°、1.0 m：今晚的假點
    group = box_points(0.8, 0.9, 0.25, 0.35)         # 扇區內成群 → 保留
    outside = np.array([[1.0, -0.24]])               # 扇區外的單點 → 保留
    pts = np.vstack([lone, group, outside])
    out = drop_speckle(pts, p)
    assert len(out) == len(pts) - 1
    assert not np.any(np.all(np.isclose(out, lone[0]), axis=1))
    assert np.any(np.all(np.isclose(out, outside[0]), axis=1))
    # 關閉時不動
    assert len(drop_speckle(pts, PlannerParams())) == len(pts)


def test_speckle_phantom_no_longer_engages():
    lone = np.array([[1.0, 0.24]])
    d_off = LocalPlanner(PlannerParams()).step(0.0, lone, 0.01, (2.5, 0.0), 0.10, 0.03)
    d_on = LocalPlanner(base_params(speckle_sector_deg=(9.0, 52.0))).step(0.0, lone, 0.01, (2.5, 0.0), 0.10, 0.03)
    assert d_off.reason == "avoid"          # 今晚：單一假點讓規劃器介入
    assert d_on.reason == "clear"


def test_commit_keeps_side_through_flicker():
    """介入選右後箱子消失一拍（遮擋扇區閃爍）：不承諾 → clear、轉回人；承諾 → 仍介入且不選左。"""
    w_req = 0.08                                    # 控制器要往左（朝人）
    lp0 = LocalPlanner(PlannerParams())
    d = lp0.step(0.0, BOX, 0.01, (2.5, 0.0), 0.10, w_req)
    assert d.reason == "avoid" and d.side == -1
    d = lp0.step(0.07, np.zeros((0, 2)), 0.01, (2.5, 0.0), 0.10, w_req)
    assert d.reason == "clear" and d.w == w_req     # 原樣輸出：轉回左

    lp = LocalPlanner(base_params(commit_frames=3))
    d = lp.step(0.0, BOX, 0.01, (2.5, 0.0), 0.10, w_req)
    assert d.reason == "avoid" and d.side == -1 and lp.commit_side == -1
    for k in range(1, 3):
        d = lp.step(0.07 * k, np.zeros((0, 2)), 0.01, (2.5, 0.0), 0.10, w_req)
        assert d.reason == "avoid" and d.w <= 0.05 and lp.commit_side == -1
    d = lp.step(0.21, np.zeros((0, 2)), 0.01, (2.5, 0.0), 0.10, w_req)
    assert d.reason == "clear" and lp.commit_side == 0           # 連續 3 拍淨空 → 退出
    assert lp.commit_stats["engaged"] == 1 and lp.commit_stats["released_clear"] == 1


def test_commit_never_switches_side():
    lp = LocalPlanner(base_params(commit_frames=5))
    lp.step(0.0, BOX, 0.01, (2.5, 0.0), 0.10, 0.08)
    assert lp.commit_side == -1
    # 箱子換到右邊（正常會選左）：承諾中不選左
    right_box = box_points(0.95, 1.25, -0.20, 0.05)
    d = lp.step(0.07, right_box, 0.01, (2.5, 0.0), 0.10, 0.0)
    assert d.reason in ("avoid", "no_admissible")
    assert d.w <= 0.05


def test_commit_hold_does_not_turn_back():
    """承諾往右後沒有可行弧線：v=0，ω 不朝左（不原地轉回人）。"""
    lp = LocalPlanner(base_params(commit_frames=5))
    lp.step(0.0, BOX, 0.01, (2.5, 0.0), 0.10, 0.08)
    wall = box_points(0.12, 0.20, -0.6, 0.6)        # 車頭前 3 cm 的牆：任何前進弧線都不行
    d = lp.step(0.07, wall, 0.01, (2.5, 0.3), 0.10, 0.25)
    assert d.reason == "no_admissible" and d.v == 0.0 and d.w == 0.0 and d.active
    # 不承諾時：ω = ω_req（往左轉回人）
    d0 = LocalPlanner(PlannerParams()).step(0.07, wall, 0.01, (2.5, 0.3), 0.10, 0.25)
    assert d0.reason == "no_admissible" and d0.w == 0.25


def test_commit_timeout_and_gap_release():
    lp = LocalPlanner(base_params(commit_frames=100, commit_max_s=0.5))
    lp.step(0.0, BOX, 0.01, (2.5, 0.0), 0.10, 0.08)
    assert lp.commit_side == -1
    lp.step(0.3, BOX, 0.01, (2.5, 0.0), 0.10, 0.08)
    assert lp.commit_side == -1
    lp.step(0.6, BOX, 0.01, (2.5, 0.0), 0.10, 0.08)            # 0.6 > 0.5 → 放掉後可能重新承諾
    assert lp.commit_stats["released_timeout"] == 1
    lp2 = LocalPlanner(base_params(commit_frames=100))
    lp2.step(0.0, BOX, 0.01, (2.5, 0.0), 0.10, 0.08)
    lp2.step(2.0, np.zeros((0, 2)), 0.01, (2.5, 0.0), 0.10, 0.08)   # 超過 side_hold_s 沒呼叫（例如 LOST）
    assert lp2.commit_stats["released_gap"] == 1 and lp2.commit_side == 0
