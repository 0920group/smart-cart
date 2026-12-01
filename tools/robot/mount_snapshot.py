#!/usr/bin/env python3
"""相機裝好後拍一次：檢查有沒有東西入鏡擋住，對牆量出相機的俯仰、偏航與前後位置。

    python3 tools/robot/mount_snapshot.py                         # 拍照＋邊緣遮擋檢查
    python3 tools/robot/mount_snapshot.py --wall --wall-dist-m D  # 另外做牆面擬合
    python3 tools/robot/mount_snapshot.py --from-files DIR [--wall --wall-dist-m D]  # 離線重算，不開相機

D 是捲尺量的「輪軸中點地面投影到牆」的水平距離。車子要正對牆，牆面要垂直。

為什麼用牆：新安裝位置往上仰 30°，畫面下緣仍往上約 8°，看不到地板。

存檔：$B0_REC/mount_check/<時間戳>/
  color.png          彩色畫面（可能拍到人，只能放在 $B0_REC 底下）
  depth.png          深度串流本身的原始 Z16（N 幀中位數），牆面擬合用它與深度串流內參
  depth_aligned.png  對齊到彩色的 Z16（N 幀中位數），邊緣遮擋與字元圖用它，也就是管線看到的畫面
  result.json        內參、深度比例尺與分析結果

為什麼存兩張：深度串流的視野比彩色寬，它左側有一條雙目看不到的無效帶（寬度隨距離改變），
拿它做邊緣檢查會誤報；管線只用對齊後、彩色視野內的部分。

建議的 car.env 內容只印出，這支程式絕不寫入 car.env。

限制（輸出也會印）：
  - 假設滾轉約 0。俯仰 30° 時滾轉 2° 約會讓偏航估計差 1°
  - 偏航是相對牆面量的：車身沒有正對牆，車身和牆的夾角會全部算進偏航
  - 深度原點在左紅外線鏡頭，和彩色鏡頭差約 1.5 cm；對角度沒有影響，只影響位置
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from follow.runner import Intrinsics, RunnerError, _intrinsics_of  # noqa: E402
from follow import runner as _runner  # noqa: E402
from tools.analysis.camera_mount_check import DEFAULT_CAR_ENV, parse_car_env  # noqa: E402
from tools.analysis.common import check_output_path  # noqa: E402

REALSENSE_PY_DIR = "/home/user01/librealsense/build/Release"   # 同 run_follow_car.sh
MIN_FREE_BYTES = 10 ** 9
WARMUP_FRAMES = 15                 # 等自動曝光與雷射穩定
OPEN_TIMEOUT_S = 30.0              # 開相機加第一批幀的總時限，超過就結束，不卡住

EDGE_BAND_FRAC = 0.08
EDGE_NEAR_M = 0.35
EDGE_NEAR_WARN_FRAC = 0.02
EDGE_INVALID_EXCESS = 0.30
CENTER_FRAC = 0.5
CENTER_INVALID_HIGH = 0.5
SIDE_NAMES = {"top": "上", "bottom": "下", "left": "左", "right": "右"}

WALL_CENTER_FRAC = 0.6
WALL_MIN_Z_M, WALL_MAX_Z_M = 0.28, 6.0     # 0.28 是 D435 在 1280×720 的最短距離
WALL_MIN_POINTS = 1000
WALL_MAX_POINTS = 20000
WALL_RANSAC_ITERS = 300
WALL_INLIER_MIN_M = 0.015
WALL_INLIER_REL = 0.012                    # 雜訊隨距離變大：門檻至少是中位深度的 1.2%
WARN_INLIER_RATIO = 0.60
WARN_RMS_M = 0.02
WARN_ALIGN_DIFF_DEG = 0.5

LIMITATIONS = (
    "假設滾轉約 0：俯仰 30° 時滾轉 2° 約會讓偏航估計差 1°（滾轉要另外用水平儀確認）",
    "偏航是相對牆面量的：車身沒有正對牆時，車身和牆的夾角會全部算進偏航",
    "深度原點在左紅外線鏡頭，和彩色鏡頭差約 1.5 cm；對角度沒有影響，只影響位置",
)


class SnapshotError(RuntimeError):
    """要印給現場看的錯誤。訊息要說清楚該怎麼處理。"""


# ---------------------------------------------------------------------------
# 純計算：不碰相機，可以用合成資料測試
# ---------------------------------------------------------------------------
@dataclass
class WallFit:
    pitch_deg: float            # 往上仰為正，同 CAMERA_PITCH_DEG
    yaw_deg: float              # 從上往下看往左轉為正，同 CAMERA_YAW_DEG
    distance_m: float           # 相機（深度原點）到牆面，沿法向量
    normal: list                # 相機座標（X 右、Y 下、Z 前），指向牆
    rms_m: float                # 內點到平面的 RMS
    inlier_ratio: float         # 內點／中央區域的有效點
    points_used: int            # 中央區域的有效點數（抽樣前）
    center_valid_ratio: float   # 中央區域的有效比例
    warnings: list = field(default_factory=list)


def _center_slice(height, width, frac):
    dh, dw = int(round(height * (1 - frac) / 2)), int(round(width * (1 - frac) / 2))
    return slice(dh, height - dh), slice(dw, width - dw)


def _plane_from_points(pts):
    """SVD 平面擬合 → (單位法向量, 原點到平面的有向距離)。"""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[-1]
    return n, float(n @ c)


def pose_from_normal(normal) -> tuple[float, float]:
    """牆面法向量（相機座標、指向牆）→ (俯仰°, 偏航°)，假設滾轉 0。

    車頭方向（水平、垂直於牆）在相機座標是 n = (sinψ, cosψ·sinθ, cosψ·cosθ)。把
    follow/geometry.py 的 camera_point_to_body（fwd = Z·cosθ + Y·sinθ、left = −X，
    再逆時針轉 ψ）反過來代入 (x, y, up) = (1, 0, 0) 就是這個式子，所以
    θ = atan2(n_y, n_z)、ψ = atan2(n_x, √(n_y² + n_z²))，正負號和 car.env 相同。
    """
    nx, ny, nz = (float(v) for v in normal)
    return math.degrees(math.atan2(ny, nz)), math.degrees(math.atan2(nx, math.hypot(ny, nz)))


def region_points(depth, intrinsics: Intrinsics, rows, cols, z_min, z_max):
    """深度圖（公尺）的一塊區域 → (相機座標的點 Nx3, 有效點數, 區域總像素數)。"""
    z = depth[rows, cols]
    vv, uu = np.mgrid[rows, cols]
    keep = np.isfinite(z) & (z >= z_min) & (z <= z_max)
    z = z[keep]
    pts = np.column_stack(((uu[keep] - intrinsics.ppx) * z / intrinsics.fx,
                           (vv[keep] - intrinsics.ppy) * z / intrinsics.fy, z))
    return pts, len(pts), depth[rows, cols].size


def ransac_plane(pts, threshold, iters, rng, accept=None):
    """RANSAC 擬合平面，再用內點重新擬合 → (內點遮罩, 單位法向量, 有向距離)；找不到回傳 None。

    accept(n, d)：只考慮通過的候選。n 是單位法向量、d = n·p（已調成 d ≥ 0，也就是 n 從相機指向平面）。
    不給 accept 時每個候選都算。
    """
    best = None
    best_count = -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        if accept is not None:
            d = float(n @ a)
            if not (accept(n, d) if d >= 0 else accept(-n, -d)):
                continue
        mask = np.abs((pts - a) @ n) < threshold
        count = int(np.count_nonzero(mask))
        if count > best_count:
            best, best_count = mask, count
    if best is None or best_count < 3:
        return None

    mask = best
    n, d = _plane_from_points(pts[mask])
    for _ in range(3):                  # 用全部內點重新擬合，再重選內點
        mask = np.abs(pts @ n - d) < threshold
        if np.count_nonzero(mask) < 3:
            return None
        n, d = _plane_from_points(pts[mask])
    return mask, n, d


def fit_wall_pose(depth_m, intrinsics: Intrinsics, *, center_frac=WALL_CENTER_FRAC, iters=WALL_RANSAC_ITERS,
                  seed=0) -> Optional[WallFit]:
    """深度圖（公尺，0 代表無效）→ 用畫面中央區域 RANSAC 擬合牆面。

    intrinsics 必須是這張深度圖自己的內參。中央有效點太少時回傳 None。
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    rows, cols = _center_slice(depth.shape[0], depth.shape[1], center_frac)
    pts, n_valid, total = region_points(depth, intrinsics, rows, cols, WALL_MIN_Z_M, WALL_MAX_Z_M)
    center_valid = n_valid / max(1, total)
    if n_valid < WALL_MIN_POINTS:
        return None
    rng = np.random.default_rng(seed)
    if len(pts) > WALL_MAX_POINTS:
        pts = pts[rng.choice(len(pts), WALL_MAX_POINTS, replace=False)]

    threshold = max(WALL_INLIER_MIN_M, WALL_INLIER_REL * float(np.median(pts[:, 2])))
    found = ransac_plane(pts, threshold, iters, rng)
    if found is None:
        return None
    mask, n, d = found
    if n[2] < 0:                        # 法向量朝向牆（離開相機）
        n, d = -n, -d
    residual = pts[mask] @ n - d
    rms = float(np.sqrt(np.mean(residual ** 2)))
    ratio = float(np.count_nonzero(mask)) / len(pts)
    pitch, yaw = pose_from_normal(n)
    fit = WallFit(pitch_deg=pitch, yaw_deg=yaw, distance_m=float(d), normal=[float(v) for v in n],
                  rms_m=rms, inlier_ratio=ratio, points_used=n_valid, center_valid_ratio=center_valid)
    if ratio < WARN_INLIER_RATIO:
        fit.warnings.append(f"警告：內點比例只有 {ratio:.0%}（< {WARN_INLIER_RATIO:.0%}）："
                            "牆面不夠空，或前方有東西，這次的角度不可信")
    if rms > WARN_RMS_M:
        fit.warnings.append(f"警告：平面擬合殘差 {rms * 100:.1f} cm（> {WARN_RMS_M * 100:.0f} cm）："
                            "牆面不平、有反光，或前方有東西，這次的角度不可信")
    return fit


def wall_failure_message(depth_m, center_frac=WALL_CENTER_FRAC) -> str:
    h, w = np.asarray(depth_m).shape
    rows, cols = _center_slice(h, w, center_frac)
    z = np.asarray(depth_m)[rows, cols]
    valid = np.count_nonzero(np.isfinite(z) & (z >= WALL_MIN_Z_M) & (z <= WALL_MAX_Z_M))
    return (f"錯誤：牆面擬合失敗：畫面中央只有 {valid} 個有效深度點（至少要 {WALL_MIN_POINTS}）。"
            "確認鏡頭對著牆、距離約 1.3 m、鏡頭前方沒有東西擋住")


def camera_forward_from_wall(wall_dist_m: float, camera_to_wall_m: float) -> float:
    """相機前後位置（同 CAMERA_FORWARD_M，輪軸中點前方為正）= 輪軸到牆 − 相機到牆。"""
    return wall_dist_m - camera_to_wall_m


def edge_occlusion(depth_m, *, band_frac=EDGE_BAND_FRAC, near_m=EDGE_NEAR_M, near_warn=EDGE_NEAR_WARN_FRAC,
                   invalid_excess=EDGE_INVALID_EXCESS, center_frac=CENTER_FRAC) -> dict:
    """上下左右各 band_frac 的帶狀區域：有效且 < near_m 的比例、無效（0）的比例。

    D435 在 1280×720 最近只量得到約 0.28 m，比這更近的東西在深度圖裡是「無效」，所以兩個比例都要看。
    無效比例用畫面中央當對照（畫面中央正常時應該很低）。
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    h, w = depth.shape
    bh, bw = max(1, int(round(h * band_frac))), max(1, int(round(w * band_frac)))
    invalid = ~np.isfinite(depth) | (depth <= 0.0)
    near = ~invalid & (depth < near_m)
    rows, cols = _center_slice(h, w, center_frac)
    center_invalid = float(np.mean(invalid[rows, cols]))
    bands = {"top": (slice(0, bh), slice(None)), "bottom": (slice(h - bh, h), slice(None)),
             "left": (slice(None), slice(0, bw)), "right": (slice(None), slice(w - bw, w))}
    sides = {}
    warnings = []
    for side, region in bands.items():
        near_frac = float(np.mean(near[region]))
        invalid_frac = float(np.mean(invalid[region]))
        near_hit = near_frac > near_warn
        invalid_hit = invalid_frac - center_invalid >= invalid_excess
        sides[side] = {"near_frac": near_frac, "invalid_frac": invalid_frac,
                       "near_warn": near_hit, "invalid_warn": invalid_hit}
        name = SIDE_NAMES[side]
        if near_hit:
            warnings.append(f"警告：{name}側邊緣有近距離物體入鏡（可能是籃子、支架或線材）："
                            f"{near_frac:.1%} 的像素深度 < {near_m} m（門檻 {near_warn:.0%}）")
        if invalid_hit:
            warnings.append(f"警告：{name}側邊緣有近距離物體入鏡（可能是籃子、支架或線材）："
                            f"無效深度 {invalid_frac:.0%}，比畫面中央 {center_invalid:.0%} 高出 "
                            f"{(invalid_frac - center_invalid) * 100:.0f} 個百分點；比 0.28 m 還近的東西量不到，"
                            "會變成無效而不是很近")
    notes = []
    if center_invalid > CENTER_INVALID_HIGH:
        notes.append(f"注意：畫面中央的無效比例就有 {center_invalid:.0%}，無效比例的對照失準；"
                     "請對著 1.3 m 外的牆再拍一次")
    return {"sides": sides, "center_invalid_frac": center_invalid, "warnings": warnings, "notes": notes,
            "warn": bool(warnings)}


def ascii_depth_map(depth_m, cols=48, rows=18, near_m=EDGE_NEAR_M) -> str:
    """字元圖：# 無效或 < near_m、+ 到 1.0 m、. 到 2.0 m、空白更遠。

    每一格取中位數（無效算 0），所以一格裡超過一半是無效或很近才會是 #。上下加邊框，空白才看得出來。
    """
    depth = np.nan_to_num(np.asarray(depth_m, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    depth[depth < 0] = 0.0
    h, w = depth.shape
    lines = ["+" + "-" * cols + "+"]
    for r in range(rows):
        y0, y1 = r * h // rows, (r + 1) * h // rows
        row = []
        for c in range(cols):
            x0, x1 = c * w // cols, (c + 1) * w // cols
            m = float(np.median(depth[y0:y1, x0:x1]))
            row.append("#" if m < near_m else "+" if m < 1.0 else "." if m < 2.0 else " ")
        lines.append("|" + "".join(row) + "|")
    lines.append("+" + "-" * cols + "+")
    lines.append(f"# 無效或 < {near_m} m　+ {near_m}–1.0 m　. 1.0–2.0 m　空白 > 2.0 m（畫面下方要看最下面幾列）")
    return "\n".join(lines)


def median_depth(stack_raw) -> np.ndarray:
    """N 幀 Z16 → 每個像素的中位數。0（無效）不參與；有效幀不到一半的像素算無效。"""
    arr = np.sort(np.asarray(stack_raw, dtype=np.uint16), axis=0)
    n = arr.shape[0]
    zeros = np.count_nonzero(arr == 0, axis=0)
    valid = n - zeros
    idx = np.minimum(zeros + np.maximum(valid - 1, 0) // 2, n - 1)   # 全程無效的像素：索引夾在範圍內，下面歸零
    med = np.take_along_axis(arr, idx[None, ...], axis=0)[0]
    med[valid * 2 < n] = 0
    return med


def analyze(raw_depth, raw_intr: Intrinsics, depth_scale: float, *, aligned_depth=None,
            aligned_intr: Optional[Intrinsics] = None, wall=False, wall_dist_m=None,
            car_env: Optional[dict] = None) -> dict:
    """輸入兩張 Z16（depth.png 與 depth_aligned.png 的內容）→ result.json 的分析區塊。"""
    raw_m = np.asarray(raw_depth, dtype=np.float64) * depth_scale
    view_m = raw_m if aligned_depth is None else np.asarray(aligned_depth, dtype=np.float64) * depth_scale
    out = {"edge": edge_occlusion(view_m), "edge_source": "depth" if aligned_depth is None else "depth_aligned",
           "ascii": ascii_depth_map(view_m), "wall": None, "aligned_check": None, "forward": None,
           "car_env": car_env, "wall_error": None}
    if not wall:
        return out
    fit = fit_wall_pose(raw_m, raw_intr)
    if fit is None:
        out["wall_error"] = wall_failure_message(raw_m)
        return out
    out["wall"] = asdict(fit)
    if aligned_depth is not None and aligned_intr is not None:
        # 管線的外參其實是彩色座標；兩者差的是深度與彩色鏡頭之間的旋轉（通常很小）。
        check = fit_wall_pose(view_m, aligned_intr)
        if check is not None:
            diff_p, diff_y = check.pitch_deg - fit.pitch_deg, check.yaw_deg - fit.yaw_deg
            out["aligned_check"] = {"pitch_deg": check.pitch_deg, "yaw_deg": check.yaw_deg,
                                    "pitch_diff_deg": diff_p, "yaw_diff_deg": diff_y,
                                    "warn": max(abs(diff_p), abs(diff_y)) > WARN_ALIGN_DIFF_DEG}
    if wall_dist_m is not None:
        forward = camera_forward_from_wall(wall_dist_m, fit.distance_m)
        current = (car_env or {}).get("forward_m")
        out["forward"] = {"wall_dist_m": wall_dist_m, "forward_m": forward, "car_env_forward_m": current,
                          "diff_m": None if current is None else forward - current}
    return out


def suggested_env_lines(result: dict, car_env: Optional[dict] = None) -> list:
    """建議填入 car.env 的行。量不到的兩個值（高度、左右）沿用目前的值，提醒用捲尺量。"""
    wall = result.get("wall")
    if not wall:
        return []
    env = car_env or {}
    lines = [f"export CAMERA_PITCH_DEG={wall['pitch_deg']:.1f}"]
    if env.get("height_m") is not None:
        lines.append(f"export CAMERA_HEIGHT_M={env['height_m']:g}   # 目前的值，請用捲尺量實際值")
    else:
        lines.append("export CAMERA_HEIGHT_M=<捲尺量>")
    forward = result.get("forward")
    if forward:
        lines.append(f"export CAMERA_FORWARD_M={forward['forward_m']:.3f}")
    elif env.get("forward_m") is not None:
        lines.append(f"export CAMERA_FORWARD_M={env['forward_m']:g}   # 目前的值；加 --wall-dist-m 才算得出來")
    if env.get("lateral_m") is not None:
        lines.append(f"export CAMERA_LATERAL_M={env['lateral_m']:g}   # 目前的值，請用捲尺量實際值（往左為正）")
    else:
        lines.append("export CAMERA_LATERAL_M=<捲尺量，往左為正>")
    lines.append(f"export CAMERA_YAW_DEG={wall['yaw_deg']:.1f}")
    return lines


def render_summary(result: dict, car_env: Optional[dict] = None) -> str:
    out = ["", "【深度字元圖】（對齊到彩色的畫面）" if result["edge_source"] == "depth_aligned" else "【深度字元圖】",
           result["ascii"], "", "【邊緣遮擋檢查】"]
    edge = result["edge"]
    out.append(f"畫面中央無效比例 {edge['center_invalid_frac']:.1%}（對照組）")
    for side, s in edge["sides"].items():
        out.append(f"  {SIDE_NAMES[side]}緣：深度 < {EDGE_NEAR_M} m {s['near_frac']:.1%}，無效 {s['invalid_frac']:.1%}")
    out.extend(edge["warnings"] or ["沒有發現近距離物體入鏡"])
    out.extend(edge["notes"])
    wall = result.get("wall")
    if result.get("wall_error"):
        out += ["", result["wall_error"]]
    if wall:
        env = car_env or {}
        def vs(key, value, unit):
            cur = env.get(key)
            return "" if cur is None else f"（car.env 目前 {cur:g}{unit}，差 {value - cur:+.2f}{unit}）"
        out += ["", "【牆面擬合】（深度串流本身的內參）",
                f"俯仰 {wall['pitch_deg']:+.2f}°（往上仰為正）{vs('pitch_deg', wall['pitch_deg'], '°')}",
                f"偏航 {wall['yaw_deg']:+.2f}°（從上往下看往左轉為正）{vs('yaw_deg', wall['yaw_deg'], '°')}",
                f"相機到牆 {wall['distance_m']:.3f} m（沿法向量）",
                f"殘差 {wall['rms_m'] * 100:.2f} cm、內點比例 {wall['inlier_ratio']:.0%}、"
                f"中央有效比例 {wall['center_valid_ratio']:.0%}"]
        out.extend(wall["warnings"])
        check = result.get("aligned_check")
        if check:
            out.append(f"對齊到彩色後再算一次：俯仰差 {check['pitch_diff_deg']:+.2f}°、偏航差 {check['yaw_diff_deg']:+.2f}°"
                       "（管線用的是彩色座標）")
            if check["warn"]:
                out.append(f"警告：兩種算法差超過 {WARN_ALIGN_DIFF_DEG}°，深度與彩色的對齊可能有問題，先別填這次的值")
        forward = result.get("forward")
        if forward:
            line = (f"相機前後位置 = {forward['wall_dist_m']:.3f} − {wall['distance_m']:.3f} = "
                    f"{forward['forward_m']:+.3f} m")
            if forward["diff_m"] is not None:
                line += f"（car.env 目前 {forward['car_env_forward_m']:g} m，差 {forward['diff_m']:+.3f} m）"
            out.append(line)
        out += ["", "限制："] + [f"  - {t}" for t in LIMITATIONS]
        out += ["", "建議填入 car.env 的相機外參行（只印出，沒有寫入，請自己確認後貼上）："]
        out += [f"  {line}" for line in suggested_env_lines(result, car_env)]
    else:
        out += ["", "沒有牆面擬合結果，不提供外參建議（要校正請加 --wall --wall-dist-m D）。"]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 存檔與讀檔
# ---------------------------------------------------------------------------
def _cv2():
    import cv2  # noqa: PLC0415 - 只有真的讀寫影像才需要

    return cv2


def _intr_to_dict(i: Optional[Intrinsics]):
    return None if i is None else asdict(i)


def save_snapshot(out_dir, color_bgr, raw_depth, aligned_depth, payload: dict) -> None:
    cv2 = _cv2()
    os.makedirs(out_dir, exist_ok=False)
    for name, img in (("color.png", color_bgr), ("depth.png", raw_depth), ("depth_aligned.png", aligned_depth)):
        if not cv2.imwrite(os.path.join(out_dir, name), img):
            raise SnapshotError(f"錯誤：寫不出 {name} 到 {out_dir}")
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def load_snapshot(directory) -> dict:
    """讀 save_snapshot 存的目錄。depth_aligned.png 可以沒有（改用 depth.png）。"""
    cv2 = _cv2()
    root = Path(directory)
    meta_path = root / "result.json"
    depth_path = root / "depth.png"
    if not meta_path.is_file() or not depth_path.is_file():
        raise SnapshotError(f"錯誤：{root} 裡要有 depth.png 與 result.json")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_intr = Intrinsics(**meta["depth_intrinsics"])
        scale = float(meta["depth_scale"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SnapshotError(f"錯誤：{meta_path} 缺少內參或深度比例尺：{exc!r}") from exc
    raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or raw.ndim != 2:
        raise SnapshotError(f"錯誤：{depth_path} 不是 16 位元單通道影像")
    aligned, aligned_intr = None, None
    aligned_path = root / "depth_aligned.png"
    if aligned_path.is_file() and meta.get("aligned_intrinsics"):
        aligned = cv2.imread(str(aligned_path), cv2.IMREAD_UNCHANGED)
        aligned_intr = Intrinsics(**meta["aligned_intrinsics"])
    return {"raw": raw, "raw_intr": raw_intr, "scale": scale, "aligned": aligned, "aligned_intr": aligned_intr}


def resolve_output_root(environ=None, disk_usage=shutil.disk_usage) -> str:
    """$B0_REC 必須有設定、不在 repo 裡、剩餘空間 > 1 GB。"""
    b0 = (os.environ if environ is None else environ).get("B0_REC", "").strip()
    if not b0:
        raise SnapshotError("錯誤：沒有設定 $B0_REC，拒絕執行（先 export B0_REC=/home/user01/project/b0_recordings）")
    if not os.path.isdir(b0):
        raise SnapshotError(f"錯誤：$B0_REC（{b0}）不是目錄")
    check_output_path(b0)
    free = disk_usage(b0).free
    if free <= MIN_FREE_BYTES:
        raise SnapshotError(f"錯誤：{b0} 只剩 {free / 1e9:.2f} GB（要大於 1 GB），拒絕寫入")
    return b0


# ---------------------------------------------------------------------------
# 相機 I/O：重用 follow.runner.LiveRealSenseSource（同樣的解析度、格式與 rs.align）
# ---------------------------------------------------------------------------
def other_camera_users() -> list:
    """正在跑的 follow.runner／b0_capture（會占住相機）。條件同 preflight.sh 第 4 項。"""
    found = []
    me = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        text = " ".join(a.decode("utf-8", "replace") for a in argv if a)
        if argv and b"python" in os.path.basename(argv[0]) and ("follow.runner" in text or "b0_capture" in text):
            found.append(f"{entry.name} {text[:100]}")
    return found


def ensure_realsense_on_path() -> None:
    """非互動 shell 不會讀 ~/.bashrc 的 PYTHONPATH（同 run_follow_car.sh）。"""
    if os.path.isdir(REALSENSE_PY_DIR) and REALSENSE_PY_DIR not in sys.path:
        sys.path.append(REALSENSE_PY_DIR)


class SnapshotSource(_runner.LiveRealSenseSource):
    """同一條串流，多拿一份未對齊的原始深度與它的內參。"""

    def read_pair(self, timeout_ms=None):
        timeout = timeout_ms if timeout_ms is not None else int(self.first_frame_timeout_s * 1000)
        fs = self._pipeline.wait_for_frames(timeout_ms=timeout)
        raw = fs.get_depth_frame()
        aligned = self._align.process(fs)
        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()
        if not raw or not color or not depth:
            return None
        return (np.asanyarray(raw.get_data()).copy(), np.asanyarray(depth.get_data()).copy(),
                np.asanyarray(color.get_data()).copy())

    def depth_intrinsics(self) -> Intrinsics:
        profile = self._pipeline.get_active_profile()
        return _intrinsics_of(profile.get_stream(self._rs.stream.depth).as_video_stream_profile())


BUSY_HELP = ("相機可能被占用（跟隨程式、realsense-viewer、rs-enumerate-devices 還開著？）或沒接好。"
             "先結束那些程式、檢查 USB 線，再跑一次")


def capture(frames: int, source_factory=None) -> dict:
    """開相機、丟掉暖機幀、收 frames 幀。任何失敗都丟 SnapshotError，不會卡住。"""
    users = other_camera_users()
    if users:
        raise SnapshotError("錯誤：相機被占用，下面的程式在跑，先結束它們：\n  " + "\n  ".join(users))
    ensure_realsense_on_path()
    factory = source_factory or SnapshotSource
    try:
        source = factory()
    except RunnerError as exc:
        raise SnapshotError(f"錯誤：開不了相機：{exc}\n{BUSY_HELP}") from exc
    except ImportError as exc:
        raise SnapshotError(f"錯誤：載入不了 pyrealsense2（{exc}）；確認 {REALSENSE_PY_DIR} 存在") from exc
    except Exception as exc:  # noqa: BLE001 - SDK 丟的錯誤種類很雜，一律轉成看得懂的訊息
        raise SnapshotError(f"錯誤：開不了相機：{exc!r}\n{BUSY_HELP}") from exc
    raws, aligneds, color = [], [], None
    try:
        needed = WARMUP_FRAMES + frames
        got = 0
        tries = 0
        while got < needed:
            tries += 1
            if tries > needed * 2:
                raise SnapshotError(f"錯誤：相機一直給不完整的幀（要 {needed} 幀，收到 {got}）。{BUSY_HELP}")
            try:
                pair = source.read_pair()
            except RuntimeError as exc:
                raise SnapshotError(f"錯誤：收不到影像：{exc}\n{BUSY_HELP}") from exc
            if pair is None:
                continue
            got += 1
            if got > WARMUP_FRAMES:
                raws.append(pair[0])
                aligneds.append(pair[1])
                color = pair[2]
        return {"raw": median_depth(raws), "aligned": median_depth(aligneds), "color": color,
                "raw_intr": source.depth_intrinsics(), "aligned_intr": source.intrinsics,
                "scale": float(source.depth_scale), "frames": frames}
    finally:
        try:
            source.close()
        except Exception:  # noqa: BLE001
            pass


def start_hang_guard(seconds: float):
    """SDK 的 pipeline.start 沒有逾時。卡住時印訊息、直接結束，現場才不會以為程式還在跑。"""
    def fire():
        print(f"錯誤：{seconds:.0f} 秒內開不了相機或收不完影像。{BUSY_HELP}", file=sys.stderr, flush=True)
        os._exit(3)

    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    return timer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def read_car_env(path=None) -> Optional[dict]:
    """car.env 只讀，用來比較與印建議；讀不到不影響量測。"""
    try:
        return parse_car_env(path or os.environ.get("CAR_ENV") or DEFAULT_CAR_ENV)
    except (OSError, ValueError) as exc:
        print(f"注意：讀不到 car.env，不做比較：{exc}", file=sys.stderr)
        return None


def run_from_files(a) -> int:
    snap = load_snapshot(a.from_files)
    env = read_car_env()
    result = analyze(snap["raw"], snap["raw_intr"], snap["scale"], aligned_depth=snap["aligned"],
                     aligned_intr=snap["aligned_intr"], wall=a.wall, wall_dist_m=a.wall_dist_m, car_env=env)
    print(f"離線重新分析：{a.from_files}（沒有開相機，也沒有寫入任何檔案）")
    print(render_summary(result, env))
    return 1 if result.get("wall_error") else 0


def run_capture(a) -> int:
    root = resolve_output_root()
    guard = start_hang_guard(OPEN_TIMEOUT_S + a.frames / 10.0)
    try:
        cap = capture(a.frames)
    finally:
        guard.cancel()
    env = read_car_env()
    result = analyze(cap["raw"], cap["raw_intr"], cap["scale"], aligned_depth=cap["aligned"],
                     aligned_intr=cap["aligned_intr"], wall=a.wall, wall_dist_m=a.wall_dist_m, car_env=env)
    out_dir = os.path.join(root, "mount_check", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    payload = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "frames": cap["frames"], "depth_scale": cap["scale"],
               "depth_intrinsics": _intr_to_dict(cap["raw_intr"]),
               "aligned_intrinsics": _intr_to_dict(cap["aligned_intr"]),
               "limitations": list(LIMITATIONS), "suggested_car_env": suggested_env_lines(result, env),
               **{k: v for k, v in result.items() if k != "ascii"}}
    save_snapshot(out_dir, cap["color"], cap["raw"], cap["aligned"], payload)
    print(f"已存檔：{out_dir}（color.png、depth.png、depth_aligned.png、result.json）")
    print(f"深度內參 fx={cap['raw_intr'].fx:.1f} fy={cap['raw_intr'].fy:.1f}；彩色內參 fx={cap['aligned_intr'].fx:.1f}")
    print(render_summary(result, env))
    return 1 if result.get("wall_error") else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wall", action="store_true", help="另外做牆面擬合，算出俯仰、偏航與相機到牆距離")
    ap.add_argument("--wall-dist-m", type=float, default=None,
                    help="捲尺量的輪軸中點地面投影到牆的水平距離（m）；要和 --wall 一起用")
    ap.add_argument("--from-files", default=None, metavar="DIR", help="離線重新分析已存檔的結果，不開相機")
    ap.add_argument("--frames", type=int, default=30, help="深度取中位數的幀數（預設 30）")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.frames < 1:
        ap.error("--frames 至少 1")
    if a.wall_dist_m is not None and (not a.wall or not math.isfinite(a.wall_dist_m) or a.wall_dist_m <= 0):
        ap.error("--wall-dist-m 要和 --wall 一起用，而且必須 > 0")
    try:
        return run_from_files(a) if a.from_files else run_capture(a)
    except SnapshotError as exc:
        print(exc, file=sys.stderr)
        return 3


__all__ = ["WallFit", "analyze", "ransac_plane", "region_points", "ascii_depth_map", "camera_forward_from_wall", "capture", "edge_occlusion",
           "fit_wall_pose", "load_snapshot", "main", "median_depth", "pose_from_normal", "render_summary",
           "resolve_output_root", "save_snapshot", "suggested_env_lines"]

if __name__ == "__main__":
    sys.exit(main())
