#!/usr/bin/env python3
"""相機安裝位置的純計算檢查：不開相機、不碰 ROS、不寫任何檔案。

    python3 tools/analysis/camera_mount_check.py [--height H] [--pitch P] [--forward F]
        [--lateral L] [--yaw Y] [--from-env]

輸出三張表（繁體中文）：
  1. 距離 0.6～3.0 m 時，畫面上下緣在人身上對應的高度、頭頂與腳是否入鏡
  2. 車上遮擋對照表：鏡頭前方 0.05～0.30 m 處，多高的東西會進入畫面下緣
  3. 外參誤差的敏感度表（用 follow.geometry.camera_point_to_body，和管線同一個換算）

--from-env 只讀 tools/robot/car.env（或環境變數 CAR_ENV 指的檔案），命令列給的值優先。
沒有 --from-env 時，未給的參數用改裝後的預估值（下面的 NEW_MOUNT）。

正負號和 car.env 相同（follow/geometry.py 的 CameraExtrinsics）：
  俯仰往上仰為正；偏航從上往下看往左轉為正；前後往車頭方向為正；左右往左為正。
距離一律從 base_footprint（輪軸中點的地面投影）量起，和 per_frame.csv 的 distance_m 相同。
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from follow.geometry import CameraExtrinsics, camera_point_to_body  # noqa: E402
from follow.runner import Intrinsics  # noqa: E402

# 這台 D435 實際回報的彩色內參（1280×720），取自實車場次的 meta.json color_intrinsics
# 。管線用對齊到彩色的深度，所以這也是管線換算用的內參。
# 注意 ppy 不在畫面正中間，所以畫面上下緣相對光軸並不對稱（上 20.8°、下 22.4°）。
D435_COLOR = Intrinsics(width=1280, height=720, fx=908.5234375, fy=908.73291015625,
                        ppx=627.243408203125, ppy=345.74609375)
NEW_MOUNT = CameraExtrinsics(pitch_deg=30.0, height_m=0.18, forward_m=-0.064, lateral_m=0.07, yaw_deg=0.0)
DEFAULT_CAR_ENV = REPO_ROOT / "tools/robot/car.env"

VIEW_DISTANCES = (0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)
PERSON_HEIGHTS = (1.50, 1.60, 1.75)
OCCLUSION_DISTANCES = (0.05, 0.10, 0.15, 0.20, 0.30)
SENSITIVITY_DISTANCES = (1.0, 1.5, 2.0)
# 深度錨點的離地高度：髖部中點約 0.9 m（DepthSampler 優先取髖部）
ANCHOR_HEIGHT_M = 0.90
D435_MIN_Z_M = 0.28                # 1280×720 時 D435 量得到的最近距離

ENV_KEYS = {"pitch_deg": "CAMERA_PITCH_DEG", "height_m": "CAMERA_HEIGHT_M", "forward_m": "CAMERA_FORWARD_M",
            "lateral_m": "CAMERA_LATERAL_M", "yaw_deg": "CAMERA_YAW_DEG"}


# --- car.env（唯讀）-------------------------------------------------------------------------
def parse_car_env(path) -> dict:
    """讀 car.env 的相機外參 → CameraExtrinsics 的欄位名稱與值。

    不 source、不寫入。沒有的變數不放進回傳值；值不是數字（例如 REPLACE_ME）丟 ValueError。
    同一個變數出現多次時以最後一次為準（和 source 相同）。
    """
    wanted = {v: k for k, v in ENV_KEYS.items()}
    out = {}
    pattern = re.compile(r"^\s*(?:export\s+)?([A-Z_]+)=(.*)$")
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = pattern.match(line)
        if not m or m.group(1) not in wanted:
            continue
        raw = m.group(2).split("#", 1)[0].strip().strip("\"'")
        try:
            out[wanted[m.group(1)]] = float(raw)
        except ValueError:
            raise ValueError(f"{path}：{m.group(1)}={raw!r} 不是數字（還沒量好？）") from None
    return out


def extrinsics_from_env(path) -> CameraExtrinsics:
    """car.env → CameraExtrinsics；沒有的變數視為 0（和 follow/config.py 的預設相同）。"""
    return CameraExtrinsics(**parse_car_env(path))


# --- 幾何 ---------------------------------------------------------------------------------
def body_point_to_pixel(x, y, h, mount: CameraExtrinsics, intr: Intrinsics = D435_COLOR):
    """車體座標的一點（前 x、左 y、離地 h）→ 相機看到的 (u, v, Z)。

    camera_point_to_body 的反函數，只用來產生模擬輸入；換回車體座標一律呼叫
    camera_point_to_body，tests/test_camera_mount_check.py 驗證兩者互逆。
    """
    dx, dy = x - mount.forward_m, y - mount.lateral_m
    psi = math.radians(mount.yaw_deg)
    fwd = math.cos(psi) * dx + math.sin(psi) * dy
    left = -math.sin(psi) * dx + math.cos(psi) * dy
    up = h - mount.height_m
    th = math.radians(mount.pitch_deg)
    z = fwd * math.cos(th) + up * math.sin(th)
    y_cam = fwd * math.sin(th) - up * math.cos(th)
    x_cam = -left
    return intr.ppx + x_cam * intr.fx / z, intr.ppy + y_cam * intr.fy / z, z


def frame_edge_elevations(mount: CameraExtrinsics, intr: Intrinsics = D435_COLOR) -> tuple[float, float]:
    """(下緣, 上緣) 的光線相對水平面的仰角（度），畫面中央那一欄。"""
    top = mount.pitch_deg + math.degrees(math.atan(intr.ppy / intr.fy))
    bottom = mount.pitch_deg - math.degrees(math.atan((intr.height - intr.ppy) / intr.fy))
    return bottom, top


def visible_height_range(distance_m, mount: CameraExtrinsics, intr: Intrinsics = D435_COLOR):
    """人站在正前方 distance_m（從輪軸中點量）時，畫面下緣與上緣對應的離地高度 (m)。"""
    horizontal = distance_m - mount.forward_m
    bottom, top = frame_edge_elevations(mount, intr)
    return (mount.height_m + horizontal * math.tan(math.radians(bottom)),
            mount.height_m + horizontal * math.tan(math.radians(top)))


def min_distance_head_in_frame(person_height_m, mount: CameraExtrinsics, intr: Intrinsics = D435_COLOR):
    """頭頂完整入鏡的最近距離（從輪軸中點量，m）。"""
    _, top = frame_edge_elevations(mount, intr)
    return (person_height_m - mount.height_m) / math.tan(math.radians(top)) + mount.forward_m


def occlusion_height(ahead_m, mount: CameraExtrinsics, intr: Intrinsics = D435_COLOR) -> float:
    """鏡頭前方 ahead_m（水平）處，離地高於這個值的東西就會進入畫面下緣。"""
    bottom, _ = frame_edge_elevations(mount, intr)
    return mount.height_m + ahead_m * math.tan(math.radians(bottom))


def view_table(mount, intr=D435_COLOR, distances=VIEW_DISTANCES, heights=PERSON_HEIGHTS) -> list[dict]:
    rows = []
    for d in distances:
        low, high = visible_height_range(d, mount, intr)
        rows.append({"distance_m": d, "bottom_m": low, "top_m": high,
                     "head_in_frame": {h: high >= h for h in heights},
                     "feet_in_frame": low <= 0.0})
    return rows


def occlusion_table(mount, intr=D435_COLOR, distances=OCCLUSION_DISTANCES) -> list[dict]:
    return [{"ahead_m": a, "height_m": occlusion_height(a, mount, intr),
             # 中央光線斜距：比 D435 最短距離還近的東西，深度圖裡是無效（0），不是「很近」
             "below_min_z": a / math.cos(math.radians(frame_edge_elevations(mount, intr)[0])) < D435_MIN_Z_M}
            for a in distances]


def _measured(distance_m, true_mount, config_mount, intr, anchor_h):
    """真實安裝 true_mount 下站在正前方的人，用 config_mount 換算後的 (距離, 方位角°)。"""
    u, v, z = body_point_to_pixel(distance_m, 0.0, anchor_h, true_mount, intr)
    x, y = camera_point_to_body(u, v, z, intr.fx, intr.fy, intr.ppx, intr.ppy, config_mount)
    return math.hypot(x, y), math.degrees(math.atan2(y, x))


def sensitivity_cases(mount: CameraExtrinsics) -> list[tuple[str, CameraExtrinsics, CameraExtrinsics]]:
    """(名稱, 真實安裝, 設定值)。除了左右 +0.07 那一列之外，真實安裝都是 mount。"""
    def cfg(**delta):
        vals = {f: getattr(mount, f) for f in ENV_KEYS}
        for k, v in delta.items():
            vals[k] += v
        return CameraExtrinsics(**vals)

    in_left = CameraExtrinsics(pitch_deg=mount.pitch_deg, height_m=mount.height_m, forward_m=mount.forward_m,
                               lateral_m=0.07, yaw_deg=mount.yaw_deg)
    fill_zero = CameraExtrinsics(pitch_deg=mount.pitch_deg, height_m=mount.height_m, forward_m=mount.forward_m,
                                 lateral_m=0.0, yaw_deg=mount.yaw_deg)
    return [("俯仰 +5°", mount, cfg(pitch_deg=5.0)), ("俯仰 −5°", mount, cfg(pitch_deg=-5.0)),
            ("高度 +0.05 m", mount, cfg(height_m=0.05)), ("高度 −0.05 m", mount, cfg(height_m=-0.05)),
            ("前後 +0.05 m", mount, cfg(forward_m=0.05)), ("前後 −0.05 m", mount, cfg(forward_m=-0.05)),
            ("左右 +0.10 m", mount, cfg(lateral_m=0.10)), ("左右 −0.10 m", mount, cfg(lateral_m=-0.10)),
            ("實際在左 0.07 m、設定填 0", in_left, fill_zero),
            ("偏航 +3°", mount, cfg(yaw_deg=3.0)), ("偏航 −3°", mount, cfg(yaw_deg=-3.0))]


def sensitivity_table(mount, intr=D435_COLOR, distances=SENSITIVITY_DISTANCES,
                      anchor_h=ANCHOR_HEIGHT_M) -> list[dict]:
    """誤差 = 設定值有誤時的換算結果 − 設定值正確時的換算結果。"""
    rows = []
    for name, true_mount, config_mount in sensitivity_cases(mount):
        cells = {}
        for d in distances:
            d0, b0 = _measured(d, true_mount, true_mount, intr, anchor_h)
            d1, b1 = _measured(d, true_mount, config_mount, intr, anchor_h)
            cells[d] = {"distance_err_m": d1 - d0, "bearing_err_deg": b1 - b0}
        rows.append({"name": name, "cells": cells})
    return rows


# --- 輸出 ---------------------------------------------------------------------------------
def _yn(flag: bool) -> str:
    return "入鏡" if flag else "切掉"


def render_view_table(mount, intr=D435_COLOR) -> str:
    head = " | ".join(f"{h:.2f} m 頭頂" for h in PERSON_HEIGHTS)
    lines = [f"| 距離 (m) | 下緣高度 (m) | 上緣高度 (m) | {head} | 腳 |",
             "|---:|---:|---:|" + ":-:|" * len(PERSON_HEIGHTS) + ":-:|"]
    for r in view_table(mount, intr):
        cells = " | ".join(_yn(r["head_in_frame"][h]) for h in PERSON_HEIGHTS)
        lines.append(f"| {r['distance_m']:.1f} | {r['bottom_m']:.2f} | {r['top_m']:.2f} | {cells} "
                     f"| {_yn(r['feet_in_frame'])} |")
    return "\n".join(lines)


def render_occlusion_table(mount, intr=D435_COLOR) -> str:
    lines = ["| 鏡頭前方 (m) | 離地高於這個值就入鏡 (m) | 比鏡頭高出 (m) | 深度圖裡會是 |", "|---:|---:|---:|---|"]
    for r in occlusion_table(mount, intr):
        kind = f"無效（0，比 D435 最短 {D435_MIN_Z_M} m 還近）" if r["below_min_z"] else "有效的近距離值"
        lines.append(f"| {r['ahead_m']:.2f} | {r['height_m']:.3f} | {r['height_m'] - mount.height_m:+.3f} | {kind} |")
    return "\n".join(lines)


def render_sensitivity_table(mount, intr=D435_COLOR) -> str:
    head = " | ".join(f"{d:.1f} m 距離差／方位差" for d in SENSITIVITY_DISTANCES)
    lines = [f"| 設定值的誤差 | {head} |", "|---|" + "---:|" * len(SENSITIVITY_DISTANCES)]
    for r in sensitivity_table(mount, intr):
        cells = " | ".join(f"{r['cells'][d]['distance_err_m']:+.3f} m／{r['cells'][d]['bearing_err_deg']:+.2f}°"
                           for d in SENSITIVITY_DISTANCES)
        lines.append(f"| {r['name']} | {cells} |")
    return "\n".join(lines)


def render_report(mount: CameraExtrinsics, intr: Intrinsics = D435_COLOR, source: str = "") -> str:
    bottom, top = frame_edge_elevations(mount, intr)
    near = "、".join(f"{h:.2f} m 的人 {min_distance_head_in_frame(h, mount, intr):.2f} m"
                     for h in PERSON_HEIGHTS)
    parts = [
        f"相機安裝（{source}）：俯仰 {mount.pitch_deg:g}°、高度 {mount.height_m:g} m、前後 {mount.forward_m:g} m、"
        f"左右 {mount.lateral_m:g} m、偏航 {mount.yaw_deg:g}°",
        f"內參：{intr.width}×{intr.height} fx={intr.fx:.1f} fy={intr.fy:.1f} ppx={intr.ppx:.1f} ppy={intr.ppy:.1f}",
        f"畫面下緣仰角 {bottom:+.1f}°、上緣仰角 {top:+.1f}°（相對水平面，往上為正）",
        "",
        "【一、人在畫面裡的可視範圍】（距離從輪軸中點量；畫面中央那一欄）",
        render_view_table(mount, intr),
        "",
        f"頭頂完整入鏡的最近距離：{near}。比這更近時 bbox 會貼齊畫面上緣，"
        "管線會判成截斷而延後 ReID 核對（follow/reid.py 的 is_truncated）。",
        "",
        "【二、車上遮擋對照表】（比表中高度還高的東西，會出現在畫面下緣）",
        render_occlusion_table(mount, intr),
        "",
        f"【三、外參敏感度】（人站在正前方，深度取在離地 {ANCHOR_HEIGHT_M} m 的髖部；誤差 = 設定值有誤 − 設定值正確）",
        render_sensitivity_table(mount, intr),
        "",
        "高度那兩列是 0：CAMERA_HEIGHT_M 不進入 camera_point_to_body，只記錄與檢查合理性。",
    ]
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=float, default=None, help="鏡頭離地高度（m）")
    ap.add_argument("--pitch", type=float, default=None, help="俯仰（度，往上仰為正）")
    ap.add_argument("--forward", type=float, default=None, help="前後（m，輪軸中點前方為正，後方填負數）")
    ap.add_argument("--lateral", type=float, default=None, help="左右（m，往左為正，右邊填負數）")
    ap.add_argument("--yaw", type=float, default=None, help="偏航（度，從上往下看往左轉為正）")
    ap.add_argument("--from-env", action="store_true", help="從 car.env 讀目前的值（只讀不寫）；命令列給的值優先")
    a = ap.parse_args(argv)

    source = "改裝預估值"
    vals = {f: getattr(NEW_MOUNT, f) for f in ENV_KEYS}
    if a.from_env:
        path = os.environ.get("CAR_ENV") or str(DEFAULT_CAR_ENV)
        try:
            vals = {f: 0.0 for f in ENV_KEYS}
            vals.update(parse_car_env(path))
        except (OSError, ValueError) as exc:
            print(f"錯誤：讀不到 car.env：{exc}", file=sys.stderr)
            return 2
        source = path
    given = {"height_m": a.height, "pitch_deg": a.pitch, "forward_m": a.forward,
             "lateral_m": a.lateral, "yaw_deg": a.yaw}
    overrides = {k: v for k, v in given.items() if v is not None}
    if overrides:
        source += "＋命令列"
    vals.update(overrides)
    if not all(math.isfinite(v) for v in vals.values()):
        print("錯誤：參數必須是有限的數字", file=sys.stderr)
        return 2
    if vals["height_m"] <= 0 or not -60.0 <= vals["pitch_deg"] <= 60.0:
        print("錯誤：--height 必須 > 0，--pitch 必須在 ±60° 內（和 follow/config.py 的檢查相同）", file=sys.stderr)
        return 2
    print(render_report(CameraExtrinsics(**vals), source=source))
    return 0


if __name__ == "__main__":
    sys.exit(main())
