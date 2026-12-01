"""實車紀錄分析：bag 讀取與對齊、靜態物、人的光達位置、建檔嘗試整理。

輸入一律唯讀：sqlite 用 immutable 模式開，不會在資料夾留下 -wal／-shm。損毀的 bag
退回 breadcrumb_run_review.salvage_bag 的葉頁掃描。不連 ROS、不開相機、不讀影像。
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.analysis.breadcrumb_replay import _f, load_run  # noqa: E402
from tools.analysis.breadcrumb_run_review import (  # noqa: E402
    joined, salvage_bag, scan_from_cdr, twist_from_cdr,
)

LIDAR_X = -0.025            # 這台車的光達在 base_footprint 前方 −0.025 m（守門程式啟動參數）
FP_FRONT, FP_REAR, FP_HALF = 0.09, 0.275, 0.16
MARGIN = 0.05


def read_bag(path) -> dict:
    """{topic: [(t_epoch, blob), ...]}，依時間排序。"""
    path = Path(path)
    db = path if path.suffix == ".db3" else next(path.glob("*.db3"))
    out: dict = defaultdict(list)
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
        names = dict(con.execute("select id,name from topics"))
        for tid, ts, blob in con.execute("select topic_id,timestamp,data from messages order by timestamp"):
            out[names[tid]].append((ts / 1e9, bytes(blob)))
        con.close()
    except sqlite3.DatabaseError:
        bag = salvage_bag(db)
        out = defaultdict(list)
        for ts, tid, blob in bag["messages"]:
            out[bag["topics"].get(tid, str(tid))].append((ts / 1e9, blob))
    return dict(out)


def odom_from_cdr(blob: bytes) -> tuple[float, float, float, float, float]:
    """nav_msgs/Odometry → (x, y, yaw, v, w)。"""
    off = 4 + 8
    n = struct.unpack_from("<I", blob, off)[0]
    off += 4 + n
    off = 4 + (((off - 4) + 3) & ~3)
    n = struct.unpack_from("<I", blob, off)[0]       # child_frame_id
    off += 4 + n
    off = 4 + (((off - 4) + 7) & ~7)
    x, y, _z, qx, qy, qz, qw = struct.unpack_from("<7d", blob, off)
    off += 7 * 8 + 36 * 8
    vx, _vy, _vz, _wx, _wy, wz = struct.unpack_from("<6d", blob, off)
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return x, y, yaw, vx, wz


def status_from_cdr(blob: bytes) -> dict:
    n = struct.unpack_from("<I", blob, 4)[0]
    return json.loads(blob[8:8 + n].rstrip(b"\0").decode("utf-8", "replace"))


def align_offset(cmd_rows: Sequence[dict], twists: Sequence[tuple[float, bytes]]) -> dict:
    """bag epoch − t_mono：cmd_log 的 sent 值與 bag 的 /follow/cmd_vel 逐字比對（值相同才算同一筆）。"""
    by_val: dict = defaultdict(list)
    for t, blob in twists:
        lx, az = twist_from_cdr(blob)
        if az != 0.0 or lx != 0.0:
            by_val[(round(lx, 6), round(az, 6))].append(t)
    diffs = []
    for r in cmd_rows:
        lx, az, tm = _f(r["sent_linear"]), _f(r["sent_angular"]), _f(r["t_mono"])
        if None in (lx, az, tm) or (lx == 0.0 and az == 0.0):
            continue
        ts = by_val.get((round(lx, 6), round(az, 6)))
        if ts and len(ts) == 1:
            diffs.append(ts[0] - tm)
    diffs.sort()
    if not diffs:
        return {"matched": 0, "offset": None}
    m = diffs[len(diffs) // 2]
    tight = [d for d in diffs if abs(d - m) < 0.5]
    return {"matched": len(tight), "offset": m, "spread_p10_p90_s": (tight[len(tight) // 10], tight[9 * len(tight) // 10])}


def run_epoch_offset(run: dict, bag: dict) -> dict:
    """回傳 epoch_minus_trel：t_epoch = t_rel + 這個值。t_mono−t_rel 取 per_frame 與 cmd_log 同幀的中位數。"""
    al = align_offset(run["cmd_rows"], bag.get("/follow/cmd_vel", []))
    offs = sorted(float(c["t_mono"]) - float(r["t_rel_s"]) for r in run["per_frame"]
                  for c in [run["cmd_by_frame"].get(int(r["frame_number"]))] if c)
    al["mono_minus_trel"] = offs[len(offs) // 2]
    al["epoch_minus_trel"] = None if al["offset"] is None else al["offset"] + al["mono_minus_trel"]
    return al


class BagSeries:
    """把 bag 換到這場的 t_rel 時間軸，提供 scans、odom、status、cmd。"""

    def __init__(self, bag: dict, epoch_minus_trel: float, t0: float = -5.0, t1: float = 1e9):
        self.scans, self.odom, self.status, self.cmd_in, self.cmd_out = [], [], [], [], []
        for t, b in bag.get("/scan", []):
            t = t - epoch_minus_trel
            if t0 <= t <= t1:
                self.scans.append((t, *scan_from_cdr(b)))
        for t, b in bag.get("/odom", []):
            t = t - epoch_minus_trel
            if t0 <= t <= t1:
                self.odom.append((t, *odom_from_cdr(b)))
        for t, b in bag.get("/cmd_vel_guard/status", []):
            t = t - epoch_minus_trel
            if t0 <= t <= t1:
                self.status.append((t, status_from_cdr(b)))
        for name, dst in (("/follow/cmd_vel", self.cmd_in), ("/cmd_vel", self.cmd_out)):
            for t, b in bag.get(name, []):
                t = t - epoch_minus_trel
                if t0 <= t <= t1:
                    dst.append((t, *twist_from_cdr(b)))
        self._odom_t = [o[0] for o in self.odom]

    def pose_at(self, t: float):
        i = bisect.bisect_left(self._odom_t, t)
        cands = [k for k in (i - 1, i) if 0 <= k < len(self.odom)]
        return self.odom[min(cands, key=lambda k: abs(self._odom_t[k] - t))] if cands else None


def scan_points_body(scan, lidar_x: float = LIDAR_X, rmin: float = 0.05, rmax: float = 8.0) -> list[tuple[float, float]]:
    """(t, a_min, a_inc, ranges) → 車體座標點。"""
    _, a_min, a_inc, ranges = scan
    out = []
    for i, r in enumerate(ranges):
        if math.isfinite(r) and rmin < r < rmax:
            a = a_min + i * a_inc
            out.append((r * math.cos(a) + lidar_x, r * math.sin(a)))
    return out


def body_to_world_pts(pose, pts):
    _, x, y, yaw = pose[:4]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in pts]


def occupancy(series: BagSeries, t0: float, t1: float, cell: float = 0.05, stride: int = 1) -> dict:
    """世界座標格點：{(i,j): 被掃到次數}，與使用的 scan 數。每筆 scan 每格只算一次。"""
    hits: Counter = Counter()
    used = 0
    for sc in series.scans[::stride]:
        if not t0 <= sc[0] <= t1:
            continue
        pose = series.pose_at(sc[0])
        if pose is None:
            continue
        used += 1
        hits.update({(math.floor(wx / cell), math.floor(wy / cell))
                     for wx, wy in body_to_world_pts(pose, scan_points_body(sc))})
    return {"hits": hits, "used": used, "cell": cell}


def clusters(cells: Sequence[tuple[int, int]], cell: float, link: int = 2) -> list[dict]:
    """把格子依 8 連通（容許 link 格間隙）分群，回傳每群的外框。"""
    remaining = set(cells)
    out = []
    while remaining:
        seed = remaining.pop()
        stack, group = [seed], [seed]
        while stack:
            i, j = stack.pop()
            for di in range(-link, link + 1):
                for dj in range(-link, link + 1):
                    q = (i + di, j + dj)
                    if q in remaining:
                        remaining.discard(q)
                        stack.append(q)
                        group.append(q)
        xs = [(g[0] + 0.5) * cell for g in group]
        ys = [(g[1] + 0.5) * cell for g in group]
        out.append({"n": len(group), "xmin": min(xs), "xmax": max(xs), "ymin": min(ys), "ymax": max(ys),
                    "cx": sum(xs) / len(xs), "cy": sum(ys) / len(ys), "cells": group})
    return sorted(out, key=lambda c: -c["n"])



# ------------------------------------------------------------------ 守門與車體間距
def _load_guard():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cmd_vel_guard_ro", Path(__file__).resolve().parents[2] / "tools/robot/cmd_vel_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def footprint_gap(x: float, y: float, front=FP_FRONT, rear=FP_REAR, half=FP_HALF) -> float:
    """車體座標的點到車體矩形的距離（m），矩形內為 0。"""
    dx = max(-rear - x, 0.0, x - front)
    dy = max(abs(y) - half, 0.0)
    return math.hypot(dx, dy)


def scan_review(series: BagSeries, t0: float, t1: float) -> list[dict]:
    """每筆 scan：守門程式同一套判斷（ω=0）的最近點世界座標、全周到車體最近距離、前方無效比例。"""
    g = _load_guard()
    geom = g.ObstacleGeometry(FP_FRONT, FP_REAR, FP_HALF, LIDAR_X, 0.0, 0.0, MARGIN)
    out = []
    for sc in series.scans:
        if not t0 <= sc[0] <= t1:
            continue
        t, a_min, a_inc, ranges = sc
        pts = g.scan_to_points(ranges, a_min, a_inc, 0.0, math.inf, geom)
        pose = series.pose_at(t)
        hw = geom.half_width + geom.margin
        cor = sorted((x, y) for x, y in pts if x > geom.front and abs(y) <= hw)
        near = (cor[1][0] - geom.front) if len(cor) >= 2 else None
        wp = None
        if near is not None:
            wp = body_to_world_pts(pose, [cor[1]])[0]
        gaps = [(footprint_gap(x, y), x, y) for x, y in pts]
        best = min(gaps, default=(math.inf, None, None))
        out.append({"t": t, "near": near, "near_world": wp, "n_corridor": len(cor), "min_gap": best[0],
                    "min_gap_body": (best[1], best[2]), "x": pose[1], "y": pose[2], "yaw": pose[3]})
    return out


def segments(series: Sequence[tuple[float, str]], t_end: Optional[float] = None) -> list[dict]:
    """[(t, label)] → 連續同值區段。"""
    out: list[dict] = []
    for t, lab in series:
        if out and out[-1]["label"] == lab:
            out[-1]["t1"] = t
        else:
            out.append({"label": lab, "t0": t, "t1": t})
    if t_end is not None and out:
        out[-1]["t1"] = t_end
    return out


def guard_phases(series: BagSeries, t0: float, t1: float) -> list[dict]:
    """/cmd_vel_guard/status 的 action 區段，附該段 near、/follow/cmd_vel、/cmd_vel、odom 速度。"""
    st = [(t, s) for t, s in series.status if t0 <= t <= t1]
    segs = segments([(t, s["action"]) for t, s in st], t1)

    def stats(vals):
        vals = sorted(vals)
        return None if not vals else {"min": round(vals[0], 3), "med": round(vals[len(vals) // 2], 3), "max": round(vals[-1], 3)}

    for g in segs:
        a, b = g["t0"], g["t1"]
        g["dur_s"] = round(b - a, 2)
        g["near"] = stats([s["nearest_front_m"] for t, s in st if a <= t <= b and s["nearest_front_m"] is not None])
        g["req_v"] = stats([c[1] for c in series.cmd_in if a <= c[0] <= b])
        g["sent_v"] = stats([c[1] for c in series.cmd_out if a <= c[0] <= b])
        g["odom_v"] = stats([o[4] for o in series.odom if a <= o[0] <= b])
        p0, p1 = series.pose_at(a), series.pose_at(b)
        g["moved_m"] = round(math.hypot(p1[1] - p0[1], p1[2] - p0[2]), 3)
    return segs


def person_world(rows: Sequence[dict]) -> list[dict]:
    """用 per_frame 的距離與方位、cmd_log 的 odom 算人的世界座標。"""
    out = []
    for r in rows:
        d, b, x, y, yaw = (_f(r.get(k)) for k in ("distance_m", "bearing_follow_deg", "c_odom_x", "c_odom_y", "c_odom_yaw"))
        if None in (d, b, x, y, yaw):
            continue
        a = yaw + math.radians(b)
        out.append({"t": float(r["t_rel_s"]), "x": x + d * math.cos(a), "y": y + d * math.sin(a), "d": d, "b": b, "state": r["state"],
                    "visible": r["target_id"] in r["track_ids"].split()})
    return out


def enroll_attempts(rows: Sequence[dict]) -> list[dict]:
    """每次綁定→建檔的結果：開始、結束、距離、畫面人數、結束原因、取樣數。"""
    out, cur = [], None
    prev_end = 0.0
    for r in rows:
        tr = r["transition"]
        t = float(r["t_rel_s"])
        if "BIND_SUCCESS" in tr:
            cur = {"t_bind": t, "tid": r["target_id"], "idle_before_s": round(t - prev_end, 2),
                   "d_start": _f(r["distance_m"]), "b_start": _f(r["bearing_follow_deg"]),
                   "ids": set(), "nmax": 0, "n2plus": 0, "frames": 0, "ds": [], "skips": Counter(),
                   "samples": []}
        if cur is not None:
            ids = r["track_ids"].split()
            cur["ids"].update(ids)
            cur["nmax"] = max(cur["nmax"], len(ids))
            cur["n2plus"] += len(ids) >= 2
            cur["frames"] += 1
            d = _f(r["distance_m"])
            if d is not None:
                cur["ds"].append(d)
            for e in r["events"].split(" | "):
                if e.startswith("ENROLL_SKIP"):
                    cur["skips"][e.split()[1]] += 1
                elif e.startswith("ENROLL_SAMPLE"):
                    cur["samples"].append(f"{t:.1f}:{e.split()[1] if len(e.split()) > 1 else ''}")
            if "ENROLLING->" in tr:
                ev = [e for e in r["events"].split(" | ") if e.startswith("ENROLL_")
                      and not e.startswith(("ENROLL_SAMPLE", "ENROLL_SKIP"))]
                cur.update(t_end=t, dur_s=round(t - cur["t_bind"], 2), result=tr.split(":")[-1],
                           detail=ev[-1] if ev else "", ids=sorted(cur["ids"], key=int),
                           d_min=min(cur["ds"], default=None), d_max=max(cur["ds"], default=None),
                           n2plus_pct=round(100.0 * cur["n2plus"] / max(1, cur["frames"]), 0),
                           skips=dict(cur["skips"]))
                del cur["ds"]
                out.append(cur)
                cur = None
                prev_end = t
    return out



# ------------------------------------------------------------------ 時間軸（含 guard 之後實際速度）
def timeline_md(run_dir, bag, out_path) -> dict:
    from tools.analysis.breadcrumb_run_review import timeline_rows
    run = load_run(run_dir)
    rows = joined(run)
    al = run_epoch_offset(run, bag)
    tend = float(rows[-1]["t_rel_s"])
    series = BagSeries(bag, al["epoch_minus_trel"], -1.0, tend + 1.0)
    cmd_t = [c[0] for c in series.cmd_out]
    mc = run["meta"]["config"]
    tgt = [float(r["distance_m"]) - float(r["linear_x"]) / 0.8 for r in rows
           if r["state"] == "FOLLOWING" and r["distance_m"] and 0.01 < float(r["linear_x"]) < 0.14]
    tgt.sort()
    atts = enroll_attempts(rows)
    states = Counter(r["state"] for r in rows)
    fmt = lambda v, nd=2: "" if v is None else f"{v:.{nd}f}"  # noqa: E731
    lines = [f"# 時間軸：{Path(run_dir).name}", "",
             "## 參數確認", "",
             f"- control_mode={mc['control_mode']}、breadcrumb_strict={mc['breadcrumb_strict']}、lookahead_m={mc['lookahead_m']}、"
             f"max_linear={mc['max_linear_ms']}、max_angular={mc['max_angular_rads']}",
             f"- 外參：pitch={mc['camera_pitch_deg']}、height={mc['camera_height_m']}、forward={mc['camera_forward_m']}、"
             f"lateral={mc['camera_lateral_m']}、yaw={mc['camera_yaw_deg']}",
             f"- target_dist_m（meta.json 未記錄，由 linear_x = 0.8 × (d − target) 反推）：{len(tgt)} 列，中位數 "
             f"{tgt[len(tgt) // 2]:.3f}，p10 {tgt[len(tgt) // 10]:.3f}，p90 {tgt[9 * len(tgt) // 10]:.3f}",
             f"- 幀數 {len(rows)}；狀態幀數 {dict(states)}；場長 {tend:.1f} s；結束 {run['meta'].get('stop_signal')}",
             f"- bag 對齊：cmd_log 與 /follow/cmd_vel 逐值比對 {al['matched']} 筆，p10–p90 差 "
             f"{(al['spread_p10_p90_s'][1] - al['spread_p10_p90_s'][0]) * 1000:.2f} ms", "",
             "## 綁定與建檔嘗試", "",
             "| 綁定 t | id | 綁定前 IDLE (s) | 距離起始 | 距離範圍 | 畫面 track | ≥2 人幀比 | 花費 (s) | 結果 | 取樣 front/side/back、略過 |",
             "|---:|---:|---:|---:|---|---|---:|---:|---|---|"]
    for a in atts:
        lines.append(f"| {a['t_bind']:.2f} | {a['tid']} | {a['idle_before_s']:.1f} | {fmt(a['d_start'])} | "
                     f"{fmt(a['d_min'])}–{fmt(a['d_max'])} | {' '.join(a['ids'])} | {a['n2plus_pct']:.0f}% | {a['dur_s']:.2f} | "
                     f"{a['result']} | {a['detail']}；略過 {a['skips']} |")
    lines += ["", "最後一次建檔的取樣序列：" + " ".join(atts[-1]["samples"]) if atts else "", "",
              "## 每 0.5 秒（取該區間最後一幀）", "",
              "`要求` 是 pipeline 的值，`送出` 是 bridge 發到 /follow/cmd_vel 的值，`guard後` 是 bag 的 /cmd_vel（守門程式實際轉發，取該幀時間最接近的一筆）。"
              "前方 m 是 guard 回報的 ω=0 走廊最近距離（車體前緣量起）。", "",
              "| t(s) | 狀態 | id | 人數 | 距離 | 車體方位° | 要求v | 要求ω | 送出v | 送出ω | guard後v | odom v | odom ω | yaw° | guard | 前方m | 事件 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    by_t = {}
    for r in rows:
        by_t[int(float(r["t_rel_s"]) // 0.5)] = float(r["t_rel_s"])
    for r in timeline_rows(rows):
        t_last = by_t.get(int(r["t"] // 0.5), r["t"])
        i = bisect.bisect_left(cmd_t, t_last)
        cands = [k for k in (i - 1, i) if 0 <= k < len(cmd_t)]
        gv = None
        if cands:
            k = min(cands, key=lambda q: abs(cmd_t[q] - t_last))
            gv = series.cmd_out[k][1] if abs(cmd_t[k] - t_last) < 0.3 else None
        lines.append(f"| {r['t']:.1f} | {r['state']} | {r['tid']} | {r['n']} | {fmt(r['d'])} | {fmt(r['bf'], 1)} | {fmt(r['rv'], 3)} | "
                     f"{fmt(r['rw'], 3)} | {fmt(r['sv'], 3)} | {fmt(r['sw'], 3)} | {fmt(gv, 3)} | {fmt(r['ov'], 3)} | {fmt(r['ow'], 3)} | "
                     f"{fmt(r['yaw'], 1)} | {r['act']} | {fmt(r['near'])} | {r['ev']} |")
    Path(out_path).write_text("\n".join(lines) + "\n")
    return {"attempts": len(atts), "target_median": tgt[len(tgt) // 2]}


def stall_causes(rows: Sequence[dict], t0: float, t1: float, v_eps: float = 0.01) -> dict:
    """車幾乎沒動（odom<v_eps）的時間：要求速度 >0.02 ＝箱子在走廊被守門壓住；否則＝人太近、跟隨程式沒要前進；非跟隨狀態另計。"""
    out: Counter = Counter()
    prev = None
    for r in rows:
        t = float(r["t_rel_s"])
        if t < t0 or t > t1:
            prev = None if t < t0 else prev
            continue
        if prev is not None:
            dt = t - prev
            ov = _f(r.get("c_odom_linear"))
            req = _f(r.get("c_req_linear")) or 0.0
            if ov is not None and abs(ov) < v_eps:
                if r["state"] not in ("FOLLOWING", "WAITING"):
                    out["非跟隨狀態（LOST 等）"] += dt
                elif req > 0.02:
                    out["要求前進但車不動（守門壓速）"] += dt
                else:
                    out["人太近，跟隨程式沒要前進"] += dt
            else:
                out["車在動"] += dt
        prev = t
    return {k: round(v, 2) for k, v in out.items()}


def lost_table(rows: Sequence[dict]) -> list[dict]:
    out = []
    lost_t = None
    for i, r in enumerate(rows):
        tr = r["transition"]
        if "->LOST" in tr:
            lost_t = float(r["t_rel_s"])
            out.append({"t": lost_t, "reason": tr.split(":")[-1], "d": _f(r["distance_m"]), "b": _f(r["bearing_follow_deg"]),
                        "score": _f(r["reid_score"]), "regain_s": None})
        elif "LOST->" in tr and out:
            out[-1]["regain_s"] = round(float(r["t_rel_s"]) - lost_t, 2)
            out[-1]["end"] = tr.split(":")[-1]
            out[-1]["regain_id"] = r["target_id"]
    return out


# ------------------------------------------------------------------ 圖（純座標，不含影像）
COL_CAR, COL_PERSON, COL_CRUMB = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE, STATIC, BOX = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb", "#9a9992", "#6d4a2a"
GUARD_BG = {"slow": "#fde9c4", "stop": "#f8c9c4", "scan_stale": "#e0e0e0"}
STATE_BG = {"IDLE": "#ecebe6", "ENROLLING": "#cde2fb", "FOLLOWING": "#d3f0e4", "WAITING": "#fbe6a9", "LOST": "#f8c9c4"}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    for name in ("Noto Sans CJK TC", "Noto Sans CJK JP"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 15, "axes.titlesize": 19, "axes.labelsize": 16,
                         "legend.fontsize": 13, "xtick.labelsize": 14, "ytick.labelsize": 14})
    return plt


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _car_outline(ax, pose, corridor=True, label_t=None):
    from matplotlib.patches import Polygon
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    tf = lambda a, b: (x + c * a - s * b, y + s * a + c * b)  # noqa: E731
    ax.add_patch(Polygon([tf(FP_FRONT, FP_HALF), tf(FP_FRONT, -FP_HALF), tf(-FP_REAR, -FP_HALF), tf(-FP_REAR, FP_HALF)],
                         closed=True, fill=True, fc=COL_CAR, alpha=0.25, ec=COL_CAR, lw=1.6, zorder=4))
    if corridor:
        hw, L = FP_HALF + MARGIN, 0.8
        ax.add_patch(Polygon([tf(FP_FRONT, hw), tf(FP_FRONT + L, hw), tf(FP_FRONT + L, -hw), tf(FP_FRONT, -hw)],
                             closed=True, fill=False, ec=COL_CAR, lw=1.2, ls="--", zorder=4))
    if label_t:
        text, off = label_t
        ax.annotate(text, tf(0.0, 0.0), xytext=off, textcoords="offset points", fontsize=14, color=INK, ha="center",
                    va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.0), zorder=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec=GRID))


def fig_topview(rows, series, out, title, box, static_win, key_times, frames=None, xlim=None, ylim=None, notes=()):
    """俯視圖。box＝(xmin,ymin,xmax,ymax) 光達推得的紙箱；key_times＝要畫車體與走廊的時刻。"""
    from matplotlib.patches import Rectangle
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    tend = float(rows[-1]["t_rel_s"])
    occ = occupancy(series, *static_win, stride=2)
    sx, sy = [], []
    for (i, j), n in occ["hits"].items():
        if n / occ["used"] >= 0.25:
            sx.append((i + 0.5) * occ["cell"])
            sy.append((j + 0.5) * occ["cell"])
    ax.scatter(sx, sy, s=14, color=STATIC, marker="s", linewidths=0, label="光達靜態點", zorder=1)
    ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fc=BOX, alpha=0.75, ec=INK, lw=1.2, zorder=3, label="紙箱（光達）"))
    poses = [o for o in series.odom if 0 <= o[0] <= tend]
    ax.plot([o[1] for o in poses], [o[2] for o in poses], color=COL_CAR, lw=3, label="車子軌跡", zorder=3)
    pw = person_world(rows)
    fol = [q for q in pw if q["state"] in ("FOLLOWING", "WAITING")]
    ax.scatter([q["x"] for q in fol], [q["y"] for q in fol], s=9, color=COL_PERSON, label="A 的路徑（跟隨中）", zorder=2)
    lost = [q for q in pw if q["state"] == "LOST" and q["visible"]]
    if lost:
        ax.scatter([q["x"] for q in lost], [q["y"] for q in lost], s=26, facecolors="none", edgecolors=COL_PERSON, lw=1.0,
                   label="A 的路徑（LOST 中）", zorder=2)
    if frames is not None:
        crumbs = set()
        for f in frames:
            crumbs.update(f.trail)
        if crumbs:
            ax.scatter([c[0] for c in crumbs], [c[1] for c in crumbs], s=70, marker="o", color=COL_CRUMB, ec=SURFACE, lw=1, label="路徑點", zorder=5)
    # 每 10 s 朝向箭頭與時間
    next_t = 0.0
    last_xy = None
    for o in poses:
        if o[0] >= next_t:
            next_t += 10.0
            if last_xy is not None and math.hypot(o[1] - last_xy[0], o[2] - last_xy[1]) < 0.25:
                continue
            last_xy = (o[1], o[2])
            ax.annotate("", xy=(o[1] + 0.22 * math.cos(o[3]), o[2] + 0.22 * math.sin(o[3])), xytext=(o[1], o[2]),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6), zorder=6)
            ax.annotate(f"{o[0]:.0f}s", (o[1], o[2]), xytext=(4, 8), textcoords="offset points", fontsize=12, color=MUTED, zorder=6)
    for t, lab, off in key_times:
        p = series.pose_at(t)
        _car_outline(ax, p[1:4], label_t=(lab, off))
    end = poses[-1]
    ax.plot([end[1]], [end[2]], marker="X", ms=15, color=COL_CAR, mec=SURFACE, mew=1.4, ls="none", label="車子停下的位置", zorder=7)
    for t_note in notes:
        q = min(pw, key=lambda v: abs(v["t"] - t_note[0]))
        ax.annotate(t_note[1], (q["x"], q["y"]), xytext=t_note[2], textcoords="offset points", fontsize=13, color=INK, ha="center",
                    arrowprops=dict(arrowstyle="-|>", color=COL_PERSON, lw=1.2), zorder=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec=GRID))
    ax.set_aspect("equal")
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("里程計 x (m)")
    ax.set_ylabel("里程計 y (m)")
    ax.set_title(title, color=INK, pad=12)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, labelcolor=MUTED, markerscale=1.3)
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def fig_timeseries(rows, series, out, title, tmin=0.0):
    plt = _mpl()
    fig, axes = plt.subplots(3, 1, figsize=(14, 8.2), sharex=True, gridspec_kw={"height_ratios": [0.55, 3, 3]})
    fig.patch.set_facecolor(SURFACE)
    tend = float(rows[-1]["t_rel_s"])
    # 上方色帶：狀態機、守門
    strip = axes[0]
    strip.set_facecolor(SURFACE)
    stsegs = segments([(float(r["t_rel_s"]), r["state"]) for r in rows if float(r["t_rel_s"]) >= tmin], tend)
    for g in stsegs:
        strip.barh(1, g["t1"] - g["t0"], left=g["t0"], height=0.8, color=STATE_BG[g["label"]], lw=0)
    gsegs = segments([(t, s["action"]) for t, s in series.status if tmin <= t <= tend], tend)
    for g in gsegs:
        strip.barh(0, g["t1"] - g["t0"], left=g["t0"], height=0.8, color=GUARD_BG.get(g["label"], "#f4f3ee"), lw=0)
    strip.set_yticks([0, 1])
    strip.set_yticklabels(["守門", "狀態機"], color=MUTED)
    strip.tick_params(axis="x", length=0)
    for sp in strip.spines.values():
        sp.set_visible(False)
    ax1, ax2 = axes[1], axes[2]
    for ax in (ax1, ax2):
        _style(ax)
        for g in gsegs:
            if g["label"] in GUARD_BG:
                ax.axvspan(g["t0"], g["t1"], color=GUARD_BG[g["label"]], alpha=0.6, lw=0, zorder=0)
        for g in stsegs:
            if g["label"] == "LOST":
                ax.axvspan(g["t0"], g["t1"], facecolor="none", edgecolor="#c0504d", hatch="///", alpha=0.45, lw=0, zorder=0)
    d = [(float(r["t_rel_s"]), _f(r["distance_m"])) for r in rows if float(r["t_rel_s"]) >= tmin]
    ax1.plot([a for a, b in d], [b for a, b in d], color=COL_PERSON, lw=2, label="人的距離（相機）")
    ax1.plot([t for t, s in series.status if tmin <= t <= tend], [s["nearest_front_m"] for t, s in series.status if tmin <= t <= tend],
             color=COL_CAR, lw=2, label="前方走廊最近距離（光達）")
    ax1.axhline(0.30, color=MUTED, lw=1.2, ls="--")
    ax1.text(tend, 0.33, "停 0.30 m", ha="right", color=MUTED, fontsize=13)
    ax1.axhline(1.2, color=MUTED, lw=1.2, ls=":")
    ax1.text(tend, 1.23, "目標 1.2 m", ha="right", color=MUTED, fontsize=13)
    ax1.set_ylim(0, 4.0)
    ax1.set_ylabel("距離 (m)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9, edgecolor=GRID, labelcolor=MUTED)
    ax2.plot([c[0] for c in series.cmd_in if tmin <= c[0] <= tend], [c[1] for c in series.cmd_in if tmin <= c[0] <= tend],
             color=COL_PERSON, lw=1.8, label="要求（/follow/cmd_vel）")
    ax2.plot([c[0] for c in series.cmd_out if tmin <= c[0] <= tend], [c[1] for c in series.cmd_out if tmin <= c[0] <= tend],
             color=COL_CAR, lw=1.8, label="送出（/cmd_vel，守門後）")
    od = [o for o in series.odom if tmin <= o[0] <= tend]
    win = 10          # 里程計量化成兩階（約 0.125／0.185），畫 0.5 s 移動平均才看得出實際速度
    smooth = [sum(q[4] for q in od[max(0, i - win + 1):i + 1]) / len(od[max(0, i - win + 1):i + 1]) for i in range(len(od))]
    ax2.plot([o[0] for o in od], smooth, color=COL_CRUMB, lw=2.2, label="odom 實際（0.5 s 平均）")
    ax2.set_ylim(-0.01, 0.24)
    ax2.set_ylabel("線速度 (m/s)")
    ax2.set_xlabel("場內時間 t (s)；黃底＝守門減速、紅底＝守門停止、斜線＝LOST")
    ax2.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.9, edgecolor=GRID, labelcolor=MUTED)
    ax2.set_xlim(tmin, tend)
    # 狀態圖例
    from matplotlib.patches import Patch
    handles = [Patch(color=STATE_BG[k], label=k) for k in STATE_BG] + [Patch(color=GUARD_BG["slow"], label="守門 slow"), Patch(color=GUARD_BG["stop"], label="守門 stop")]
    strip.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=7, frameon=False, labelcolor=MUTED, fontsize=12)
    fig.suptitle(title, color=INK, fontsize=19, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def cmd_attempts(args) -> int:
    for rd in args.run_dirs:
        rows = joined(load_run(rd))
        print(f"== {Path(rd).name}")
        for a in enroll_attempts(rows):
            print(json.dumps({k: v for k, v in a.items() if k not in ("samples", "n2plus", "frames")}, ensure_ascii=False))
            print("   samples:", " ".join(a["samples"]))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("attempts")
    p.add_argument("run_dirs", nargs="+")
    p.set_defaults(fn=cmd_attempts)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
