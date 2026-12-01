"""單場沿路徑跟實車紀錄的檢視工具（只讀紀錄，不連 ROS、不開相機）。子指令：

    timeline  每 0.5 秒一列的時間軸（markdown），含對齊資訊
    odomsign  用 req_angular／odom_angular／odom_yaw／odom_x,y 驗證 odom 正負號與單位
    flow      camera.mp4 背景水平位移（避開人框）與 odom 角速度比對：左轉時背景應往畫面右移
    transform 人的世界座標路徑長度：比對正確轉換與「yaw 反號」「odom 時間差」等假設
    frames    依時間點擷取畫面，疊加追蹤框與數值（⚠️ 有真人，輸出只能放在指定的分析資料夾）
    speed     前進速度逐層拆解
    bag       讀 ros2 bag 的 .db3（只讀，可處理檔尾截斷、表頭壞掉、sqlite 打不開的情況）
    lidar     用 /scan 獨立驗證人的距離與方位，並由多幀累積找靜態物（例如紙箱）
    hooksim   把人實際走過的路徑放進 obstacle_sim 閉迴路，比較 direct 與不同參數

輸入檔一律唯讀。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from follow.geometry import RobotPose, body_to_world  # noqa: E402
from tools.analysis.breadcrumb_replay import _f, load_run  # noqa: E402
from tools.analysis.csv_nul import open_csv_text  # noqa: E402

VIDEO_SCALE = 0.5            # camera_frames.csv 的框是 1280×720，camera.mp4 是 640×360
GUARD_STOP_M, GUARD_SLOW_M = 0.30, 0.80     # tools/robot/cmd_vel_guard.py 的 OBSTACLE_STOP_M／SLOW_M


def _fmt(v, nd=2, width=0) -> str:
    return "" if v is None else f"{v:{width}.{nd}f}"


def joined(run: dict) -> list[dict]:
    """per_frame 的每一列併上同一幀的 cmd_log。"""
    out = []
    for r in run["per_frame"]:
        c = run["cmd_by_frame"].get(int(r["frame_number"]), {})
        out.append({**r, **{f"c_{k}": v for k, v in c.items()}})
    return out


# ------------------------------------------------------------------ timeline
def timeline_rows(rows: Sequence[dict], step_s: float = 0.5) -> list[dict]:
    out, i, n = [], 0, len(rows)
    t_end = float(rows[-1]["t_rel_s"])
    k = 0
    while k * step_s <= t_end:
        t0, t1 = k * step_s, (k + 1) * step_s
        k += 1
        bucket = []
        while i < n and float(rows[i]["t_rel_s"]) < t1:
            bucket.append(rows[i])
            i += 1
        if not bucket:
            continue
        last = bucket[-1]
        events = [f"{float(r['t_rel_s']):.2f} {e}" for r in bucket for e in r["events"].split(" | ")
                  if e and not e.startswith(("ENROLL_SAMPLE", "verify 0.", "verify 1."))]
        out.append({"t": t0, "state": last["state"], "tid": last["target_id"], "n": last["n_persons"],
                    "d": _f(last["distance_m"]), "ba": _f(last["bearing_atan_deg"]),
                    "bf": _f(last["bearing_follow_deg"]), "rv": _f(last.get("c_req_linear")),
                    "rw": _f(last.get("c_req_angular")), "sv": _f(last.get("c_sent_linear")),
                    "sw": _f(last.get("c_sent_angular")), "ov": _f(last.get("c_odom_linear")),
                    "ow": _f(last.get("c_odom_angular")),
                    "yaw": None if _f(last.get("c_odom_yaw")) is None else math.degrees(float(last["c_odom_yaw"])),
                    "act": last.get("c_guard_action", ""), "near": _f(last.get("c_guard_nearest_front_m")),
                    "ev": "；".join(events)})
    return out


def alignment_report(run_dir: Path, rows: Sequence[dict]) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(run_dir / "camera.mp4"))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    cam = list(csv.DictReader(open_csv_text(run_dir / "camera_frames.csv")))
    by_frame = {int(r["frame_number"]): r for r in rows}
    t_diffs = [abs(float(c["t_rel_s"]) - float(by_frame[int(c["frame_number"])]["t_rel_s"]))
               for c in cam if int(c["frame_number"]) in by_frame]
    missing = sum(int(c["frame_number"]) not in by_frame for c in cam)
    gaps = [float(b["t_rel_s"]) - float(a["t_rel_s"]) for a, b in zip(cam, cam[1:])]
    offs = sorted(float(r["c_t_mono"]) - float(r["t_rel_s"]) for r in rows if r.get("c_t_mono"))
    return {"video_frames": n_video, "video_nominal_fps": fps, "index_rows": len(cam),
            "index_frames_missing_in_per_frame": missing, "t_rel_max_diff_s": max(t_diffs),
            "index_gap_median_s": sorted(gaps)[len(gaps) // 2], "index_gap_max_s": max(gaps),
            "t_mono_minus_t_rel_p01_s": offs[len(offs) // 100], "t_mono_minus_t_rel_p50_s": offs[len(offs) // 2],
            "t_mono_minus_t_rel_p99_s": offs[99 * len(offs) // 100]}


def cmd_timeline(args) -> int:
    run_dir = Path(args.run_dir)
    run = load_run(run_dir)
    rows = joined(run)
    mc = run["meta"]["config"]
    v = [float(r["distance_m"]) - float(r["linear_x"]) / 0.8 for r in rows
         if r["state"] == "FOLLOWING" and r["distance_m"] and 0.01 < float(r["linear_x"]) < 0.14]
    al = alignment_report(run_dir, rows)
    states = Counter(r["state"] for r in rows)
    lines = [f"# 時間軸：{run_dir.name}", "",
             "## 設定（meta.json）", "",
             f"- control_mode={mc['control_mode']}、breadcrumb_strict={mc['breadcrumb_strict']}、"
             f"lookahead_m={mc['lookahead_m']}、max_linear={mc['max_linear_ms']}、max_angular={mc['max_angular_rads']}",
             f"- 外參：pitch={mc['camera_pitch_deg']}、height={mc['camera_height_m']}、forward={mc['camera_forward_m']}、"
             f"lateral={mc['camera_lateral_m']}、yaw={mc['camera_yaw_deg']}",
             f"- 反推 target_dist_m：{len(v)} 列，中位數 {sorted(v)[len(v) // 2]:.3f}" if v else "- 反推 target_dist_m：無資料",
             f"- 幀數：{len(rows)}；狀態幀數 {dict(states)}", "",
             "## 影片對齊", "",
             f"- camera.mp4 {al['video_frames']} 幀（標稱 {al['video_nominal_fps']:.1f} fps，實際不等間隔）；"
             f"camera_frames.csv {al['index_rows']} 列，第 N 列對應影片第 N 幀。",
             f"- 用 frame_number 對到 per_frame：缺 {al['index_frames_missing_in_per_frame']} 幀，"
             f"t_rel_s 最大差 {al['t_rel_max_diff_s']:.4f} s（同一個時間來源）。",
             f"- 影片幀間隔中位 {al['index_gap_median_s']:.3f} s、最大 {al['index_gap_max_s']:.3f} s，"
             "所以任意時間點取最近一幀的誤差約半個間隔。",
             f"- t_mono − t_rel：p1 {al['t_mono_minus_t_rel_p01_s']:.3f}、中位 {al['t_mono_minus_t_rel_p50_s']:.3f}、"
             f"p99 {al['t_mono_minus_t_rel_p99_s']:.3f} s（per_frame 與 cmd_log 不靠時間而靠 frame_number 對齊）。", "",
             "## 每 0.5 秒（取該區間最後一幀）", "",
             "| t(s) | 狀態 | id | 人數 | 距離 | 相機方位° | 車體方位° | 要求v | 要求ω | 送出v | 送出ω | odom v | odom ω | odom yaw° | guard | 前方m | 事件 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for r in timeline_rows(rows):
        lines.append(f"| {r['t']:.1f} | {r['state']} | {r['tid']} | {r['n']} | {_fmt(r['d'])} | {_fmt(r['ba'], 1)} | "
                     f"{_fmt(r['bf'], 1)} | {_fmt(r['rv'], 3)} | {_fmt(r['rw'], 3)} | {_fmt(r['sv'], 3)} | "
                     f"{_fmt(r['sw'], 3)} | {_fmt(r['ov'], 3)} | {_fmt(r['ow'], 3)} | {_fmt(r['yaw'], 1)} | {r['act']} | "
                     f"{_fmt(r['near'])} | {r['ev']} |")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": args.out, "alignment": al}, ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ odom sign
def odom_series(run: dict) -> list[dict]:
    out = []
    for r in run["cmd_rows"]:
        if r["source"] != "main":
            continue
        vals = {k: _f(r[k]) for k in ("t_mono", "req_angular", "sent_angular", "sent_linear", "odom_x", "odom_y",
                                      "odom_yaw", "odom_linear", "odom_angular")}
        if None not in (vals["t_mono"], vals["odom_yaw"], vals["odom_angular"]):
            out.append(vals)
    return out


def odom_sign_report(series: Sequence[dict], lag_s: float = 0.25, min_cmd: float = 0.1) -> dict:
    """指令 lag_s 秒後的 odom：正負號一致率、增益；yaw 差分 vs odom_angular；位移方向 vs yaw。"""
    res: dict = {}
    ts = [s["t_mono"] for s in series]

    def at(t):
        import bisect
        return series[min(len(series) - 1, bisect.bisect_left(ts, t))]

    for name, cond in (("left_cmd", lambda w: w >= min_cmd), ("right_cmd", lambda w: w <= -min_cmd)):
        ratios, agree, n = [], 0, 0
        for s in series:
            w = s["sent_angular"]
            if w is None or not cond(w):
                continue
            o = at(s["t_mono"] + lag_s)
            n += 1
            agree += o["odom_angular"] * w > 0
            ratios.append(o["odom_angular"] / w)
        ratios.sort()
        res[name] = {"n": n, "same_sign": agree, "median_gain": ratios[len(ratios) // 2] if ratios else None}
    # yaw 差分 vs twist.angular.z
    pairs = []
    for a, b in zip(series, series[1:]):
        dt = b["t_mono"] - a["t_mono"]
        if dt <= 0:
            continue
        dyaw = math.atan2(math.sin(b["odom_yaw"] - a["odom_yaw"]), math.cos(b["odom_yaw"] - a["odom_yaw"]))
        pairs.append((dyaw, (a["odom_angular"] + b["odom_angular"]) / 2 * dt))
    sum_d = sum(p[0] for p in pairs)
    sum_w = sum(p[1] for p in pairs)
    big = [p for p in pairs if abs(p[0]) > math.radians(0.3)]
    res["yaw_vs_twist"] = {"sum_dyaw_deg": math.degrees(sum_d), "sum_integrated_twist_deg": math.degrees(sum_w),
                           "abs_turn_samples": len(big), "same_sign": sum(p[0] * p[1] > 0 for p in big)}
    # 位移方向：前進時 (dx, dy) 投到車頭方向應為正、投到車左方向應接近 0
    fwd = lat = 0.0
    for a, b in zip(series, series[1:]):
        dx, dy = b["odom_x"] - a["odom_x"], b["odom_y"] - a["odom_y"]
        c, s = math.cos(a["odom_yaw"]), math.sin(a["odom_yaw"])
        fwd += c * dx + s * dy
        lat += -s * dx + c * dy
    res["displacement_in_body"] = {"forward_m": fwd, "lateral_m": lat}
    return res


def cmd_odomsign(args) -> int:
    run = load_run(args.run_dir)
    print(json.dumps(odom_sign_report(odom_series(run)), ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ flow
def parse_persons(text: str) -> list[tuple[int, float, float, float, float]]:
    out = []
    for item in (text or "").replace(";", " ").replace("|", " ").split():
        parts = item.split(":")
        if len(parts) == 5:
            out.append((int(parts[0]), *map(float, parts[1:])))
    return out


def background_dx(prev_gray, gray, boxes, margin: int = 12) -> tuple[Optional[float], int]:
    """避開人框的稀疏光流水平位移中位數（像素，往畫面右為正）。"""
    import cv2
    import numpy as np
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    for _, x1, y1, x2, y2 in boxes:
        a, b = int(x1 * VIDEO_SCALE) - margin, int(x2 * VIDEO_SCALE) + margin
        c, d = int(y1 * VIDEO_SCALE) - margin, int(y2 * VIDEO_SCALE) + margin
        mask[max(0, c):max(0, d), max(0, a):max(0, b)] = 0
    pts = cv2.goodFeaturesToTrack(prev_gray, 200, 0.01, 8, mask=mask)
    if pts is None or len(pts) < 8:
        return None, 0
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(21, 21), maxLevel=3)
    good = st.ravel() == 1
    if good.sum() < 8:
        return None, int(good.sum())
    return float(np.median((nxt - pts)[good][:, 0, 0])), int(good.sum())


def compute_flow(run_dir: Path, run: dict) -> list[dict]:
    import cv2
    cam = list(csv.DictReader(open_csv_text(run_dir / "camera_frames.csv")))
    cap = cv2.VideoCapture(str(run_dir / "camera.mp4"))
    fx_video = run["meta"]["color_intrinsics"]["fx"] * VIDEO_SCALE
    cmd = run["cmd_by_frame"]
    out, prev, prev_c = [], None, None
    for c in cam:
        ok, img = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            boxes = parse_persons(c["persons"]) + parse_persons(prev_c["persons"])
            dx, n = background_dx(prev, gray, boxes)
            dt = float(c["t_rel_s"]) - float(prev_c["t_rel_s"])
            o = _f(cmd.get(int(c["frame_number"]), {}).get("odom_angular"))
            rate = None if dx is None or dt <= 0 else dx / dt / fx_video
            out.append({"t": float(c["t_rel_s"]), "dt": dt, "dx_px": dx, "n_pts": n, "bg_rad_s": rate, "odom_w": o})
        prev, prev_c = gray, c
    cap.release()
    return out


def flow_summary(flow: Sequence[dict], min_w: float = 0.1, min_lag: int = -5, max_lag: int = 5) -> dict:
    import numpy as np
    rows = [f for f in flow if f["bg_rad_s"] is not None and f["odom_w"] is not None]
    bg = np.array([f["bg_rad_s"] for f in rows])
    od = np.array([f["odom_w"] for f in rows])
    best = None
    lags = {}
    for lag in range(min_lag, max_lag + 1):
        a, b = (bg[lag:], od[:len(od) - lag]) if lag >= 0 else (bg[:lag], od[-lag:])
        r = float(np.corrcoef(a, b)[0, 1])
        lags[str(lag)] = round(r, 3)
        if best is None or r > best[1]:
            best = (lag, r)
    left = [(o, b) for o, b in zip(od, bg) if o >= min_w]
    right = [(o, b) for o, b in zip(od, bg) if o <= -min_w]
    ratio = lambda p: float(np.median([b / o for o, b in p])) if p else None  # noqa: E731
    return {"n": len(rows), "corr_by_lag_frames": lags, "best_lag_frames": best[0], "best_corr": best[1],
            "left_turn": {"n": len(left), "bg_right_count": int(sum(b > 0 for _, b in left)), "median_bg_over_odom": ratio(left)},
            "right_turn": {"n": len(right), "bg_left_count": int(sum(b < 0 for _, b in right)), "median_bg_over_odom": ratio(right)}}


def cmd_flow(args) -> int:
    run_dir = Path(args.run_dir)
    run = load_run(run_dir)
    flow = compute_flow(run_dir, run)
    with open(args.out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flow[0]))
        w.writeheader()
        w.writerows(flow)
    print(json.dumps(flow_summary(flow), ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ transform
def person_path_length(rows: Sequence[dict], t0: float, t1: float, yaw_sign: float = 1.0, lag_frames: int = 0,
                       smooth: int = 5) -> dict:
    """把人的 (距離, 車體方位) 用 odom 轉到世界座標後的路徑長度。轉換或時間點錯誤時，車子一轉，人的
    世界座標就會跟著甩，路徑變長；正確的轉換應該最短。先做移動平均以降低深度雜訊。"""
    pts = []
    series = [r for r in rows if r.get("c_odom_yaw") not in ("", None)]
    for i, r in enumerate(series):
        t = float(r["t_rel_s"])
        if not t0 <= t <= t1 or r["distance_m"] == "" or r["bearing_follow_deg"] == "":
            continue
        j = i + lag_frames
        if not 0 <= j < len(series):
            continue
        o = series[j]
        pose = RobotPose(float(o["c_odom_x"]), float(o["c_odom_y"]), yaw_sign * float(o["c_odom_yaw"]), t)
        d, b = float(r["distance_m"]), math.radians(float(r["bearing_follow_deg"]))
        pts.append(body_to_world(pose, d * math.cos(b), d * math.sin(b)))
    sm = []
    for i in range(0, len(pts) - smooth + 1, smooth):
        chunk = pts[i:i + smooth]
        sm.append((sum(p[0] for p in chunk) / smooth, sum(p[1] for p in chunk) / smooth))
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(sm, sm[1:]))
    return {"n": len(pts), "path_m": length}


def cmd_transform(args) -> int:
    rows = joined(load_run(args.run_dir))
    windows = [tuple(map(float, w.split("-"))) for w in args.windows.split(",")]
    out = {}
    for t0, t1 in windows:
        key = f"{t0}-{t1}"
        out[key] = {"correct": person_path_length(rows, t0, t1),
                    "yaw_flipped": person_path_length(rows, t0, t1, yaw_sign=-1.0)}
        for lag in (-6, -3, -1, 1, 3, 6):
            out[key][f"lag_{lag:+d}frames"] = person_path_length(rows, t0, t1, lag_frames=lag)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ frames
def render_overlay(img, cam_row: dict, row: dict):
    """畫框與數值。正在跟的目標用綠色、其他人灰色；數值放在影像下方另加的色帶，不遮畫面。"""
    import cv2
    import numpy as np
    target = row.get("target_id", "")
    h, w = img.shape[:2]
    out = np.zeros((h + 58, w, 3), dtype=np.uint8)
    out[:h] = img
    for pid, x1, y1, x2, y2 in parse_persons(cam_row["persons"]):
        is_target = str(pid) == str(target)
        color = (0, 220, 0) if is_target else (170, 170, 170)
        p1 = (int(x1 * VIDEO_SCALE), int(y1 * VIDEO_SCALE))
        p2 = (int(x2 * VIDEO_SCALE), int(y2 * VIDEO_SCALE))
        cv2.rectangle(out, p1, p2, color, 2 if is_target else 1)
        cv2.putText(out, f"id{pid}", (p1[0] + 2, max(12, p1[1] + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.line(out, (w // 2, 0), (w // 2, 6), (255, 255, 255), 1)
    d, bf = _f(row.get("distance_m")), _f(row.get("bearing_follow_deg"))
    lines = [
        f"t={float(row['t_rel_s']):7.2f} f={row['frame_number']} {row['state']} tid={target or '-'} "
        f"d={'-' if d is None else f'{d:.2f}'} bf={'-' if bf is None else f'{bf:+.1f}'}deg",
        f"req v={float(row['linear_x']):.3f} w={float(row['angular_z']):+.3f}  "
        f"odom v={_fmt(_f(row.get('c_odom_linear')), 3)} w={_fmt(_f(row.get('c_odom_angular')), 3)} "
        f"yaw={_fmt(None if _f(row.get('c_odom_yaw')) is None else math.degrees(float(row['c_odom_yaw'])), 1)}",
        f"guard={row.get('c_guard_action', '')} near={row.get('c_guard_nearest_front_m', '')} "
        f"he={_fmt(None if _f(row.get('heading_error_rad')) is None else math.degrees(float(row['heading_error_rad'])), 1)}deg "
        f"w>0=left bf>0=left",
    ]
    for i, text in enumerate(lines):
        cv2.putText(out, text, (4, h + 16 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def parse_times(spec: str) -> list[float]:
    """'a-b:step,c,d-e:step' → 排序後的時間點。"""
    times: list[float] = []
    for part in spec.split(","):
        if ":" in part:
            rng, step = part.split(":")
            a, b = map(float, rng.split("-"))
            n = int(round((b - a) / float(step)))
            times.extend(a + i * float(step) for i in range(n + 1))
        else:
            times.append(float(part))
    return sorted(set(round(t, 3) for t in times))


def cmd_frames(args, max_frames: int = 300, max_bytes: int = 200 * 1024 * 1024) -> int:
    import bisect
    import cv2
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("*.png"))
    used_bytes = sum(p.stat().st_size for p in existing)
    run = load_run(run_dir)
    by_frame = {int(r["frame_number"]): r for r in joined(run)}
    cam = list(csv.DictReader(open_csv_text(run_dir / "camera_frames.csv")))
    t_index = [float(c["t_rel_s"]) for c in cam]
    wanted = {}
    for t in parse_times(args.times):
        i = bisect.bisect_left(t_index, t)
        candidates = [j for j in (i - 1, i) if 0 <= j < len(cam)]
        j = min(candidates, key=lambda k: abs(t_index[k] - t))
        wanted[j] = t
    new_names = {f"{args.prefix}_t{t_index[j]:07.2f}_f{cam[j]['frame_number']}.png": j for j in wanted}
    fresh = sum(not (out_dir / n).exists() for n in new_names)
    if not args.overwrite:
        new_names = {n: j for n, j in new_names.items() if not (out_dir / n).exists()}
    if len(existing) + fresh > max_frames:
        print(f"超過 {max_frames} 張上限：已有 {len(existing)}，這次新增 {fresh}", file=sys.stderr)
        return 2
    by_index = {j: n for n, j in new_names.items()}
    cap = cv2.VideoCapture(str(run_dir / "camera.mp4"))
    idx, last = 0, max(by_index, default=-1)
    while idx <= last:
        ok, img = cap.read()
        if not ok:
            break
        if idx in by_index:
            row = by_frame[int(cam[idx]["frame_number"])]
            path = out_dir / by_index[idx]
            cv2.imwrite(str(path), render_overlay(img, cam[idx], row))
            used_bytes += path.stat().st_size
            if used_bytes > max_bytes:
                path.unlink()
                print(f"超過 {max_bytes} bytes 上限，停止", file=sys.stderr)
                return 2
        idx += 1
    cap.release()
    total = len(list(out_dir.glob("*.png")))
    print(json.dumps({"new": len(by_index), "total_png": total, "total_mb": round(used_bytes / 1e6, 1),
                      "files": sorted(by_index.values())}, ensure_ascii=False))
    return 0


# ------------------------------------------------------------------ speed
def speed_layers(rows: Sequence[dict], target_dist: float, max_linear: float, kp: float = 0.8) -> dict:
    """FOLLOWING 幀的逐層拆解；guard 依公式用 guard_nearest_front_m 估算（status 是 ω=0 的走廊）。"""
    rec = []
    for r in rows:
        d = _f(r["distance_m"])
        if r["state"] != "FOLLOWING" or d is None:
            continue
        raw = max(0.0, kp * (d - target_dist))
        capped = min(raw, max_linear)
        lx = float(r["linear_x"])
        sent = _f(r.get("c_sent_linear"))
        sent = lx if sent is None else sent
        near = _f(r.get("c_guard_nearest_front_m"))
        if near is None or near >= GUARD_SLOW_M:
            scale = 1.0
        elif near <= GUARD_STOP_M:
            scale = 0.0
        else:
            scale = (near - GUARD_STOP_M) / (GUARD_SLOW_M - GUARD_STOP_M)
        rec.append(dict(raw=raw, capped=capped, rate=lx, sent=sent, scale=scale, guard=sent * scale,
                        odom=_f(r.get("c_odom_linear")), gated=r.get("c_odom_gated") == "1"))
    n = len(rec)
    if not n:
        return {"n": 0}
    mean = lambda key: sum((x[key] or 0.0) for x in rec) / n  # noqa: E731
    reason = Counter()
    for x in rec:
        if x["gated"]:
            reason["odom 閘門"] += 1
        elif x["raw"] <= 0.01:
            reason["人已在目標距離內（raw≤0.01）"] += 1
        elif x["scale"] < 0.99:
            reason["守門程式減速"] += 1
        elif x["raw"] >= max_linear:
            reason["--max-linear 上限"] += 1
        elif x["rate"] + 0.005 < x["capped"]:
            reason["加速度限制"] += 1
        else:
            reason["距離 P 控制（未飽和）"] += 1
    return {"n": n,
            "mean_raw": mean("raw"), "mean_capped": mean("capped"), "mean_after_rate": mean("rate"),
            "mean_sent": mean("sent"), "mean_guard_est": mean("guard"), "mean_odom": mean("odom"),
            "binding_layer_pct": {k: round(100.0 * v / n, 1) for k, v in reason.most_common()},
            "guard_scaled_frames_pct": round(100.0 * sum(x["scale"] < 0.99 for x in rec) / n, 1)}


def cmd_speed(args) -> int:
    run = load_run(args.run_dir)
    print(json.dumps(speed_layers(joined(run), args.target_dist, args.max_linear), ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ bag salvage
def _varint(b: bytes, i: int) -> tuple[int, int]:
    v = 0
    for k in range(8):
        c = b[i + k]
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, i + k + 1
    return (v << 8) | b[i + 8], i + 9


def _decode_record(payload: bytes):
    hdr_len, i = _varint(payload, 0)
    types = []
    while i < hdr_len:
        t, i = _varint(payload, i)
        types.append(t)
    pos, vals = hdr_len, []
    for t in types:
        if t == 0:
            vals.append(None)
        elif 1 <= t <= 6:
            n = {1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 8}[t]
            vals.append(int.from_bytes(payload[pos:pos + n], "big", signed=True))
            pos += n
        elif t == 7:
            vals.append(struct.unpack(">d", payload[pos:pos + 8])[0])
            pos += 8
        elif t in (8, 9):
            vals.append(int(t == 9))
        elif t >= 12:
            n = (t - 12) // 2
            raw = payload[pos:pos + n]
            vals.append(raw if t % 2 == 0 else raw.decode("utf-8", "replace"))
            pos += n
        else:
            raise ValueError("bad serial type")
    return vals


def iter_sqlite_leaf_records(data: bytes) -> Iterable[tuple[int, list]]:
    """不靠 sqlite 引擎，直接掃表格葉頁，略過溢位頁（payload 大於頁面的那些列會被跳過）。"""
    page_size = struct.unpack(">H", data[16:18])[0]
    usable = page_size - data[20]
    max_local = usable - 35
    for p in range(len(data) // page_size):
        base = p * page_size
        hdr = base + (100 if p == 0 else 0)
        if data[hdr] != 0x0D:
            continue
        n_cells = struct.unpack(">H", data[hdr + 3:hdr + 5])[0]
        for c in range(n_cells):
            ptr = struct.unpack(">H", data[hdr + 8 + 2 * c:hdr + 10 + 2 * c])[0]
            try:
                size, i = _varint(data, base + ptr)
                rowid, i = _varint(data, i)
                if size > max_local:
                    continue
                yield rowid, _decode_record(data[i:i + size])
            except (ValueError, IndexError, struct.error):
                continue


def twist_from_cdr(blob: bytes) -> tuple[float, float]:
    vals = struct.unpack("<6d", blob[4:52])
    return vals[0], vals[5]


def salvage_bag(path) -> dict:
    data = Path(path).read_bytes()
    # rosbag2 sqlite3：topics(id, name, type, serialization_format, qos…)、messages(id, topic_id, timestamp, data)；
    # INTEGER PRIMARY KEY 在記錄裡存成 NULL，值在 rowid
    topics, msgs = {}, []
    for rowid, rec in iter_sqlite_leaf_records(data):
        if len(rec) >= 4 and isinstance(rec[1], str) and rec[1].startswith("/"):
            topics[rowid] = rec[1]
        elif len(rec) == 4 and isinstance(rec[1], int) and isinstance(rec[2], int) and isinstance(rec[3], bytes):
            msgs.append((rec[2], rec[1], rec[3]))
    msgs.sort(key=lambda m: m[0])
    return {"topics": topics, "messages": msgs}


def cmd_bag(args) -> int:
    bag = salvage_bag(args.bag)
    counts = Counter(bag["topics"].get(m[1], str(m[1])) for m in bag["messages"])
    summary = {"topics": bag["topics"], "counts": dict(counts)}
    if bag["messages"]:
        summary["t0"], summary["t1"] = bag["messages"][0][0] / 1e9, bag["messages"][-1][0] / 1e9
    if args.out_csv:
        with open(args.out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_epoch", "topic", "linear_x", "angular_z", "text"])
            for ts, tid, blob in bag["messages"]:
                name = bag["topics"].get(tid, "")
                if name in ("/cmd_vel", "/follow/cmd_vel") and len(blob) >= 52:
                    lx, az = twist_from_cdr(blob)
                    w.writerow([f"{ts / 1e9:.4f}", name, f"{lx:.5f}", f"{az:.5f}", ""])
                elif name == "/cmd_vel_guard/status":
                    w.writerow([f"{ts / 1e9:.4f}", name, "", "", blob[8:].rstrip(b"\0").decode("utf-8", "replace")])
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ lidar
def scan_from_cdr(blob: bytes) -> tuple[float, float, list[float]]:
    """sensor_msgs/LaserScan CDR → (angle_min, angle_increment, ranges)。"""
    off = 4 + 8                         # CDR 表頭、stamp
    n = struct.unpack_from("<I", blob, off)[0]
    off += 4 + n
    off = 4 + (((off - 4) + 3) & ~3)    # 對齊是相對 payload 起點
    a_min, _a_max, a_inc = struct.unpack_from("<3f", blob, off)
    off += 7 * 4
    count = struct.unpack_from("<I", blob, off)[0]
    off += 4
    return a_min, a_inc, list(struct.unpack_from(f"<{count}f", blob, off))


def scan_body_points(blob: bytes, lidar_x: float = -0.025) -> list[tuple[float, float]]:
    a_min, a_inc, ranges = scan_from_cdr(blob)
    pts = []
    for i, r in enumerate(ranges):
        if math.isfinite(r) and 0.1 < r < 8.0:
            a = a_min + i * a_inc
            pts.append((r * math.cos(a) + lidar_x, r * math.sin(a)))
    return pts


def lidar_person_check(frames, scans, radius: float = 0.35) -> list[dict]:
    """每個 FOLLOWING 幀：預測的人位置附近找光達點群，比較距離與方位。frames 依時間排序。"""
    import bisect
    times = [s[0] for s in scans]
    out = []
    for f in frames:
        if f["d"] is None or f["bf"] is None:
            continue
        i = bisect.bisect_left(times, f["t"])
        cands = [k for k in (i - 1, i) if 0 <= k < len(scans)]
        if not cands:
            continue
        k = min(cands, key=lambda q: abs(times[q] - f["t"]))
        if abs(times[k] - f["t"]) > 0.15:
            continue
        b = math.radians(f["bf"])
        px, py = f["d"] * math.cos(b), f["d"] * math.sin(b)
        near = [p for p in scans[k][1] if math.hypot(p[0] - px, p[1] - py) < radius]
        if len(near) < 3:
            out.append({"t": f["t"], "bf": f["bf"], "d": f["d"], "n": len(near), "lidar_bearing": None, "lidar_range": None})
            continue
        cx = sum(p[0] for p in near) / len(near)
        cy = sum(p[1] for p in near) / len(near)
        out.append({"t": f["t"], "bf": f["bf"], "d": f["d"], "n": len(near),
                    "lidar_bearing": math.degrees(math.atan2(cy, cx)), "lidar_range": math.hypot(cx, cy)})
    return out


def static_map(poses, scans, t0: float, t1: float, cell: float = 0.05, min_frac: float = 0.5) -> list[tuple[float, float, float]]:
    """世界座標格點：在 t0–t1 間被掃到比例高的格子＝靜態物（人會走動，比例低）。"""
    import bisect
    times = [p[0] for p in poses]
    hits, used = Counter(), 0
    for t, pts in scans:
        if not t0 <= t <= t1:
            continue
        i = min(len(poses) - 1, bisect.bisect_left(times, t))
        _, x, y, yaw = poses[i]
        c, s = math.cos(yaw), math.sin(yaw)
        used += 1
        cells = {(int(math.floor((x + c * a - s * b) / cell)), int(math.floor((y + s * a + c * b) / cell))) for a, b in pts}
        hits.update(cells)
    return [((i + 0.5) * cell, (j + 0.5) * cell, n / used) for (i, j), n in hits.items() if n / used >= min_frac]


def cmd_lidar(args) -> int:
    run = load_run(args.run_dir)
    bag = salvage_bag(args.bag)
    rid = next(k for k, v in bag["topics"].items() if v == "/scan")
    rows = joined(run)
    scans = []
    for ts, tid, blob in bag["messages"]:
        if tid == rid:
            t = ts / 1e9 - args.epoch_offset
            if -1.0 <= t <= float(rows[-1]["t_rel_s"]) + 1.0:
                scans.append((t, scan_body_points(blob)))
    frames = [{"t": float(r["t_rel_s"]), "d": _f(r["distance_m"]), "bf": _f(r["bearing_follow_deg"]), "state": r["state"]}
              for r in rows]
    res = {"scans_in_run": len(scans)}
    for name, t0, t1 in (("following", 105.5, 134.6), ("enroll_far", 0.0, 97.0)):
        chk = lidar_person_check([f for f in frames if t0 <= f["t"] <= t1 and f["state"] in ("FOLLOWING", "ENROLLING", "LOST")], scans)
        ok = [c for c in chk if c["lidar_bearing"] is not None]
        bins = {}
        for lo, hi in ((-45, -20), (-20, -5), (-5, 5), (5, 25)):
            sel = [c for c in ok if lo <= c["bf"] < hi]
            if sel:
                eb = sorted(c["bf"] - c["lidar_bearing"] for c in sel)
                er = sorted(c["d"] - c["lidar_range"] for c in sel)
                bins[f"{lo}..{hi}"] = {"n": len(sel), "bearing_err_median_deg": round(eb[len(eb) // 2], 2),
                                       "range_err_median_m": round(er[len(er) // 2], 3)}
        res[name] = {"frames": len(chk), "matched": len(ok), "bins": bins}
        if name == "enroll_far":
            with open(args.out_csv, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["t", "bf", "d", "n", "lidar_bearing", "lidar_range"])
                w.writeheader()
                w.writerows(chk)
    poses = [(float(r["t_rel_s"]), float(r["c_odom_x"]), float(r["c_odom_y"]), float(r["c_odom_yaw"]))
             for r in rows if r.get("c_odom_x") not in ("", None)]
    grid = static_map(poses, scans, args.map_t0, args.map_t1)
    with open(args.map_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["wx", "wy", "frac"])
        w.writerows(grid)
    res["static_cells"] = len(grid)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ hooksim
def measured_path(frames, t0: float, t1: float, spacing: float = 0.1) -> list[tuple[float, float]]:
    """把重播得到的人世界座標取成折線，並轉到「車在原點、朝 +x」的模擬座標。"""
    pts = [f for f in frames if t0 <= f.t <= t1 and f.person_world]
    if not pts:
        return []
    start = pts[0].pose
    c, s = math.cos(-start.yaw), math.sin(-start.yaw)
    out: list[tuple[float, float]] = []
    for f in pts:
        dx, dy = f.person_world[0] - start.x, f.person_world[1] - start.y
        q = (c * dx - s * dy, s * dx + c * dy)
        if not out or math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) >= spacing:
            out.append(q)
    return out


def _hook_metrics(trace, traj, latency: float, half_fov: float) -> dict:
    """閉迴路結果：反向轉的時間、最大方位、看不到人的時間。"""
    opposite = big = following = unseen = 0
    peak = 0.0
    dt = trace[1][0] - trace[0][0] if len(trace) > 1 else 0.0
    for t, x, y, yaw, state, lin, ang, visible, _occ, _act in trace:
        if t < 0:
            continue
        hx, hy = traj(max(t - latency, 0.0))
        dx, dy = hx - x, hy - y
        b = math.degrees(math.atan2(-math.sin(yaw) * dx + math.cos(yaw) * dy, math.cos(yaw) * dx + math.sin(yaw) * dy))
        if state == "FOLLOWING":
            following += 1
            peak = max(peak, abs(b))
            if abs(ang) >= 0.02 and ang * b < 0:
                opposite += 1
                if abs(ang) > 0.3:
                    big += 1
        if not visible:
            unseen += 1
    return {"following_s": round(following * dt, 1), "opposite_s": round(opposite * dt, 2),
            "opposite_big_s": round(big * dt, 2), "peak_abs_bearing_deg": round(peak, 1), "unseen_s": round(unseen * dt, 1)}


def cmd_hooksim(args) -> int:
    """A 實際走過的路徑放進 obstacle_sim（同一套 FollowPipeline）閉迴路比較。模擬不含 ReID 掉分與深度雜訊。"""
    from tools.analysis import obstacle_sim as sim
    from tools.analysis.breadcrumb_replay import config_from_meta, replay
    run = load_run(args.run_dir)
    frames = replay(run, config_from_meta(run["meta"], args.target_dist))
    path = measured_path(frames, args.t0, args.t1)
    orig = sim.polyline_traj
    results = []
    variants = [("direct", "direct", 1.2, 0.6), ("breadcrumb 現況", "breadcrumb", 1.2, 0.6),
                ("breadcrumb lookahead 1.0", "breadcrumb", 1.2, 1.0), ("breadcrumb lookahead 1.2", "breadcrumb", 1.2, 1.2),
                ("breadcrumb target 1.5", "breadcrumb", 1.5, 0.6), ("breadcrumb target 1.5 lookahead 1.0", "breadcrumb", 1.5, 1.0),
                ("breadcrumb target 1.5 lookahead 1.2", "breadcrumb", 1.5, 1.2)]
    for speed in args.speeds:
        sim.polyline_traj = lambda pts, speed=speed: orig(pts, speed=speed)  # noqa: B023
        traj, _walk, _times = sim.polyline_traj(path)
        scn = sim.Scenario("measured_hook", path, [], max(1, len(path) // 2), "A 實際路徑", occludes=False)
        for name, mode, target, la in variants:
            trace: list = []
            r = sim.simulate(scn, mode, False, trace=trace, camera_offset=(-0.025, -0.11),
                             config_overrides={"max_linear_ms": 0.15, "max_angular_rads": 1.0, "target_dist_m": target,
                                               "lookahead_m": la, "breadcrumb_strict": mode == "breadcrumb"})
            m = _hook_metrics(trace, traj, sim.LATENCY_S, math.degrees(sim.HALF_FOV))
            results.append({"person_speed": speed, "variant": name, "lost_events": r.lost_events,
                            "final_state": r.final_state, "final_distance_m": round(r.final_distance_m, 2), **m})
    sim.polyline_traj = orig
    out = {"path_points": len(path), "path_len_m": round(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])), 2),
           "results": results}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("timeline"); p.add_argument("run_dir"); p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_timeline)
    p = sub.add_parser("odomsign"); p.add_argument("run_dir"); p.set_defaults(fn=cmd_odomsign)
    p = sub.add_parser("flow"); p.add_argument("run_dir"); p.add_argument("--out-csv", required=True)
    p.set_defaults(fn=cmd_flow)
    p = sub.add_parser("transform"); p.add_argument("run_dir"); p.add_argument("--windows", required=True)
    p.set_defaults(fn=cmd_transform)
    p = sub.add_parser("frames"); p.add_argument("run_dir"); p.add_argument("--times", required=True)
    p.add_argument("--out-dir", required=True); p.add_argument("--prefix", default="f")
    p.add_argument("--overwrite", action="store_true", help="同名檔案重畫"); p.set_defaults(fn=cmd_frames)
    p = sub.add_parser("speed"); p.add_argument("run_dir"); p.add_argument("--target-dist", type=float, required=True)
    p.add_argument("--max-linear", type=float, required=True); p.set_defaults(fn=cmd_speed)
    p = sub.add_parser("bag"); p.add_argument("bag"); p.add_argument("--out-csv", default=None); p.set_defaults(fn=cmd_bag)
    p = sub.add_parser("lidar"); p.add_argument("run_dir"); p.add_argument("--bag", required=True)
    p.add_argument("--epoch-offset", type=float, required=True, help="bag epoch 秒 − t_rel 秒")
    p.add_argument("--out-csv", required=True); p.add_argument("--map-csv", required=True)
    p.add_argument("--map-t0", type=float, default=105.0); p.add_argument("--map-t1", type=float, default=135.0)
    p.set_defaults(fn=cmd_lidar)
    p = sub.add_parser("hooksim"); p.add_argument("run_dir"); p.add_argument("--target-dist", type=float, required=True)
    p.add_argument("--t0", type=float, required=True); p.add_argument("--t1", type=float, required=True)
    p.add_argument("--speeds", type=float, nargs="+", default=[0.3, 0.5]); p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_hooksim)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
