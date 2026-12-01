#!/usr/bin/env python3
"""實車一次 run 的驗收摘要：讀 runner 的 per_frame.csv 與 meta.json，逐項印 PASS／FAIL 與數值。

    python3 tools/analysis/car_run_summary.py <run_dir> [--max-linear 0.10 --max-angular 0.5] [--json]
        [--timeline] [--center-window T0 T1]

項目：
  1. 狀態順序（連續重複合併）必須含 IDLE -> ENROLLING -> FOLLOWING
  2. 總幀數、時長、平均處理 fps（資訊；以彩色幀時間計，--live 時即處理速率，錄影回放不是即時）
  3. 建檔結果：ENROLL_DONE／ENROLL_INCOMPLETE／ENROLL_ABORT 事件；至少一次 DONE 或 INCOMPLETE
  4. FOLLOWING 列數、linear_x 與 angular_z 範圍；超過本次上限的列數（全部列都算）必須為 0
     上限來源依序：命令列 --max-linear／--max-angular → meta.json 的 ros2.max_linear／max_angular
     （runner 實際夾限用的值）→ meta.json 的 config.max_linear_ms／max_angular_rads
  5. linear_x < 0（倒退）的列數必須為 0
  6. 不是 FOLLOWING／WAITING、指令卻非零的列數必須為 0
  7. WAITING 而 linear_x 非零的列數必須為 0
  8. 轉向正負號：FOLLOWING 且目標偏離車體中線超過門檻的列，sign(angular_z) == sign(方位角) 的比例
     （REP-103：目標在左、左轉為正）。左右兩組各自統計；任一組少於 10 列標「樣本不足」，不算 PASS。
     有 bearing_follow_deg 的列用它：這是管線算出來的車體座標方位角，已經含相機左右偏移與偏航，
     相機不在中線上時近距離才不會誤判。門檻是影像寬 10% 換算的角度 atan(0.1·寬/fx)。
     **這些列裡 distance_m 空白的不計**（另外回報 skipped_no_distance_rows）：深度被拒時控制器沒有
     觀測值，照設計減速到 0（follow/control.py 的 update()），那不是轉錯方向。
     例如人在約 7 m、深度雜訊太大時，這些列都會被拒絕。
     舊的 per_frame.csv 沒有 bearing_follow_deg 時用下面的像素算法：
     參考線是車體中線在影像上的位置，影像中心 + fx·tan(yaw)，
     yaw 是 meta.json 的 config.camera_yaw_deg（沒有就當 0，此時參考線就是影像中心，
     與加入 yaw 之前完全相同）。鏡頭往左偏 yaw 時，正前方的人出現在影像右邊 fx·tan(yaw)
     的位置，控制器看到的方位角是 0、不該轉；用影像中心當參考線會把它誤算成「在右邊」。
  9. 目標距離範圍（資訊）

像素算法與交叉比對的目標中心：per_frame.csv 沒有 bbox 欄，改用 bearing_atan_deg 反推。runner 寫這一欄的
算式是 -atan((cx - ppx) / fx)，cx 是追蹤器給的目標 bbox 中心（follow/runner.py 的 run()），
所以 cx = ppx - fx * tan(bearing_atan_deg)，fx、ppx 取自 meta.json 的 color_intrinsics。這一欄
只由 bbox 與相機內參決定，不經過控制器：控制器用的是 bearing_follow_deg（外參轉換或
bearing_from_bbox）與 heading_error，正負號錯在控制那一段時這裡會抓到。
有 camera_frames.csv（--save-video）時，另外用其中的原始 bbox 交叉比對反推的 cx。

--timeline：每 1 秒一列（t、該秒最多的狀態、距離／方位角／linear_x／angular_z 中位數、事件），
方位角是 bearing_follow_deg，也就是控制器用的機器人座標方位角（左正）。

--center-window T0 T1：人站在車身中線正前方的時段。取 [T0, T1] 內 FOLLOWING／WAITING 且有方位角的
列，方位角中位數 θ；建議 CAMERA_YAW_DEG = 本次 yaw − θ。推導：機器人方位角 = 相機方位角
+ yaw；中線上的人真正的機器人方位角是 0，所以相機方位角 = −yaw_真，θ = yaw_本次 − yaw_真。

per_frame.csv、camera_frames.csv 含 NUL 位元組（突然斷電）時先移除再解析，stderr 印警告。

第 8 項在 breadcrumb 場次（meta.json 的 control_mode）比對 sign(angular_z) 與 sign(heading_error_rad)：控制器實際追的方向，
也就是路徑點或混合模式選擇後的目標。breadcrumb 本來就不朝人轉，比人的方位沒有意義。direct 場次判定不變。

--bag <ros2 bag 資料夾>：用 /scan 算全程車體矩形到光達點的最小間距，小於 0.10 m 顯示 WARN（不影響 exit code）。
對不上這場的 bag 會回報「對不到」。靠近的也可能是人，不是障礙物，要看列出的時間點。

隱藏問題檢查（項目 D，有 cmd_log.csv 才有前三項；WARN 只顯示，不影響 exit code）：
  A. odom 閘門歸零：總時長與最長一段
  B. 看門狗補送次數（開跑前後的少量補送是正常的，FOLLOWING 中的另外計）
  C. 守門程式 slow、要求前進，但實際速度接近 0 的時間（≥ 3 s 為 WARN，實質上是停了，卻顯示 slow）
  D. ENROLL 中止次數與原因、INCOMPLETE 次數
  E. LOST 次數與原因

exit code：0 全部 PASS；1 有 FAIL；3 沒有 FAIL 但有「樣本不足」；2 讀檔或參數錯誤。
--center-window 時段內沒有可用的列也是 2。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Optional

PASS, FAIL, INFO, INSUFFICIENT = "PASS", "FAIL", "INFO", "樣本不足"
EPS = 1e-6
SIGN_OFFSET_FRAC = 0.10
SIGN_MIN_ROWS = 10
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.analysis.csv_nul import open_csv_text  # noqa: E402

REQUIRED_SEQUENCE = ("IDLE", "ENROLLING", "FOLLOWING")
YAW_KEEP_DEG = 2.0


def _f(r: dict, key: str) -> Optional[float]:
    v = (r.get(key) or "").strip()
    return float(v) if v else None


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def _range(values: list[float]) -> Optional[list[float]]:
    return [min(values), max(values)] if values else None


def _events(r: dict) -> list[str]:
    return [e.strip() for e in (r.get("events") or "").split(" | ") if e.strip()]


def dedup_states(rows: list[dict]) -> list[str]:
    out: list[str] = []
    for r in rows:
        if not out or out[-1] != r["state"]:
            out.append(r["state"])
    return out


def contains_run(seq: list[str], run: tuple[str, ...]) -> bool:
    n = len(run)
    return any(tuple(seq[i:i + n]) == run for i in range(len(seq) - n + 1))


def resolve_limits(meta: dict, cli_linear: Optional[float], cli_angular: Optional[float]) -> dict:
    ros2 = meta.get("ros2") or {}
    cfg = meta.get("config") or {}
    out = {}
    for name, cli, ros_key, cfg_key in (("max_linear", cli_linear, "max_linear", "max_linear_ms"),
                                        ("max_angular", cli_angular, "max_angular", "max_angular_rads")):
        if cli is not None:
            out[name], out[name + "_source"] = cli, "命令列"
        elif ros2.get("enabled") and ros2.get(ros_key) is not None:
            out[name], out[name + "_source"] = float(ros2[ros_key]), f"meta.json ros2.{ros_key}"
        elif cfg.get(cfg_key) is not None:
            out[name], out[name + "_source"] = float(cfg[cfg_key]), f"meta.json config.{cfg_key}"
        else:
            out[name], out[name + "_source"] = None, "無"
    return out


def run_yaw_deg(meta: dict) -> float:
    """本次 run 用的 camera_yaw_deg（meta.json 的 config）；舊的 meta 沒有這個欄位就是 0。"""
    v = (meta.get("config") or {}).get("camera_yaw_deg")
    return float(v) if v is not None else 0.0


def target_cx(r: dict, fx: float, ppx: float) -> Optional[float]:
    b = _f(r, "bearing_atan_deg")
    return None if b is None else ppx - fx * math.tan(math.radians(b))


def load_saved_boxes(path: Path) -> dict[int, dict[str, float]]:
    """camera_frames.csv：frame_number → {track_id: bbox 中心 x}。"""
    out: dict[int, dict[str, float]] = {}
    for r in csv.DictReader(open_csv_text(path)):
        boxes = {}
        for item in (r.get("persons") or "").split(";"):
            parts = item.split(":")
            if len(parts) == 5:
                boxes[parts[0]] = (float(parts[1]) + float(parts[3])) / 2.0
        out[int(r["frame_number"])] = boxes
    return out


def summarize(rows: list[dict], meta: dict, *, max_linear: Optional[float] = None,
              max_angular: Optional[float] = None, saved_boxes: Optional[dict] = None,
              sign_min_rate: float = 0.95) -> dict:
    items: list[dict] = []

    def item(no, name, status, **values):
        items.append({"no": no, "name": name, "status": status, **values})

    # 1 狀態順序
    seq = dedup_states(rows)
    item(1, "狀態順序", PASS if contains_run(seq, REQUIRED_SEQUENCE) else FAIL,
         sequence=seq, required=" -> ".join(REQUIRED_SEQUENCE))

    # 2 幀數、時長、fps
    ts = [float(r["t_rel_s"]) for r in rows]
    duration = (ts[-1] - ts[0]) if len(ts) > 1 else 0.0
    item(2, "幀數與時長", INFO, frames=len(rows), duration_s=round(duration, 3),
         mean_fps=round((len(rows) - 1) / duration, 3) if duration > 0 else None,
         stop_signal=meta.get("stop_signal"), interrupted=meta.get("interrupted"),
         shutdown_errors=meta.get("shutdown_errors"))

    # 3 建檔
    counts = {k: 0 for k in ("ENROLL_DONE", "ENROLL_INCOMPLETE", "ENROLL_ABORT")}
    details = []
    for r in rows:
        for e in _events(r):
            tag = e.split(" ", 1)[0]
            if tag in counts:
                counts[tag] += 1
                details.append(f"{float(r['t_rel_s']):.2f}s {e}")
    item(3, "建檔結果", PASS if counts["ENROLL_DONE"] + counts["ENROLL_INCOMPLETE"] > 0 else FAIL,
         **counts, events=details)

    # 4 FOLLOWING 指令範圍與上限
    lim = resolve_limits(meta, max_linear, max_angular)
    following = [r for r in rows if r["state"] == "FOLLOWING"]
    lin = [float(r["linear_x"]) for r in following]
    ang = [float(r["angular_z"]) for r in following]
    over_lin = (sum(1 for r in rows if abs(float(r["linear_x"])) > lim["max_linear"] + EPS)
                if lim["max_linear"] is not None else None)
    over_ang = (sum(1 for r in rows if abs(float(r["angular_z"])) > lim["max_angular"] + EPS)
                if lim["max_angular"] is not None else None)
    ok4 = over_lin == 0 and over_ang == 0
    item(4, "FOLLOWING 指令與上限", PASS if ok4 else FAIL, following_rows=len(following),
         linear_x_range=_range(lin), angular_z_range=_range(ang),
         over_max_linear_rows=over_lin, over_max_angular_rows=over_ang, **lim)

    # 5 倒退
    back = sum(1 for r in rows if float(r["linear_x"]) < -EPS)
    item(5, "倒退（linear_x < 0）", PASS if back == 0 else FAIL, rows=back)

    # 6 非 FOLLOWING／WAITING 卻有指令
    bad6 = [r for r in rows if r["state"] not in ("FOLLOWING", "WAITING")
            and (abs(float(r["linear_x"])) > EPS or abs(float(r["angular_z"])) > EPS)]
    item(6, "非 FOLLOWING/WAITING 指令非零", PASS if not bad6 else FAIL, rows=len(bad6),
         first_t=[r["t_rel_s"] for r in bad6[:5]])

    # 7 WAITING 前進
    bad7 = [r for r in rows if r["state"] == "WAITING" and abs(float(r["linear_x"])) > EPS]
    item(7, "WAITING 時 linear_x 非零", PASS if not bad7 else FAIL, rows=len(bad7),
         first_t=[r["t_rel_s"] for r in bad7[:5]])

    # 8 轉向正負號
    ci = meta.get("color_intrinsics") or {}
    if not all(k in ci for k in ("width", "fx", "ppx")):
        item(8, "轉向正負號", FAIL, reason="meta.json 沒有 color_intrinsics，無法反推目標像素位置")
    else:
        width, fx, ppx = float(ci["width"]), float(ci["fx"]), float(ci["ppx"])
        yaw = run_yaw_deg(meta)
        # 車體中線在影像上的位置（見檔頭第 8 項）；yaw = 0 時就是影像中心
        center = width / 2.0 + fx * math.tan(math.radians(yaw))
        threshold_deg = math.degrees(math.atan(SIGN_OFFSET_FRAC * width / fx))
        groups = {"left": [0, 0], "right": [0, 0]}          # [列數, 一致]
        breadcrumb = (meta.get("config") or {}).get("control_mode") == "breadcrumb"
        crosscheck = []
        body_rows = pixel_rows = no_distance = 0
        for r in following:
            cx = target_cx(r, fx, ppx)
            if cx is None:
                continue
            if saved_boxes is not None and r.get("target_id"):
                saved = saved_boxes.get(int(r["frame_number"]), {}).get(str(r["target_id"]))
                if saved is not None:
                    crosscheck.append(abs(saved - cx))
            bearing = _f(r, "bearing_follow_deg")
            if breadcrumb:
                # breadcrumb 不朝人轉：比對要求的角速度與控制器實際追的方向（路徑點或模式選擇後的目標）
                heading = _f(r, "heading_error_rad")
                if _f(r, "distance_m") is None or heading is None:
                    no_distance += 1
                    continue
                body_rows += 1
                offset = math.degrees(heading)
                if abs(offset) <= threshold_deg:
                    continue
            elif bearing is not None:
                if _f(r, "distance_m") is None:              # 沒有觀測值，控制器照設計減速到 0
                    no_distance += 1
                    continue
                body_rows += 1
                offset = bearing                             # > 0：目標在車體左邊
                if abs(offset) <= threshold_deg:
                    continue
            else:
                pixel_rows += 1
                offset = center - cx                         # > 0：目標在畫面左邊
                if abs(offset) <= SIGN_OFFSET_FRAC * width:
                    continue
            g = groups["left" if offset > 0 else "right"]
            g[0] += 1
            g[1] += int(_sign(float(r["angular_z"])) == _sign(offset))
        n = sum(g[0] for g in groups.values())
        agree = sum(g[1] for g in groups.values())
        per = {k: {"rows": g[0], "agree": g[1], "rate": round(g[1] / g[0], 4) if g[0] else None,
                   "status": (INSUFFICIENT if g[0] < SIGN_MIN_ROWS
                              else PASS if g[1] / g[0] >= sign_min_rate else FAIL)}
               for k, g in groups.items()}
        statuses = {v["status"] for v in per.values()}
        status = FAIL if FAIL in statuses else INSUFFICIENT if INSUFFICIENT in statuses else PASS
        item(8, "轉向正負號" + ("（對正在追的方向）" if breadcrumb else ""), status, rows=n, agree=agree,
             rate=round(agree / n, 4) if n else None, min_rate=sign_min_rate, groups=per,
             image_center_x=width / 2.0, camera_yaw_deg=yaw, reference_x=round(center, 2),
             offset_threshold_px=SIGN_OFFSET_FRAC * width, offset_threshold_deg=round(threshold_deg, 2),
             body_bearing_rows=body_rows, pixel_rows=pixel_rows, skipped_no_distance_rows=no_distance,
             target_x_source="bearing_atan_deg 反推（cx = ppx - fx·tan），見檔頭說明",
             crosscheck_rows=len(crosscheck),
             crosscheck_max_abs_px=round(max(crosscheck), 2) if crosscheck else None)

    # 9 距離
    dist = [_f(r, "distance_m") for r in rows]
    dist_f = [_f(r, "distance_m") for r in following]
    item(9, "目標距離", INFO, all_range_m=_range([d for d in dist if d is not None]),
         following_range_m=_range([d for d in dist_f if d is not None]))

    statuses = {i["status"] for i in items}
    overall = FAIL if FAIL in statuses else INSUFFICIENT if INSUFFICIENT in statuses else PASS
    return {"overall": overall, "items": items}


ODOM_GATE_WARN_LONGEST_S = 2.0
ODOM_GATE_WARN_TOTAL_S = 5.0
SLOW_ZERO_WARN_S = 3.0
SLOW_ZERO_ODOM_MPS = 0.01
SLOW_ZERO_REQ_MPS = 0.02


def hidden_checks(rows: list[dict], cmd_rows: Optional[list[dict]]) -> dict:
    """摘要 PASS 也可能藏著的問題。rows 是 per_frame.csv；cmd_rows 是 cmd_log.csv（沒有時是 None）。"""
    out: dict = {"warnings": []}
    aborts: dict = {}
    incomplete = 0
    lost: dict = {}
    for r in rows:
        for e in _events(r):
            if e.startswith("ENROLL_ABORT"):
                reason = e.split()[1] if len(e.split()) > 1 else "?"
                aborts[reason] = aborts.get(reason, 0) + 1
            elif e.startswith("ENROLL_INCOMPLETE"):
                incomplete += 1
        tr = r.get("transition", "")
        if "->LOST:" in tr:
            reason = tr.split(":")[-1]
            lost[reason] = lost.get(reason, 0) + 1
    out["enroll_abort"] = {"count": sum(aborts.values()), "reasons": aborts, "incomplete": incomplete}
    out["lost"] = {"count": sum(lost.values()), "reasons": lost}
    if cmd_rows is None:
        out["cmd_log"] = False
        return out
    out["cmd_log"] = True
    main_rows = []
    for c in cmd_rows:
        t = _f(c, "t_mono")
        if t is not None and c.get("source") == "main":
            main_rows.append((t, c))
    main_rows.sort(key=lambda x: x[0])
    total = longest = cur = 0.0
    slow_zero = 0.0
    for (t0, a), (t1, _b) in zip(main_rows, main_rows[1:]):
        dt = t1 - t0
        if a.get("odom_gated") in ("1", "True", "true"):
            total += dt
            cur += dt
            longest = max(longest, cur)
        else:
            cur = 0.0
        req, od = _f(a, "req_linear"), _f(a, "odom_linear")
        if (a.get("guard_action") == "slow" and req is not None and req > SLOW_ZERO_REQ_MPS
                and od is not None and abs(od) < SLOW_ZERO_ODOM_MPS):
            slow_zero += dt
    out["odom_gate"] = {"total_s": round(total, 2), "longest_s": round(longest, 2)}
    if longest >= ODOM_GATE_WARN_LONGEST_S or total >= ODOM_GATE_WARN_TOTAL_S:
        out["warnings"].append(f"odom 閘門歸零總長 {total:.1f} s、最長 {longest:.1f} s（這段車不會動）")
    out["slow_near_zero_s"] = round(slow_zero, 2)
    if slow_zero >= SLOW_ZERO_WARN_S:
        out["warnings"].append(f"守門 slow 但實際速度接近 0 共 {slow_zero:.1f} s（實質上是停了）")
    wd = [c for c in cmd_rows if c.get("source") == "watchdog"]
    t_first = main_rows[0][0] if main_rows else None
    t_last = main_rows[-1][0] if main_rows else None
    in_run = [c for c in wd if t_first is not None and _f(c, "t_mono") is not None and t_first <= _f(c, "t_mono") <= t_last]
    out["watchdog"] = {"count": len(wd), "during_run": len(in_run)}
    if len(in_run) >= 20:
        out["warnings"].append(f"跑動中看門狗補送 {len(in_run)} 次（主迴圈或 ROS 有中斷）")
    return out


MIN_GAP_WARN_M = 0.10


def bag_min_gap(run_dir: Path, bag_path: str) -> dict:
    """全程（狀態 FOLLOWING／WAITING 的時段）車體矩形到光達點的最小間距。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.analysis.breadcrumb_replay import load_run  # noqa: PLC0415
    from tools.analysis.final_review import BagSeries, read_bag, run_epoch_offset, scan_review  # noqa: PLC0415
    bag = read_bag(bag_path)
    run = load_run(run_dir)
    al = run_epoch_offset(run, bag)
    if al["epoch_minus_trel"] is None or al["matched"] < 20:
        return {"status": "對不到", "matched": al["matched"]}
    rows = run["per_frame"]
    fol = [float(r["t_rel_s"]) for r in rows if r["state"] in ("FOLLOWING", "WAITING")]
    if not fol:
        return {"status": "沒有跟隨時段"}
    series = BagSeries(bag, al["epoch_minus_trel"], fol[0] - 1.0, fol[-1] + 1.0)
    review = scan_review(series, fol[0], fol[-1])
    if not review:
        return {"status": "這段沒有 /scan"}
    best = min(review, key=lambda q: q["min_gap"])
    below = sum(q["min_gap"] < MIN_GAP_WARN_M for q in review)
    return {"status": "OK", "min_gap_m": round(best["min_gap"], 3), "t": round(best["t"], 1),
            "body_xy": [round(v, 2) for v in best["min_gap_body"]], "scans": len(review), "scans_below_0.10": below}


def print_hidden(h: dict) -> None:
    print("隱藏問題檢查：")
    a = h["enroll_abort"]
    print(f"  建檔中止 {a['count']} 次 {a['reasons']}；INCOMPLETE {a['incomplete']} 次")
    print(f"  LOST {h['lost']['count']} 次 {h['lost']['reasons']}")
    if h["cmd_log"]:
        print(f"  odom 閘門歸零 總長 {h['odom_gate']['total_s']} s、最長 {h['odom_gate']['longest_s']} s")
        print(f"  看門狗 {h['watchdog']['count']} 次（跑動中 {h['watchdog']['during_run']} 次）")
        print(f"  守門 slow 但實際接近 0：{h['slow_near_zero_s']} s")
    else:
        print("  沒有 cmd_log.csv：odom 閘門、看門狗、守門程式查不到")
    if "min_gap" in h:
        g = h["min_gap"]
        if g["status"] == "OK":
            print(f"  最小間距 {g['min_gap_m']} m（t={g['t']}，車體座標 {g['body_xy']}；低於 0.10 m 的 scan {g['scans_below_0.10']}／{g['scans']} 筆）")
        else:
            print(f"  最小間距：{g['status']}")
    for w in h["warnings"]:
        print(f"  WARN {w}")


def _median(values: list[float]) -> Optional[float]:
    return statistics.median(values) if values else None


def short_event(e: str) -> str:
    """事件縮成一個短標籤：狀態轉換保留目的地與原因開頭，verify 只留結果。"""
    if e.startswith("-> "):
        name, _, why = e[3:].partition(" ")
        why = why.strip("()")
        why = why.split(";")[0][:24]
        return f"->{name}" + (f"({why})" if why else "")
    if e.startswith("verify "):
        if e.endswith(" ok"):
            return "verify ok"
        if " deferred" in e:
            return "verify deferred"
        return "verify FAIL " + e.split()[1]
    if e.startswith("reacquire score"):
        return "reacquire " + e.split()[-1]
    return e.split(" ", 1)[0]


def timeline(rows: list[dict]) -> list[dict]:
    """每 1 秒一列（以 t_rel_s 的整數秒分組）。"""
    bins: dict[int, list[dict]] = {}
    for r in rows:
        bins.setdefault(int(math.floor(float(r["t_rel_s"]))), []).append(r)
    out = []
    for sec in sorted(bins):
        rs = bins[sec]
        counts: dict[str, int] = {}
        for r in rs:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
        state = max(counts, key=lambda k: counts[k])
        events: dict[str, int] = {}
        for r in rs:
            for e in _events(r):
                k = short_event(e)
                events[k] = events.get(k, 0) + 1
        out.append({
            "t": sec, "state": state, "frames": len(rs),
            "distance_m": _median([d for d in (_f(r, "distance_m") for r in rs) if d is not None]),
            "bearing_deg": _median([b for b in (_f(r, "bearing_follow_deg") for r in rs) if b is not None]),
            "linear_x": _median([float(r["linear_x"]) for r in rs]),
            "angular_z": _median([float(r["angular_z"]) for r in rs]),
            "events": [k if n == 1 else f"{k}x{n}" for k, n in events.items()],
        })
    return out


def format_timeline(tl: list[dict]) -> list[str]:
    def num(v, fmt):
        return format(v, fmt) if v is not None else "-"
    lines = ["   t state      dist  brg°    lin    ang  events"]
    for b in tl:
        lines.append(f"{b['t']:4d} {b['state'][:9]:9s} {num(b['distance_m'], '5.2f'):>5s} "
                     f"{num(b['bearing_deg'], '+5.1f'):>5s} {num(b['linear_x'], '6.3f'):>6s} "
                     f"{num(b['angular_z'], '+6.3f'):>6s}  {' '.join(b['events'])}".rstrip())
    return lines


def center_window(rows: list[dict], meta: dict, t0: float, t1: float) -> dict:
    """[t0, t1] 內人站在車身中線上：由方位角中位數 θ 推建議的 CAMERA_YAW_DEG = 本次 yaw − θ。"""
    yaw = run_yaw_deg(meta)
    vals = [b for r in rows
            if t0 <= float(r["t_rel_s"]) <= t1 and r["state"] in ("FOLLOWING", "WAITING")
            and r.get("target_id") not in (None, "")
            for b in (_f(r, "bearing_follow_deg"),) if b is not None]
    out = {"window_s": [t0, t1], "rows": len(vals), "camera_yaw_deg_used": yaw,
           "theta_median_deg": None, "theta_iqr_deg": None, "suggested_camera_yaw_deg": None,
           "delta_deg": None, "keep_current": None}
    if not vals:
        return out
    theta = statistics.median(vals)
    if len(vals) >= 2:
        q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
        iqr = q3 - q1
    else:
        iqr = 0.0
    suggested = yaw - theta
    out.update(theta_median_deg=round(theta, 3), theta_iqr_deg=round(iqr, 3),
               suggested_camera_yaw_deg=round(suggested, 2), delta_deg=round(suggested - yaw, 3),
               keep_current=abs(suggested - yaw) < YAW_KEEP_DEG)
    return out


def format_center_window(cw: dict) -> list[str]:
    t0, t1 = cw["window_s"]
    head = f"中線校正 [{t0:g}, {t1:g}] s：FOLLOWING/WAITING 且有目標的列 {cw['rows']} 列"
    if not cw["rows"]:
        return [head, "  錯誤：時段內沒有可用的列，無法估計"]
    return [
        head,
        f"  方位角中位數 θ = {cw['theta_median_deg']:+.2f}°（四分位距 {cw['theta_iqr_deg']:.2f}°）",
        f"  本次使用 CAMERA_YAW_DEG = {cw['camera_yaw_deg_used']:g}",
        f"  建議 CAMERA_YAW_DEG = {cw['camera_yaw_deg_used']:g} − ({cw['theta_median_deg']:+.2f}) "
        f"= {cw['suggested_camera_yaw_deg']:.1f}",
        f"  |建議值 − 本次值| = {abs(cw['delta_deg']):.2f}°；< {YAW_KEEP_DEG:g}° 時可不調整"
        + ("（本次可不調整）" if cw["keep_current"] else "（建議更新 car.env）"),
    ]


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list) and len(v) == 2 and all(isinstance(x, float) for x in v):
        return f"[{v[0]:.4g}, {v[1]:.4g}]"
    return str(v)


def print_text(summary: dict, run_dir: Path) -> None:
    print(f"run：{run_dir}")
    for it in summary["items"]:
        print(f"[{it['status']}] {it['no']}. {it['name']}")
        for k, v in it.items():
            if k in ("no", "name", "status"):
                continue
            if k == "groups":
                for g, d in v.items():
                    print(f"      {g:5s} 列數 {d['rows']:4d}  一致 {d['agree']:4d}  一致率 {d['rate']}  [{d['status']}]")
            elif k == "events":
                for e in v:
                    print(f"      {e}")
            elif k == "sequence":
                print(f"      sequence: {' -> '.join(v)}")
            else:
                print(f"      {k}: {_fmt(v)}")
    print(f"總結：{summary['overall']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--max-linear", type=float, default=None,
                    help="本次 run 的線速度上限；未給時取 meta.json（見檔頭）")
    ap.add_argument("--max-angular", type=float, default=None,
                    help="本次 run 的角速度上限；未給時取 meta.json（見檔頭）")
    ap.add_argument("--sign-min-rate", type=float, default=0.95,
                    help="第 8 項每一組的一致率門檻（預設 0.95）")
    ap.add_argument("--bag", default=None, help="ros2 bag 資料夾：算車體到光達點的最小間距（見檔頭）")
    ap.add_argument("--json", action="store_true", help="改輸出 JSON")
    ap.add_argument("--timeline", action="store_true", help="另外印每 1 秒一列的時間軸（見檔頭）")
    ap.add_argument("--center-window", nargs=2, type=float, metavar=("T0", "T1"), default=None,
                    help="人站在車身中線正前方的時段（秒），據此建議 CAMERA_YAW_DEG（見檔頭）")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    try:
        rows = list(csv.DictReader(open_csv_text(run / "per_frame.csv")))
        meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
        saved = load_saved_boxes(run / "camera_frames.csv") if (run / "camera_frames.csv").exists() else None
    except (OSError, ValueError, KeyError) as exc:
        print(f"錯誤：讀不到 {run} 的輸出：{exc!r}", file=sys.stderr)
        if not a.json and (run / "cmd_log.csv").exists():      # 斷電的場次沒有 per_frame，cmd_log 還能看
            print_hidden(hidden_checks([], list(csv.DictReader(open_csv_text(run / "cmd_log.csv")))))
        return 2
    if not rows:
        print(f"錯誤：{run / 'per_frame.csv'} 沒有資料列", file=sys.stderr)
        return 2
    summary = summarize(rows, meta, max_linear=a.max_linear, max_angular=a.max_angular,
                        saved_boxes=saved, sign_min_rate=a.sign_min_rate)
    cmd_rows = list(csv.DictReader(open_csv_text(run / "cmd_log.csv"))) if (run / "cmd_log.csv").exists() else None
    hidden = hidden_checks(rows, cmd_rows)
    if a.bag:
        hidden["min_gap"] = bag_min_gap(run, a.bag)
        g = hidden["min_gap"]
        if g["status"] == "OK" and g["min_gap_m"] < MIN_GAP_WARN_M:
            hidden["warnings"].append(f"車體到光達點最小間距 {g['min_gap_m']} m（t={g['t']}）低於 0.10 m：有擦撞風險（也可能是人靠近，看時間點）")
    tl = timeline(rows) if a.timeline else None
    cw = center_window(rows, meta, *a.center_window) if a.center_window else None
    if a.json:
        out = dict(summary)
        out["hidden"] = hidden
        if tl is not None:
            out["timeline"] = tl
        if cw is not None:
            out["center_window"] = cw
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print_text(summary, run)
        print_hidden(hidden)
        if tl is not None:
            print()
            print("\n".join(format_timeline(tl)))
        if cw is not None:
            print()
            print("\n".join(format_center_window(cw)))
    if cw is not None and not cw["rows"]:
        return 2
    return {PASS: 0, FAIL: 1, INSUFFICIENT: 3}[summary["overall"]]


if __name__ == "__main__":
    raise SystemExit(main())
