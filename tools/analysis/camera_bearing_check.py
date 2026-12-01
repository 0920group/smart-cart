#!/usr/bin/env python3
"""站點校正：人依序站到幾個記號上（車子乾跑不動），算出相機外參還差多少。

    python3 tools/analysis/camera_bearing_check.py RUN_DIR [--expect "2.0,1.2,1.5L,1.5R,0.9"]
        [--min-still-s 3] [--lateral-mark-m 0.5]

現場順序：3.0 m 中線舉手建檔 → 2.0 中線 → 1.2 中線 → 1.5 往左 → 1.5 往右 → 0.9 中線，每點站 6 秒。
距離從輪軸中點地面投影起算（和 per_frame.csv 的 distance_m 相同）。

資料來源（RUN_DIR 裡）：
  per_frame.csv     t_rel_s、state、distance_m、bearing_follow_deg（管線用外參換算出來的車體座標值，
                    方位角往左為正；不另外重算）、reid_score、target_id、frame_number
  meta.json         config.camera_lateral_m／camera_yaw_deg（這次跑的時候用的外參）
  camera_frames.csv bbox（有 --save-video 才有）：用來看 bbox 上緣有沒有貼齊畫面上緣。沒有這個檔時
                    改看 reid_reason=QUALITY_DEFERRED 的比例（只能間接判斷），輸出會註明

修正的推導：人站在中線上時，真實橫向位置是 0，所以量到的橫向位置 y(d) 全部是外參誤差。
  y(d) ≈ 截距 + 斜率·d，其中 斜率 = 設定偏航 − 真實偏航（弧度）、截距 = 設定左右 − 真實左右。
  新值：CAMERA_YAW_DEG = 目前值 − 斜率（換成度）；CAMERA_LATERAL_M = 目前值 − 截距。
和 tools/analysis/car_run_summary.py 的 --center-window（建議值 = 本次 yaw − θ）是同一條規則。

站點配對（match_expected）：保持時間順序，依距離與方位角就近配對，不看數量。距離差超過
MATCH_DISTANCE_M 或方位角差超過 MATCH_BEARING_DEG 的不配；配不到的站點標成「沒切到」，配不到的
站定段標成「未配對」（開頭大部分時間在 ENROLLING、或比第一個站點遠 0.5 m 以上的標成建檔段）。
舊版數量相等就按順序配，會把建檔段配成第一站、後面全部錯位。

per_frame.csv、camera_frames.csv 含 NUL 位元組（突然斷電）時先移除再解析，stderr 印警告。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from follow.reid import TOP_EDGE_TOL_PX  # noqa: E402
from tools.analysis.csv_nul import open_csv_text  # noqa: E402

STILL_DIST_STD_M = 0.05
STILL_BEARING_STD_DEG = 1.5
MAX_GAP_S = 0.5              # 目標中斷超過這麼久就切段
MERGE_GAP_S = 2.0
MERGE_DIST_M = 0.10
MERGE_BEARING_DEG = 2.0
MIN_FIT_SPAN_M = 0.5
ENROLL_DISTANCE_MARGIN_M = 0.5

CENTER_BEARING_TOL_DEG = 2.0
SIDE_BEARING_TOL_DEG = 3.0
DISTANCE_TOL_M = 0.10
NO_LOST_MARKS = (0.9, 1.2)
HEAD_CUT_FRAC = 0.5
# 配對閘門：差超過這些就不是同一個站點。方位角要小於中線和左右兩點的差（1.5 m、0.5 m 時 18.4°）
MATCH_DISTANCE_M = 0.5
MATCH_BEARING_DEG = 12.0
# 外參誤差造不出這麼大的距離差（俯仰差 5° 才約 0.07 m）：差這麼多代表人沒站到記號上或配錯了
SUSPECT_DISTANCE_ERR_M = 0.25
TRACKED_STATES = ("FOLLOWING", "WAITING", "ENROLLING")


@dataclass
class Frame:
    t: float
    frame_number: Optional[int]
    state: str
    target_id: str
    distance: Optional[float]
    bearing: Optional[float]
    reid_score: Optional[float]
    reid_reason: str


@dataclass
class Segment:
    start_i: int
    end_i: int                 # 含
    t0: float
    t1: float
    frames: int
    distance_m: float
    bearing_deg: float
    lateral_m: float
    states: dict
    reid_score: Optional[float]
    lost_frames: int
    head_cut: Optional[bool]
    head_cut_source: str
    enrolling: bool = False
    verify_deferred: int = 0   # 狀態機沒有「驗證中」這個狀態：驗證延後（QUALITY_DEFERRED）的幀就是最接近的意思
    label: str = ""


@dataclass
class Expect:
    text: str
    distance_m: float
    side: str                  # "C"、"L"、"R"

    @property
    def is_center(self) -> bool:
        return self.side == "C"


def _num(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def load_frames(path) -> list:
    required = {"t_rel_s", "state", "distance_m", "bearing_follow_deg"}
    reader = csv.DictReader(open_csv_text(path))
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path} 缺少欄位：{sorted(missing)}")
    out = []
    for r in reader:
        fn = _num(r.get("frame_number"))
        out.append(Frame(t=float(r["t_rel_s"]), frame_number=None if fn is None else int(fn), state=r["state"],
                         target_id=r.get("target_id", ""), distance=_num(r["distance_m"]),
                         bearing=_num(r["bearing_follow_deg"]), reid_score=_num(r.get("reid_score")),
                         reid_reason=r.get("reid_reason", "")))
    return out


def load_top_edges(path) -> dict:
    """camera_frames.csv：frame_number → {track_id: bbox 上緣 y（畫面像素）}。"""
    out = {}
    for r in csv.DictReader(open_csv_text(path)):
        boxes = {}
        for item in (r.get("persons") or "").split(";"):
            parts = item.split(":")
            if len(parts) == 5:
                boxes[parts[0]] = float(parts[2])
        out[int(r["frame_number"])] = boxes
    return out


def _is_tracked(f: Frame) -> bool:
    return f.state in TRACKED_STATES and f.distance is not None and f.bearing is not None


class _RunningStd:
    """Welford：每多一幀 O(1)。站很久的場次用 statistics.pstdev 重算會變成平方時間。"""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def trial(self, x):
        n = self.n + 1
        delta = x - self.mean
        mean = self.mean + delta / n
        return n, mean, self.m2 + delta * (x - mean)

    def std_of(self, state) -> float:
        return math.sqrt(state[2] / state[0])

    def accept(self, state) -> None:
        self.n, self.mean, self.m2 = state


def find_still_runs(frames, min_still_s=3.0, dist_std=STILL_DIST_STD_M, bearing_std=STILL_BEARING_STD_DEG) -> list:
    """貪婪切段：從一幀開始往後延伸，只要這一段距離與方位角的標準差都在門檻內就繼續。

    延伸到破壞條件就收尾；長度滿 min_still_s 才算一段，否則起點往後移一幀。
    目標中斷（沒追蹤、沒有距離）超過 MAX_GAP_S 一定切段。回傳 [(起, 迄)] 索引。
    """
    runs = []
    n = len(frames)
    i = 0
    while i < n:
        if not _is_tracked(frames[i]):
            i += 1
            continue
        last = i
        rd, rb = _RunningStd(), _RunningStd()
        rd.accept(rd.trial(frames[i].distance))
        rb.accept(rb.trial(frames[i].bearing))
        j = i + 1
        while j < n:
            f = frames[j]
            if f.t - frames[last].t > MAX_GAP_S and (_is_tracked(f) or f.state not in TRACKED_STATES):
                break
            if _is_tracked(f):
                sd, sb = rd.trial(f.distance), rb.trial(f.bearing)
                if rd.std_of(sd) >= dist_std or rb.std_of(sb) >= bearing_std:
                    break
                rd.accept(sd)
                rb.accept(sb)
                last = j
            j += 1
        if frames[last].t - frames[i].t >= min_still_s:
            runs.append((i, last))
            i = last + 1
        else:
            i += 1
    return runs


def _summarize(frames, i, j, top_edges=None) -> Segment:
    part = frames[i:j + 1]
    good = [f for f in part if _is_tracked(f)]
    d = statistics.median(f.distance for f in good)
    b = statistics.median(f.bearing for f in good)
    counts = {}
    for f in part:
        counts[f.state] = counts.get(f.state, 0) + 1
    scores = [f.reid_score for f in part if f.reid_score is not None]
    cut, source = None, "無法判斷"
    if top_edges is not None:
        hits = total = 0
        for f in good:
            boxes = top_edges.get(f.frame_number)
            if boxes and f.target_id in boxes:
                total += 1
                hits += boxes[f.target_id] <= TOP_EDGE_TOL_PX
        if total:
            cut, source = hits / total >= HEAD_CUT_FRAC, f"bbox 上緣（{hits}/{total} 幀貼齊）"
    if cut is None and any(f.reid_reason for f in part):
        deferred = sum(f.reid_reason == "QUALITY_DEFERRED" for f in part)
        cut, source = deferred / len(part) >= HEAD_CUT_FRAC, f"推測：QUALITY_DEFERRED {deferred}/{len(part)} 幀"
    return Segment(start_i=i, end_i=j, t0=part[0].t, t1=part[-1].t, frames=len(part), distance_m=d, bearing_deg=b,
                   lateral_m=d * math.sin(math.radians(b)), states=counts,
                   reid_score=statistics.median(scores) if scores else None,
                   lost_frames=counts.get("LOST", 0), head_cut=cut, head_cut_source=source,
                   enrolling=counts.get("ENROLLING", 0) * 2 > len(part),
                   verify_deferred=sum(f.reid_reason == "QUALITY_DEFERRED" for f in part))


def merge_runs(frames, runs) -> list:
    """相鄰、位置幾乎相同的站定段合併（中間短暫閃動不該切成兩個站點）。"""
    if not runs:
        return []
    merged = [list(runs[0])]
    for a, b in runs[1:]:
        pa, pb = merged[-1]
        s1 = _summarize(frames, pa, pb)
        s2 = _summarize(frames, a, b)
        if (s2.t0 - s1.t1 <= MERGE_GAP_S and abs(s2.distance_m - s1.distance_m) <= MERGE_DIST_M
                and abs(s2.bearing_deg - s1.bearing_deg) <= MERGE_BEARING_DEG):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [tuple(m) for m in merged]


def find_segments(frames, min_still_s=3.0, top_edges=None) -> list:
    return [_summarize(frames, a, b, top_edges) for a, b in merge_runs(frames, find_still_runs(frames, min_still_s))]


def parse_expect(spec: Optional[str]) -> list:
    """'2.0,1.2,1.5L,1.5R,0.9' → [Expect]。"""
    out = []
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        side = "C"
        body = item
        if item[-1] in "LRlr":
            side, body = item[-1].upper(), item[:-1]
        try:
            d = float(body)
        except ValueError:
            raise ValueError(f"--expect 看不懂 {item!r}（格式：2.0、1.5L、1.5R）") from None
        if d <= 0:
            raise ValueError(f"--expect 距離必須 > 0：{item!r}")
        out.append(Expect(item, d, side))
    return out


def theoretical_bearing_deg(exp: Expect, lateral_mark_m: float) -> float:
    if exp.is_center:
        return 0.0
    angle = math.degrees(math.atan2(lateral_mark_m, exp.distance_m))
    return angle if exp.side == "L" else -angle


def _tape_m(exp: Expect, lateral_mark_m: float) -> float:
    """左右兩點的膠帶距離是往前 d、往側面 lateral_mark_m，直線距離要用斜邊。"""
    return exp.distance_m if exp.is_center else math.hypot(exp.distance_m, lateral_mark_m)


def _match_cost(seg: Segment, exp: Expect, lateral_mark_m: float) -> Optional[float]:
    """這一段和這個站點的差距；超過閘門回傳 None（不可配）。"""
    derr = abs(seg.distance_m - _tape_m(exp, lateral_mark_m))
    berr = abs(seg.bearing_deg - theoretical_bearing_deg(exp, lateral_mark_m))
    if derr > MATCH_DISTANCE_M or berr > MATCH_BEARING_DEG:
        return None
    return derr / MATCH_DISTANCE_M + berr / MATCH_BEARING_DEG


def match_expected(segments, expects, lateral_mark_m) -> tuple:
    """保持時間順序的就近配對：先求配到最多站點，一樣多時總差距最小。

    動態規劃，best[i][j] 是「第 i 段起、第 j 站起」的最佳解。回傳 (配對列表, 沒切到的站點)；
    開頭大部分時間在 ENROLLING 的段一律不配（建檔段不是站點）。不動 segment.label 以外的東西。
    """
    start = 0
    while start < len(segments) and segments[start].enrolling:
        start += 1
    candidates = segments[start:]
    n, m = len(candidates), len(expects)
    best = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            # 跳過這一段、或跳過這個站點；數量多優先，其次差距小
            options = [best[i + 1][j], best[i][j + 1]]
            cost = _match_cost(candidates[i], expects[j], lateral_mark_m)
            if cost is not None:
                options.append((best[i + 1][j + 1][0] + 1, best[i + 1][j + 1][1] + cost))
            best[i][j] = max(options, key=lambda o: (o[0], -o[1]))
    out, matched_exp = [], set()
    i = j = 0
    while i < n and j < m:
        cost = _match_cost(candidates[i], expects[j], lateral_mark_m)
        if cost is not None and best[i][j] == (best[i + 1][j + 1][0] + 1, best[i + 1][j + 1][1] + cost):
            seg, exp = candidates[i], expects[j]
            theory = theoretical_bearing_deg(exp, lateral_mark_m)
            tape = _tape_m(exp, lateral_mark_m)
            seg.label = exp.text
            out.append({"segment": seg, "expect": exp, "tape_m": tape, "distance_err_m": seg.distance_m - tape,
                        "theory_deg": theory, "bearing_err_deg": seg.bearing_deg - theory})
            matched_exp.add(j)
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return out, [e for k, e in enumerate(expects) if k not in matched_exp]


def label_unmatched_segments(segments, matches, expects) -> None:
    """沒配到的段標記：第一個配對之前的建檔段或很遠的段算建檔段，其他是未配對。"""
    first = matches[0]["segment"].start_i if matches else None
    far = expects[0].distance_m + ENROLL_DISTANCE_MARGIN_M if expects else math.inf
    for s in segments:
        if s.label:
            continue
        leading = first is None or s.start_i < first
        s.label = "建檔段（不列入比對）" if leading and (s.enrolling or s.distance_m >= far) else "未配對"


def fit_center_line(points) -> Optional[dict]:
    """points：[(距離, 橫向位置)]。擬合 lateral(d) = a + b·d。

    至少兩個不同距離（相差 ≥ MIN_FIT_SPAN_M）才估左右誤差；只有一個時假設 a = 0，只估偏航。
    """
    if not points:
        return None
    ds = [p[0] for p in points]
    ys = [p[1] for p in points]
    if len(points) >= 2 and max(ds) - min(ds) >= MIN_FIT_SPAN_M:
        md, my = statistics.fmean(ds), statistics.fmean(ys)
        b = sum((d - md) * (y - my) for d, y in zip(ds, ys)) / sum((d - md) ** 2 for d in ds)
        return {"lateral_err_m": my - b * md, "yaw_err_rad": b, "lateral_estimated": True, "n": len(points)}
    # 只有一個距離：左右與偏航分不開
    b = statistics.fmean(y / d for d, y in zip(ds, ys))
    return {"lateral_err_m": None, "yaw_err_rad": b, "lateral_estimated": False, "n": len(points)}


def suggest(fit: dict, current_yaw_deg: float, current_lateral_m: float) -> dict:
    """y(d) 的斜率 = 設定偏航 − 真實偏航、截距 = 設定左右 − 真實左右 → 目前值減去它們。"""
    yaw_fix = -math.degrees(fit["yaw_err_rad"])
    out = {"yaw_fix_deg": yaw_fix, "yaw_new_deg": current_yaw_deg + yaw_fix, "lateral_fix_m": None,
           "lateral_new_m": None}
    if fit["lateral_estimated"]:
        lat_fix = -fit["lateral_err_m"]
        out.update(lateral_fix_m=lat_fix, lateral_new_m=current_lateral_m + lat_fix)
    return out


def verdicts(matches, lateral_mark_m, unmatched=()) -> list:
    """(項目, 過／不過, 說明)。沒切到的站點沒有量測，不能算過。"""
    rows = [(f"{exp.text} 有切到站定段", False, "沒切到") for exp in unmatched]
    for m in matches:
        seg, exp = m["segment"], m["expect"]
        if exp.is_center:
            ok = abs(seg.bearing_deg) <= CENTER_BEARING_TOL_DEG
            rows.append((f"{exp.text} m 中線方位角在 ±{CENTER_BEARING_TOL_DEG:g}° 內", ok, f"{seg.bearing_deg:+.2f}°"))
        else:
            ok = abs(m["bearing_err_deg"]) <= SIDE_BEARING_TOL_DEG
            rows.append((f"{exp.text} 方位角在 {m['theory_deg']:+.1f}°±{SIDE_BEARING_TOL_DEG:g}° 內", ok,
                         f"{seg.bearing_deg:+.2f}°"))
        ok = abs(m["distance_err_m"]) <= DISTANCE_TOL_M
        rows.append((f"{exp.text} 距離誤差在 {DISTANCE_TOL_M:g} m 內", ok, f"{m['distance_err_m']:+.3f} m"))
        if exp.is_center and any(abs(exp.distance_m - d) < 1e-6 for d in NO_LOST_MARKS):
            rows.append((f"{exp.text} m 沒有跟丟", seg.lost_frames == 0, f"LOST {seg.lost_frames} 幀"))
    return rows


def lost_around(frames, matches) -> dict:
    """站定段本身切不進 LOST 幀（LOST 沒有距離，段落會在那裡切開），只看段內會漏掉。

    走近 0.9 m 時頭出畫面、跟丟再找回，LOST 就落在段落之間。回傳 {站點索引: 這一站前後空檔的 LOST 幀數}。
    """
    out = {}
    for k, m in enumerate(matches):
        seg = m["segment"]
        prev_end = matches[k - 1]["segment"].end_i if k > 0 else -1
        next_start = matches[k + 1]["segment"].start_i if k + 1 < len(matches) else len(frames)
        spans = frames[prev_end + 1:seg.start_i] + frames[seg.end_i + 1:next_start]
        out[k] = sum(1 for f in spans if f.state == "LOST")
    return out


def _state_text(seg: Segment) -> str:
    text = "、".join(f"{k} {v / seg.frames:.0%}" for k, v in sorted(seg.states.items(), key=lambda kv: -kv[1]))
    return f"{text}；驗證延後 {seg.verify_deferred / seg.frames:.0%}"


def _head_text(seg: Segment) -> str:
    if seg.head_cut is None:
        return "無法判斷（沒有 camera_frames.csv）"
    return f"{'貼齊（頭部出畫面）' if seg.head_cut else '沒有'}［{seg.head_cut_source}］"


def render_segments(segments) -> str:
    lines = ["| # | 標記 | 起訖 (s) | 幀數 | 距離中位數 (m) | 方位角中位數 (°) | 橫向位置 (m) | 狀態分布 | ReID 中位數 | 跟丟幀（含前後空檔） | bbox 上緣 |",
             "|---:|---|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for i, s in enumerate(segments, 1):
        score = "—" if s.reid_score is None else f"{s.reid_score:.3f}"
        lines.append(f"| {i} | {s.label or '—'} | {s.t0:.1f}–{s.t1:.1f} | {s.frames} | {s.distance_m:.3f} | "
                     f"{s.bearing_deg:+.2f} | {s.lateral_m:+.3f} | {_state_text(s)} | {score} | {s.lost_frames} | "
                     f"{_head_text(s)} |")
    return "\n".join(lines)


def analyze_run(run_dir, expect_spec=None, min_still_s=3.0, lateral_mark_m=0.5) -> dict:
    run = Path(run_dir)
    per_frame = run / "per_frame.csv"
    if not per_frame.is_file():
        raise FileNotFoundError(f"{run} 裡沒有 per_frame.csv")
    frames = load_frames(per_frame)
    meta = {}
    meta_path = run / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = meta.get("config") or {}
    top_path = run / "camera_frames.csv"
    top_edges = load_top_edges(top_path) if top_path.is_file() else None
    expects = parse_expect(expect_spec)
    segments = find_segments(frames, min_still_s, top_edges)
    result = {"frames": frames, "meta": meta, "segments": segments, "expects": expects, "matches": None, "unmatched": [],
              "warnings": [], "fit": None, "suggestion": None, "verdicts": None,
              "current_yaw_deg": float(cfg.get("camera_yaw_deg") or 0.0),
              "current_lateral_m": float(cfg.get("camera_lateral_m") or 0.0),
              "has_cmd_log": (run / "cmd_log.csv").is_file(), "has_boxes": top_edges is not None,
              "dry_cmd": bool(meta.get("dry_cmd"))}
    if not meta:
        result["warnings"].append("警告：沒有 meta.json，不知道這次用的外參，建議新值以「目前值 = 0」計算")
    elif "camera_yaw_deg" not in cfg or "camera_lateral_m" not in cfg:
        result["warnings"].append("警告：meta.json 沒有記錄 camera_yaw_deg 或 camera_lateral_m，以 0 計算")
    if meta and not meta.get("dry_cmd"):
        result["warnings"].append("注意：這一場不是 --dry-cmd 乾跑，車子可能在動，和膠帶比較的結果不一定有意義")
    if not (cfg.get("camera_pitch_deg") or cfg.get("camera_lateral_m") or cfg.get("camera_forward_m")
            or cfg.get("camera_yaw_deg")) and meta:
        result["warnings"].append("警告：這一場的相機外參全是 0，per_frame 的距離和方位角沒有經過外參換算")

    center_points = None
    if expects:
        matches, unmatched = match_expected(segments, expects, lateral_mark_m)
        label_unmatched_segments(segments, matches, expects)
        result["matches"], result["unmatched"] = matches, unmatched
        if unmatched:
            result["warnings"].append(
                f"警告：站點 {'、'.join(e.text for e in unmatched)} 沒切到（距離差 ≤ {MATCH_DISTANCE_M:g} m、方位角差 ≤ "
                f"{MATCH_BEARING_DEG:g}° 內沒有對應的站定段），不硬配。可能那一點沒站穩，或人沒站到記號上")
        extra_lost = lost_around(frames, matches)
        for k, m in enumerate(matches):
            m["segment"].lost_frames += extra_lost[k]
        result["verdicts"] = verdicts(matches, lateral_mark_m, unmatched)
        bad = [m["expect"].text for m in matches if abs(m["distance_err_m"]) > SUSPECT_DISTANCE_ERR_M]
        if bad:
            result["warnings"].append(
                f"警告：站點 {'、'.join(bad)} 的距離差超過 {SUSPECT_DISTANCE_ERR_M} m，外參誤差造不出這麼大的差，"
                "段落很可能配錯了（或人沒站到記號上），不估外參修正。看段落列表，把 --expect 改成實際站過的點")
        else:
            center_points = [(m["segment"].distance_m, m["segment"].lateral_m)
                             for m in matches if m["expect"].is_center]
    else:
        result["warnings"].append("沒有給 --expect：不配對、不判定、不估外參修正，只列站定段")

    if center_points:
        fit = fit_center_line(center_points)
        result["fit"] = fit
        result["suggestion"] = suggest(fit, result["current_yaw_deg"], result["current_lateral_m"])
    return result


def render(result: dict) -> str:
    out = [f"{len(result['frames'])} 幀，切到 {len(result['segments'])} 個站定段"
           + ("（這一場是乾跑，meta.json dry_cmd: true）" if result["dry_cmd"] else ""),
           f"這次用的外參：CAMERA_YAW_DEG={result['current_yaw_deg']:g}、CAMERA_LATERAL_M={result['current_lateral_m']:g}", ""]
    if not result["has_boxes"]:
        out.append("注意：沒有 camera_frames.csv（要加 --save-video），bbox 上緣只能由 QUALITY_DEFERRED 比例推測")
    out.append("【站定段】")
    out.append(render_segments(result["segments"]) if result["segments"] else "（沒有切到任何站定段）")
    if result["warnings"]:
        out += [""] + result["warnings"]
    if result["matches"] or result["unmatched"]:
        out += ["", "【和膠帶比較】", "| 站點 | 膠帶直線距離 (m) | 距離誤差 (m) | 方位角理論值 (°) | 方位角差 (°) |", "|---|---:|---:|---:|---:|"]
        for m in result["matches"]:
            out.append(f"| {m['expect'].text} | {m['tape_m']:.3f} | {m['distance_err_m']:+.3f} | "
                       f"{m['theory_deg']:+.1f} | {m['bearing_err_deg']:+.2f} |")
        for e in result["unmatched"]:
            out.append(f"| {e.text} | 沒切到 | — | — | — |")
    if result["fit"]:
        fit, s = result["fit"], result["suggestion"]
        out += ["", f"【外參修正】（中線 {fit['n']} 段擬合 橫向位置(d) = 左右誤差 + d × 偏航誤差）"]
        if fit["lateral_estimated"]:
            out.append(f"左右誤差 {fit['lateral_err_m']:+.3f} m、偏航誤差 {math.degrees(fit['yaw_err_rad']):+.2f}°")
            out.append(f"建議偏航修正 {s['yaw_fix_deg']:+.2f}°、建議左右位置修正 {s['lateral_fix_m']:+.3f} m")
            out.append("建議的 car.env 新值（目前值 + 修正；只印出，請自己確認後貼上）：")
            out.append(f"  export CAMERA_YAW_DEG={s['yaw_new_deg']:.1f}")
            out.append(f"  export CAMERA_LATERAL_M={s['lateral_new_m']:.3f}")
        else:
            out.append(f"只有一個中線距離（或距離相差不到 {MIN_FIT_SPAN_M} m），左右與偏航分不開：假設左右沒有誤差，只估偏航")
            out.append(f"建議偏航修正 {s['yaw_fix_deg']:+.2f}°")
            out.append(f"  export CAMERA_YAW_DEG={s['yaw_new_deg']:.1f}")
    if result["verdicts"]:
        out += ["", "【判定】"]
        out += [f"  [{'過' if ok else '不過'}] {name}：{detail}" for name, ok, detail in result["verdicts"]]
        passed = sum(1 for _, ok, _ in result["verdicts"] if ok)
        out.append(f"  共 {passed}/{len(result['verdicts'])} 項通過")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", metavar="RUN_DIR")
    ap.add_argument("--expect", default=None, help='預期站點，依序，例如 "2.0,1.2,1.5L,1.5R,0.9"（不含 3.0 m 建檔）')
    ap.add_argument("--min-still-s", type=float, default=3.0, help="站定至少幾秒（預設 3）")
    ap.add_argument("--lateral-mark-m", type=float, default=0.5, help="左右兩點離中線多遠（預設 0.5 m）")
    a = ap.parse_args(argv)
    if a.min_still_s <= 0 or a.lateral_mark_m <= 0:
        ap.error("--min-still-s、--lateral-mark-m 必須 > 0")
    try:
        result = analyze_run(a.run_dir, a.expect, a.min_still_s, a.lateral_mark_m)
    except (OSError, ValueError) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 2
    print(render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
