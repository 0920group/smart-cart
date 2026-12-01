"""沿路徑跟（breadcrumb）離線重播：用實車紀錄餵實車程式，重算路徑點與要求的角速度。

不另寫一套算法：跑的是真正的 follow.pipeline.FollowPipeline.step()（裡面呼叫
FollowController、BreadcrumbTrail、body_to_world、world_to_body）。只有兩個輸入換成紀錄：
- 狀態機 → LoggedStateMachine：逐幀回傳 per_frame.csv 記的狀態、目標、距離
- 里程計 → LoggedOdometry：逐幀回傳 cmd_log.csv 同一幀（frame_number 對齊）的 odom

不開相機、不連 ROS、不發布任何東西，也不讀任何影像。

已知誤差來源：cmd_log 的 odom 是「發布當下」取的，實車 pipeline 是更早一點的 get_pose()，
中間若剛好進來一筆新 odom，兩者差一筆（約 50 ms）。per_frame 的數值也只存到小數 4–5 位。

用法：
    python3 tools/analysis/breadcrumb_replay.py "$B0_REC/car_<時間戳>" --target-dist 1.2 \
        [--out-csv replay.csv] [--plot-dir plots/] [--json]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from follow.config import Config  # noqa: E402
from follow.geometry import RobotPose, body_to_world, world_to_body  # noqa: E402
from follow.pipeline import FollowPipeline  # noqa: E402
from follow.state_machine import StateOutput  # noqa: E402
from follow.types import Person, State, StepInput  # noqa: E402
from tools.analysis.csv_nul import open_csv_text  # noqa: E402

MATCH_TOL_RAD = 1e-6


def _f(value) -> Optional[float]:
    """空字串、None、無法解析 → None。"""
    if value in ("", None):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_run(run_dir) -> dict:
    """讀 per_frame.csv、cmd_log.csv、meta.json；cmd_log 用 frame_number 對齊到每一幀。"""
    run_dir = Path(run_dir)
    per_frame = list(csv.DictReader(open_csv_text(run_dir / "per_frame.csv")))
    cmd_rows = list(csv.DictReader(open_csv_text(run_dir / "cmd_log.csv")))
    cmd_by_frame = {int(r["frame_number"]): r for r in cmd_rows
                    if r["source"] == "main" and r["frame_number"]}
    meta = json.loads((run_dir / "meta.json").read_text())
    return {"per_frame": per_frame, "cmd_rows": cmd_rows, "cmd_by_frame": cmd_by_frame, "meta": meta}


def config_from_meta(meta: dict, target_dist_m: float, overrides: Optional[dict] = None) -> Config:
    """用 meta.json 記錄的值建 Config。meta 沒記 target_dist_m，由呼叫端給。"""
    mc = meta["config"]
    values = dict(
        control_mode=mc["control_mode"], breadcrumb_strict=mc["breadcrumb_strict"],
        lost_continue_trail=False, lookahead_m=mc["lookahead_m"],
        max_linear_ms=mc["max_linear_ms"], max_angular_rads=mc["max_angular_rads"],
        target_dist_m=target_dist_m)
    values.update(overrides or {})
    return replace(Config(), **values)


class LoggedOdometry:
    """回傳紀錄裡這一幀的 odom。"""

    def __init__(self):
        self.pose = RobotPose(0.0, 0.0, 0.0, 0.0)
        self.age: Optional[float] = None

    def set(self, row: dict, now: float) -> None:
        x, y, yaw = _f(row.get("odom_x")), _f(row.get("odom_y")), _f(row.get("odom_yaw"))
        if None not in (x, y, yaw):
            self.pose = RobotPose(x, y, yaw, now)
        self.age = _f(row.get("odom_age_s"))

    def get_pose(self, now: float) -> RobotPose:
        return RobotPose(self.pose.x, self.pose.y, self.pose.yaw, now)

    def age_s(self) -> Optional[float]:
        return self.age


class LoggedStateMachine:
    """把 per_frame.csv 的一列變回狀態機輸出，介面與 FollowStateMachine 給 pipeline 用的部分相同。"""

    def __init__(self):
        self.row: Optional[dict] = None
        self.verify_deferred = False

    def step(self, inp: StepInput) -> StateOutput:
        row = self.row
        state = State(row["state"])
        events = row["events"]
        if "verify deferred" in events:
            self.verify_deferred = True
        elif "verify " in events or state is not State.FOLLOWING:
            self.verify_deferred = False
        tid = int(row["target_id"]) if row["target_id"] else None
        target = None
        if tid is not None and row["bearing_follow_deg"] != "":
            target = Person(track_id=tid, bbox=(0.0, 0.0, 1.0, 1.0))
        return StateOutput(
            state=state, target_id=tid, target=target, distance_m=_f(row["distance_m"]),
            watchdog_tripped=row["watchdog"] == "1",
            allow_linear=state is State.FOLLOWING,
            allow_angular=state in (State.FOLLOWING, State.WAITING),
            events=[])


@dataclass
class ReplayFrame:
    t: float
    frame_number: int
    state: str
    pose: RobotPose
    distance_m: Optional[float]
    bearing_deg: Optional[float]
    person_world: Optional[tuple[float, float]]
    trail: list[tuple[float, float]]
    active_crumb: Optional[tuple[float, float]]   # 正在追的點；None＝沒有路徑點可追（朝人或沒在控制）
    heading_err: Optional[float]
    linear: float
    angular: float
    logged_linear: float
    logged_angular: float
    logged_heading_err: Optional[float]


def _active_crumb(pose, trail, heading_err) -> Optional[tuple[float, float]]:
    """從控制器實際算出的 heading_err 反查它追的是哪個點，不重寫一次選點規則。"""
    if heading_err is None:
        return None
    for p in trail:
        gx, gy = world_to_body(pose, *p)
        if abs(math.atan2(gy, gx) - heading_err) < MATCH_TOL_RAD:
            return p
    return None


def replay(run: dict, config: Config, pipeline_cls=FollowPipeline) -> list[ReplayFrame]:
    """逐幀跑 pipeline.step()。config 決定模式與參數；輸入永遠是紀錄。"""
    odom = LoggedOdometry()
    sm = LoggedStateMachine()
    pipe = pipeline_cls(config=config, odometry=odom)
    pipe.state_machine = sm
    frames: list[ReplayFrame] = []
    for row in run["per_frame"]:
        t = float(row["t_rel_s"])
        fn = int(row["frame_number"])
        cmd = run["cmd_by_frame"].get(fn, {})
        odom.set(cmd, t)
        sm.row = row
        bf = _f(row["bearing_follow_deg"])
        dist = _f(row["distance_m"])
        tid = int(row["target_id"]) if row["target_id"] else None
        bearings = {tid: math.radians(bf)} if (tid is not None and bf is not None and dist is not None) else {}
        result = pipe.step(StepInput(now=t, persons=[], depth={}, frame=None, bearings=bearings))
        pose = odom.get_pose(t)
        trail = pipe.controller.trail.points
        diag = result.diagnostics.control
        following = result.state in (State.FOLLOWING, State.WAITING)
        heading = diag.heading_error_rad if (diag is not None and following) else None
        person_world = None
        if bearings and dist is not None:
            b = bearings[tid]
            person_world = body_to_world(pose, dist * math.cos(b), dist * math.sin(b))
        frames.append(ReplayFrame(
            t=t, frame_number=fn, state=row["state"], pose=pose, distance_m=dist, bearing_deg=bf,
            person_world=person_world, trail=trail, active_crumb=_active_crumb(pose, trail, heading),
            heading_err=heading, linear=result.command.linear_x, angular=result.command.angular_z,
            logged_linear=float(row["linear_x"]), logged_angular=float(row["angular_z"]),
            logged_heading_err=_f(row["heading_error_rad"])))
    return frames


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))] if sorted_vals else 0.0


def compare_to_log(frames: Sequence[ReplayFrame]) -> dict:
    """重播與實車紀錄的差。"""
    errs_w, errs_v, errs_h, worst = [], [], [], None
    for f in frames:
        ew = abs(f.angular - f.logged_angular)
        errs_w.append(ew)
        errs_v.append(abs(f.linear - f.logged_linear))
        if f.heading_err is not None and f.logged_heading_err is not None:
            errs_h.append(abs(f.heading_err - f.logged_heading_err))
        if worst is None or ew > worst[0]:
            worst = (ew, f.t, f.angular, f.logged_angular)
    sw, sv = sorted(errs_w), sorted(errs_v)
    return {
        "frames": len(frames),
        "angular_max_err": max(errs_w, default=0.0), "angular_p99_err": _quantile(sw, 0.99),
        "angular_frames_over_0.01": sum(e > 0.01 for e in errs_w),
        "linear_max_err": max(errs_v, default=0.0), "linear_p99_err": _quantile(sv, 0.99),
        "heading_max_err_rad": max(errs_h, default=0.0),
        "worst_angular": None if worst is None else
        {"t": worst[1], "replay": worst[2], "logged": worst[3], "err": worst[0]},
    }


def opposite_segments(frames: Sequence[ReplayFrame], min_s=0.5, min_w=0.02, min_bearing_deg=0.0,
                      use_logged=True) -> list[dict]:
    """FOLLOWING 中「要求的角速度」與「目標車體方位」正負相反、持續 ≥ min_s 秒的時段。"""
    segs, cur = [], None

    def close(c):
        if c is not None and c["t1"] - c["t0"] >= min_s:
            segs.append(c)

    for f in frames:
        w = f.logged_angular if use_logged else f.angular
        bad = (f.state == "FOLLOWING" and f.bearing_deg is not None and abs(w) >= min_w
               and abs(f.bearing_deg) >= min_bearing_deg and w * f.bearing_deg < 0)
        if bad:
            if cur is None:
                cur = {"t0": f.t, "t1": f.t, "peak_w": w, "peak_bearing": f.bearing_deg}
            cur["t1"] = f.t
            if abs(w) > abs(cur["peak_w"]):
                cur["peak_w"] = w
            if abs(f.bearing_deg) > abs(cur["peak_bearing"]):
                cur["peak_bearing"] = f.bearing_deg
        else:
            close(cur)
            cur = None
    close(cur)
    return segs


def write_replay_csv(frames: Sequence[ReplayFrame], path) -> None:
    fields = ["t_rel_s", "frame_number", "state", "odom_x", "odom_y", "odom_yaw", "distance_m", "bearing_deg",
              "person_wx", "person_wy", "trail_len", "crumb_wx", "crumb_wy", "crumb_body_x", "crumb_body_y",
              "heading_err_deg", "replay_angular", "logged_angular", "replay_linear", "logged_linear"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for f in frames:
            c = f.active_crumb
            cb = world_to_body(f.pose, *c) if c else (None, None)
            pw = f.person_world or (None, None)
            w.writerow([f"{f.t:.4f}", f.frame_number, f.state, f"{f.pose.x:.4f}", f"{f.pose.y:.4f}",
                        f"{f.pose.yaw:.5f}", f.distance_m, f.bearing_deg,
                        "" if pw[0] is None else f"{pw[0]:.4f}", "" if pw[1] is None else f"{pw[1]:.4f}",
                        len(f.trail), "" if not c else f"{c[0]:.4f}", "" if not c else f"{c[1]:.4f}",
                        "" if not c else f"{cb[0]:.4f}", "" if not c else f"{cb[1]:.4f}",
                        "" if f.heading_err is None else f"{math.degrees(f.heading_err):.3f}",
                        f"{f.angular:.5f}", f"{f.logged_angular:.5f}",
                        f"{f.linear:.5f}", f"{f.logged_linear:.5f}"])


# 俯視圖：預設色票 slot 1–3（通過 dataviz validate_palette），身分另有標記形狀與圖例，不只靠顏色
COLOR_CAR, COLOR_PERSON, COLOR_CRUMB = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"


def plot_segment(frames: Sequence[ReplayFrame], t0: float, t1: float, path, title: str,
                 pad_s: float = 4.0, snapshots: int = 4) -> None:
    """純座標俯視圖（不含影像）：t0–t1 取幾個時間點，各畫一張子圖。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt

    for name in ("Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "Droid Sans Fallback"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    window = [f for f in frames if t0 - pad_s <= f.t <= t1 + pad_s]
    inside = [f for f in frames if t0 <= f.t <= t1]
    if not inside:
        return
    picks = [inside[round(i * (len(inside) - 1) / max(1, snapshots - 1))] for i in range(snapshots)]
    xs, ys = [], []
    for f in window:
        xs.append(f.pose.x); ys.append(f.pose.y)
        if f.person_world:
            xs.append(f.person_world[0]); ys.append(f.person_world[1])
    for f in picks:
        for p in f.trail:
            xs.append(p[0]); ys.append(p[1])
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0) + 0.5
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    fig, axes = plt.subplots(1, snapshots, figsize=(4.2 * snapshots, 4.9), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, f in zip(axes[0], picks):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        before = [w for w in window if w.t <= f.t]
        ax.plot([w.pose.x for w in before], [w.pose.y for w in before], color=COLOR_CAR, lw=2,
                label="車的軌跡")
        people = [w.person_world for w in before if w.person_world and w.state == "FOLLOWING"]
        if people:
            ax.plot(*zip(*people), ".", color=COLOR_PERSON, ms=3, label="人的位置（紀錄）")
        if f.trail:
            ax.plot(*zip(*f.trail), "o", color=COLOR_CRUMB, ms=8, mec=SURFACE, mew=1, label="路徑點")
        ax.annotate("", xy=(f.pose.x + 0.35 * math.cos(f.pose.yaw), f.pose.y + 0.35 * math.sin(f.pose.yaw)),
                    xytext=(f.pose.x, f.pose.y), arrowprops=dict(arrowstyle="-|>", color=COLOR_CAR, lw=2))
        if f.person_world:
            ax.plot([f.pose.x, f.person_world[0]], [f.pose.y, f.person_world[1]], color=COLOR_PERSON,
                    lw=1, ls=":")
            ax.plot(*f.person_world, "D", color=COLOR_PERSON, ms=9, mec=SURFACE, mew=1, label="人（此刻）")
        if f.active_crumb:
            ax.plot([f.pose.x, f.active_crumb[0]], [f.pose.y, f.active_crumb[1]], color=COLOR_CRUMB, lw=1.5)
            ax.plot(*f.active_crumb, "*", color=COLOR_CRUMB, ms=18, mec=INK, mew=0.8, label="正在追的點")
        ax.set_xlim(cx - span / 2, cx + span / 2)
        ax.set_ylim(cy - span / 2, cy + span / 2)
        ax.set_aspect("equal")
        ax.set_xlabel("odom x (m)", color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ax.spines.values():
            s.set_color(GRID)
        bd = "—" if f.bearing_deg is None else f"{f.bearing_deg:+.0f}°"
        he = "朝人" if f.active_crumb is None else f"點{math.degrees(f.heading_err):+.0f}°"
        ax.set_title(f"t={f.t:.1f} {f.state}\n人{bd}  {he}  ω={f.logged_angular:+.2f}", fontsize=10, color=INK)
    axes[0][0].set_ylabel("odom y (m)；+y 為車起始的左方", color=MUTED)
    handles, labels = {}, []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), frameon=False,
               fontsize=9, labelcolor=MUTED)
    fig.suptitle(title, color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="沿路徑跟離線重播（用實車程式，輸入換成紀錄）")
    ap.add_argument("run_dir")
    ap.add_argument("--target-dist", type=float, required=True, help="這場的 TARGET_DIST_M（meta.json 沒記）")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--plot-dir", default=None, help="轉錯邊時段的俯視圖輸出資料夾")
    ap.add_argument("--min-w", type=float, default=0.02)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    run = load_run(args.run_dir)
    frames = replay(run, config_from_meta(run["meta"], args.target_dist))
    report = {"compare": compare_to_log(frames),
              "opposite_segments": opposite_segments(frames, min_w=args.min_w)}
    if args.out_csv:
        write_replay_csv(frames, args.out_csv)
    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(report["opposite_segments"], 1):
            plot_segment(frames, s["t0"], s["t1"], Path(args.plot_dir) / f"opposite_{i:02d}_t{s['t0']:.1f}.png",
                         f"轉錯邊時段 {i}：t={s['t0']:.1f}–{s['t1']:.1f} s")
    print(json.dumps(report, ensure_ascii=False, indent=None if args.json else 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
