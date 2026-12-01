"""tools/analysis 共用的小工具：repo 路徑防呆、關鍵點 CSV 讀取、per_frame.csv 讀取。

runtime 的判斷（手勢、朝向、品質）一律 import follow 的函式，這裡不重寫。
"""
from __future__ import annotations

import csv
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from follow.types import Person  # noqa: E402

KP_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
            "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
            "l_knee", "r_knee", "l_ankle", "r_ankle"]


class OutputInRepoError(RuntimeError):
    """輸出路徑落在 repo 裡。分析產出（尤其是人像圖）不可以進版控。"""


def check_output_path(path, repo_root: Path = REPO_ROOT) -> Path:
    """輸出路徑必須在 repo 外；在 repo 根目錄底下（含 repo 本身）就丟 OutputInRepoError。

    用 realpath 比較，symlink 繞進 repo 也擋得住。路徑還不存在也可以判斷。
    """
    p = Path(os.path.realpath(os.path.abspath(str(path))))
    root = Path(os.path.realpath(str(repo_root)))
    if p == root or root in p.parents:
        raise OutputInRepoError(
            f"輸出路徑 {p} 在 repo（{root}）底下。分析產出與人像圖只能寫到 repo 外，"
            f"例如 /home/user01/project/b0_recordings/analysis_*/")
    return p


def guarded_main(fn) -> int:
    """CLI 入口共用：OutputInRepoError 印出訊息並以 exit 2 結束。"""
    try:
        return fn()
    except OutputInRepoError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 2


def parse_tracks(spec: Optional[str]) -> Optional[set[str]]:
    """"1,11" → {"1", "11"}；None 或空字串 → None。"""
    if not spec:
        return None
    return {s.strip() for s in spec.split(",") if s.strip()}


def parse_windows(spec: Optional[str]) -> list[tuple[float, float]]:
    """"25-35,50-52" → [(25.0, 35.0), (50.0, 52.0)]。"""
    out = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out.append((float(a), float(b)))
    return out


# --- 關鍵點 CSV（keypoints_dump.py 的輸出）-----------------------------------------
def row_to_person(r: dict) -> Optional[Person]:
    if r["track_id"] == "":
        return None
    kp = None
    if r.get("nose_x", "") != "":
        kp = np.array([[float(r[f"{n}_x"]), float(r[f"{n}_y"]), float(r[f"{n}_c"])]
                       for n in KP_NAMES], dtype=np.float32)
    bbox = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
    conf = float(r["det_conf"]) if r.get("det_conf", "") != "" else 1.0
    return Person(track_id=int(r["track_id"]), bbox=bbox, conf=conf, keypoints=kp)


def load_kp_frames(path) -> list[tuple[float, int, dict[int, Person], dict[int, dict]]]:
    """回傳依幀排列的 [(t, frame_number, {tid: Person}, {tid: 原始列})]。

    每一幀至少一列（沒有人的幀 track_id 為空），所以沒人的幀也保留在時間軸上。
    """
    frames = []
    index = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            fn = int(r["frame_number"])
            if fn not in index:
                index[fn] = (float(r["t_rel_s"]), fn, {}, {})
                frames.append(index[fn])
            p = row_to_person(r)
            if p is not None:
                index[fn][2][p.track_id] = p
                index[fn][3][p.track_id] = r
    return frames


# --- runner 的 per_frame.csv -------------------------------------------------------
def load_rows(path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def frame_durations(ts: list[float]) -> list[float]:
    """每一幀代表到下一幀為止的時間；最後一幀用中位數幀間隔。"""
    if not ts:
        return []
    d = [b - a for a, b in zip(ts, ts[1:])]
    d.append(statistics.median(d) if d else 0.0)
    return d


def is_moving(r: dict) -> bool:
    return float(r["linear_x"]) != 0.0 or float(r["angular_z"]) != 0.0


def events_of(r: dict) -> list[str]:
    return [e for e in (r.get("events") or "").split(" | ") if e]


def merge_intervals(ts: Iterable[float], dts: Iterable[float], mask: Iterable[bool],
                    gap: float = 0.2) -> list[tuple[float, float, float]]:
    """把 mask 為真的幀合成 (起, 訖, 長度) 區間；兩段間隔 <= gap 秒就合併。"""
    out: list[list[float]] = []
    for t, d, m in zip(ts, dts, mask):
        if not m:
            continue
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t + d
        else:
            out.append([t, t + d])
    return [(round(a, 3), round(b, 3), round(b - a, 3)) for a, b in out]
