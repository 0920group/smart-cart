"""執行入口：把一個影像來源接到 follow/ 的管線上，逐幀取得決策。

錄影與即時相機共用同一條管線：差別只在 FrameSource 的實作，來源以外的
每一段都是 follow/ 既有的模組。這個檔案只做組裝，不重新實作偵測、追蹤、
ReID、深度取樣、狀態機或控制的任何邏輯。

    python3 -m follow.runner --bag rec.db3 --out-dir out/ [--enroll-windows 13-20,23-29]
    python3 -m follow.runner --live --out-dir out/

pyrealsense2 / ultralytics / cv2 一律延遲載入，所以在沒有相機、沒有 SDK
的環境裡仍然可以 import 這個模組並測試組裝邏輯。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, Optional, Protocol, Sequence

import numpy as np

from .config import Config, load_config
from .control import bearing_from_bbox
from .depth import DepthSampler
from .geometry import CameraExtrinsics, CameraIntrinsics, camera_point_to_body
from .lidar_track import HANDOFF_FIELDS
from .blind import BLIND_FIELDS
from .local_planner import AVOID_FIELDS, avoid_row
from .search_center import CENTER_FIELDS
from .tierb import TIERB_FIELDS
from .los import LOS_FIELDS, los_row
from .search import SEARCH_FIELDS
from .state_machine import REID_DEBUG_FIELDS
from .persist import FrameRowStreamer, write_partial_meta
from .unstick import UNSTICK_FIELDS
from .pipeline import FollowPipeline
from .types import State, StepInput

# 與 tools/reid_eval 相同的慣例。follow/ 不反向依賴 tools/，所以路徑推導
# 在這裡重寫一次；真正的 encoder 仍然是 follow.reid.ReidEncoder 本身。
REID_ONNX_RELPATH = Path("models") / "osnet_x0_25_reid.onnx"
LIVE_WIDTH, LIVE_HEIGHT, LIVE_FPS = 1280, 720, 30
LIVE_FIRST_FRAME_TIMEOUT_S = 5.0
PLAYBACK_WRAP_TOL_S = 1e-3

# --record-bag：實車同步錄原始串流（預設關閉）
RECORD_BAG_NAME = "raw.db3"          # 本機 librealsense 只寫得出 .db3（CLAUDE.md）
RECORD_BAG_MIN_FREE_GB = 30.0
RECORD_BAG_DEFAULT_MAX_S = 180.0
DEFAULT_B0_REC = "/home/user01/project/b0_recordings"

# --dry-cmd：速度指令改發到這裡，車上的 guard 不訂閱它，所以不會送到底盤
DEFAULT_CMD_TOPIC = "/follow/cmd_vel"
DRY_CMD_TOPIC = "/follow/dry_cmd_vel"
DRY_CMD_BANNER = "⚠️  乾跑模式：指令不會送到底盤（速度指令改發到 " + DRY_CMD_TOPIC + "，車子不會動）"

CSV_FIELDS = [
    "t_rel_s", "frame_number", "n_persons", "track_ids", "target_id", "state",
    "watchdog", "reid_kind", "reid_decision", "reid_reason", "reid_score",
    "reid_threshold", "gallery_size", "reid_candidates_scored",
    "distance_m", "depth_raw_m", "depth_roi_type", "depth_reason",
    "depth_valid_ratio", "depth_stddev",
    "bearing_follow_deg", "bearing_atan_deg", "bearing_diff_deg",
    "linear_x", "angular_z", "heading_error_rad", "wait_mode",
    "guard_flagged_ids", "guard_codes", "events", "transition", "enrolled_this_frame",
]


class RunnerError(RuntimeError):
    """來源開不起來、或收不到影像。訊息要足以指出是哪一種。"""


# ---------------------------------------------------------------------------
# --ros2 的結束流程
# ---------------------------------------------------------------------------
# 任何結束方式都先連送零速度，再寫檔，最後才關閉 node 與 rclpy context
STOP_ZERO_COUNT = 5
STOP_ZERO_INTERVAL_S = 0.02
SIGNAL_EXIT_CODES = {"SIGINT": 130, "SIGTERM": 143}


class StopSignal(KeyboardInterrupt):
    """--ros2：SIGINT／SIGTERM 都轉成這個例外，走同一條收尾流程（Ctrl+C 原本的路）。"""

    def __init__(self, signame: str):
        super().__init__(signame)
        self.signame = signame


class StopSignals:
    """--ros2 才安裝：SIGINT／SIGTERM 丟 StopSignal；收尾期間改成只印出、不打斷收尾。

    只能在主執行緒安裝（signal.signal 的限制）；不在主執行緒時什麼都不做。
    """

    SIGNALS = (signal.SIGINT, signal.SIGTERM)

    def __init__(self):
        self._previous: dict = {}

    def install(self) -> "StopSignals":
        if threading.current_thread() is not threading.main_thread():
            return self

        def stop(signum, _frame):
            raise StopSignal(signal.Signals(signum).name)

        for sig in self.SIGNALS:
            self._previous[sig] = signal.signal(sig, stop)
        return self

    def hold(self) -> None:
        if not self._previous:
            return

        def ignore(signum, _frame):
            print(f"  收尾中，忽略 {signal.Signals(signum).name}（要強制結束請用 kill -9）",
                  file=sys.stderr)

        for sig in self.SIGNALS:
            signal.signal(sig, ignore)

    def restore(self) -> None:
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        self._previous = {}


def shutdown_step(name: str, fn, errors: list[str]):
    """收尾的一步：失敗只印到 stderr 並記進 errors，不阻止後面的步驟。"""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - 任何一步失敗都不能讓車停不下來或檔案寫不出來
        msg = f"{name}: {exc!r}"
        errors.append(msg)
        print(f"錯誤：收尾步驟失敗 {msg}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# 影像來源
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float


@dataclass(frozen=True)
class SourceFrame:
    """一拍的輸入：時間、彩色影像、對齊到彩色的深度（公尺）、彩色內參。"""

    now: float
    color_bgr: np.ndarray
    depth_m: np.ndarray
    intrinsics: Intrinsics
    frame_number: int = 0


class FrameSource(Protocol):
    """每次給一拍；播放結束時 read() 回 None，finished 轉 True。"""

    def read(self) -> Optional[SourceFrame]: ...

    @property
    def finished(self) -> bool: ...

    def close(self) -> None: ...


def frames(source: FrameSource, max_seconds: Optional[float] = None) -> Iterator[SourceFrame]:
    """把 FrameSource 轉成 iterator，讓呼叫端不必自己寫迴圈終止條件。

    max_seconds 對錄影與即時來源用同一條規則：這一拍的相對彩色幀時間
    （frame.now，ColourClock 算出來的）超過它就停，這一拍不送出。與
    RecordedSource.read() 內建的判斷相同，所以錄影來源在這裡永遠不會先觸發。
    """
    while True:
        frame = source.read()
        if frame is None:
            return
        if max_seconds is not None and frame.now > max_seconds:
            return
        yield frame


class TimestampWentBackward(RunnerError):
    """彩色幀的時間戳往回跳。這代表來源有問題，runner 不自行處理，直接停。"""


def is_repeat_frame(frame_number: int, previous_frame_number: Optional[int]) -> bool:
    """同一張彩色幀被送出第二次。

    錄製時 syncer 會把同一張幀配進多個 frameset，重播就會看到連續兩拍是同一張
    影像。那種幀不該再送進 pipeline.step()：影像沒變，但狀態機、guards 與
    DepthSampler 都會把它當成新的一拍。
    """
    return previous_frame_number is not None and frame_number == previous_frame_number


def relative_seconds(timestamp_ms: float, first_timestamp_ms: float) -> float:
    """把幀時間戳（毫秒）換成以第一張彩色幀為 0 的秒數。"""
    return (timestamp_ms - first_timestamp_ms) / 1000.0


class ColourClock:
    """時間軸只由彩色幀自己的時間戳決定，不看播放位置、不看牆鐘。

    錄影與即時相機共用同一套規則：重複的彩色 frame number 直接略過，
    時間戳倒退則丟 TimestampWentBackward。
    """

    def __init__(self):
        self.first_ms: Optional[float] = None
        self.last_ms: Optional[float] = None
        self.last_frame_number: Optional[int] = None
        self.repeated_frames = 0
        self.accepted_frames = 0

    def observe(self, frame_number: int, timestamp_ms: float) -> Optional[float]:
        """回傳這一拍的相對秒數；重複幀回 None（只計數，不往下送）。"""
        if is_repeat_frame(frame_number, self.last_frame_number):
            self.repeated_frames += 1
            return None
        if self.last_ms is not None and timestamp_ms < self.last_ms:
            raise TimestampWentBackward(
                f"彩色幀時間戳倒退：frame {self.last_frame_number} 的 "
                f"{self.last_ms:.3f} ms → frame {frame_number} 的 {timestamp_ms:.3f} ms"
                f"（倒退 {self.last_ms - timestamp_ms:.3f} ms）"
            )
        if self.first_ms is None:
            self.first_ms = timestamp_ms
        self.last_ms = timestamp_ms
        self.last_frame_number = frame_number
        self.accepted_frames += 1
        return relative_seconds(timestamp_ms, self.first_ms)


def position_wrapped(last_pos_s: Optional[float], pos_s: float,
                     tol_s: float = PLAYBACK_WRAP_TOL_S) -> bool:
    """playback.get_position() 在最後一幀會回繞到 ~0，代表播放已結束。

    時間軸現在由 ColourClock 從彩色幀時間戳決定，播放位置只用來判斷結束。
    """
    return last_pos_s is not None and pos_s < last_pos_s - tol_s


def _load_rs():
    import pyrealsense2 as rs  # noqa: PLC0415 - lazy: 測試環境不需要 SDK

    return rs


def _to_bgr(color_frame) -> np.ndarray:
    import cv2  # noqa: PLC0415 - lazy

    img = np.asanyarray(color_frame.get_data())
    if "rgb8" in str(color_frame.get_profile().format()):
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img.copy()


def _intrinsics_of(video_stream_profile) -> Intrinsics:
    i = video_stream_profile.get_intrinsics()
    return Intrinsics(width=i.width, height=i.height, fx=i.fx, fy=i.fy, ppx=i.ppx, ppy=i.ppy)


class RecordedSource:
    """從 .db3 錄影播放，非即時，深度以 rs.align 對齊到彩色。

    重複的時間戳照舊保留、不去重：那是錄製時 syncer 的產物，去重會改變
    餵給 follow/ 的節奏，而本來的目的是重現真實輸入。
    """

    def __init__(self, bag_path: str, max_seconds: Optional[float] = None):
        rs = _load_rs()
        self._rs = rs
        cfg = rs.config()
        cfg.enable_device_from_file(str(bag_path), repeat_playback=False)
        self._pipeline = rs.pipeline()
        try:
            profile = self._pipeline.start(cfg)
        except RuntimeError as exc:
            raise RunnerError(f"無法開啟錄影檔 {bag_path}：{exc}") from exc
        self._playback = profile.get_device().as_playback()
        self._playback.set_real_time(False)
        self._align = rs.align(rs.stream.color)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.intrinsics = _intrinsics_of(
            profile.get_stream(rs.stream.color).as_video_stream_profile()
        )
        self.max_seconds = max_seconds
        self.clock = ColourClock()
        self.timestamp_domain: Optional[str] = None
        self.wrapped = False
        self._last_pos: Optional[float] = None
        self._finished = False

    @property
    def finished(self) -> bool:
        return self._finished

    def read(self) -> Optional[SourceFrame]:
        while not self._finished:
            try:
                fs = self._pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                self._finished = True
                return None
            pos = self._playback.get_position() / 1e9
            if position_wrapped(self._last_pos, pos):
                self.wrapped = True
                self._finished = True
                return None
            self._last_pos = pos
            aligned = self._align.process(fs)
            color = aligned.get_color_frame()
            depth = aligned.get_depth_frame()
            if not color:
                continue
            if self.timestamp_domain is None:
                self.timestamp_domain = str(color.get_frame_timestamp_domain())
            now = self.clock.observe(color.get_frame_number(), color.get_timestamp())
            if now is None:          # 同一張彩色幀又送了一次，只計數，不往下送
                continue
            if self.max_seconds is not None and now > self.max_seconds:
                self._finished = True
                return None
            img = _to_bgr(color)
            depth_m = (
                np.asanyarray(depth.get_data()).astype(np.float32) * self.depth_scale
                if depth
                else np.zeros(img.shape[:2], np.float32)
            )
            return SourceFrame(now=now, color_bgr=img, depth_m=depth_m,
                               intrinsics=self.intrinsics,
                               frame_number=color.get_frame_number())
        return None

    def close(self) -> None:
        if not self._finished:
            self._finished = True
        try:
            self._pipeline.stop()
        except RuntimeError:
            pass


class LiveRealSenseSource:
    """實體 D435：1280x720@30 的 color + depth，深度以 rs.align 對齊到彩色。

    開串流失敗、或在 first_frame_timeout_s 內收不到第一幀，都會丟 RunnerError
    並結束，不會無限等待。
    """

    def __init__(self, width: int = LIVE_WIDTH, height: int = LIVE_HEIGHT,
                 fps: int = LIVE_FPS,
                 first_frame_timeout_s: float = LIVE_FIRST_FRAME_TIMEOUT_S,
                 record_path: Optional[str] = None, record_max_s: Optional[float] = None):
        """record_path（--record-bag）：同一條 pipeline 用 librealsense 的
        config.enable_record_to_file 把原始 color＋depth 錄成 .db3；彩色幀時間超過
        record_max_s 就 recorder.pause()，串流與跟隨照常。None（預設）時與加入錄製之前完全相同。"""
        rs = _load_rs()
        self._rs = rs
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.record_path = record_path
        self.record_max_s = record_max_s
        self.record_paused_at: Optional[float] = None
        self.record_error: Optional[str] = None
        self._recorder = None
        if record_path is not None:
            cfg.enable_record_to_file(str(record_path))
        self._pipeline = rs.pipeline()
        try:
            profile = self._pipeline.start(cfg)
        except RuntimeError as exc:
            raise RunnerError(
                f"無法開啟 RealSense 串流（{width}x{height}@{fps}）：{exc}"
            ) from exc
        if record_path is not None:
            try:
                self._recorder = profile.get_device().as_recorder()
            except Exception as exc:  # noqa: BLE001 - 拿不到 recorder 只影響時間上限，不影響跟隨
                self.record_error = f"as_recorder: {exc!r}"
        self._align = rs.align(rs.stream.color)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.intrinsics = _intrinsics_of(
            profile.get_stream(rs.stream.color).as_video_stream_profile()
        )
        self.first_frame_timeout_s = first_frame_timeout_s
        self.clock = ColourClock()
        self.timestamp_domain: Optional[str] = None
        self._started = False
        self._finished = False

    @property
    def finished(self) -> bool:
        return self._finished

    def read(self) -> Optional[SourceFrame]:
        while not self._finished:
            timeout_ms = (2000 if self._started
                          else int(self.first_frame_timeout_s * 1000))
            try:
                fs = self._pipeline.wait_for_frames(timeout_ms=timeout_ms)
            except RuntimeError as exc:
                self._finished = True
                if not self._started:
                    raise RunnerError(
                        f"{self.first_frame_timeout_s:.0f} 秒內收不到第一幀影像：{exc}"
                    ) from exc
                return None
            aligned = self._align.process(fs)
            color = aligned.get_color_frame()
            depth = aligned.get_depth_frame()
            if not color:
                continue
            self._started = True
            if self.timestamp_domain is None:
                self.timestamp_domain = str(color.get_frame_timestamp_domain())
            # 與錄影同一套規則：時間軸取自彩色幀自己的時間戳，重複幀略過
            now = self.clock.observe(color.get_frame_number(), color.get_timestamp())
            if now is None:
                continue
            if self.record_path is not None:
                self._maybe_pause_recording(now)
            img = _to_bgr(color)
            depth_m = (
                np.asanyarray(depth.get_data()).astype(np.float32) * self.depth_scale
                if depth
                else np.zeros(img.shape[:2], np.float32)
            )
            return SourceFrame(now=now, color_bgr=img, depth_m=depth_m,
                               intrinsics=self.intrinsics,
                               frame_number=color.get_frame_number())
        return None

    def _maybe_pause_recording(self, now: float) -> None:
        """時間上限到了就暫停錄製（只做一次）；失敗只記錄，不影響跟隨。"""
        if (self.record_max_s is None or self.record_paused_at is not None
                or now < self.record_max_s):
            return
        self.record_paused_at = now
        if self._recorder is None:
            return
        try:
            self._recorder.pause()
        except Exception as exc:  # noqa: BLE001
            self.record_error = f"pause: {exc!r}"

    def record_stats(self) -> dict:
        return {"path": self.record_path, "max_s": self.record_max_s,
                "paused_at_s": self.record_paused_at, "error": self.record_error}

    def close(self) -> None:
        self._finished = True
        try:
            self._pipeline.stop()
        except RuntimeError:
            pass


class FrameNumberFilter:
    """--only-frames（疊圖影片工具用，預設關閉）：包住錄影來源，只送出 frame_number 在 keep 裡的幀，
    並把時間軸歸零到第一個保留的幀，重現實車當時實際處理過的幀序列與 t_rel_s。

    實車的主迴圈約 20 Hz，raw.db3 卻錄下全部 30 fps；不過濾時追蹤器看到的幀較多，ID 與狀態會和車上不同。"""

    def __init__(self, source, keep):
        self._source = source
        self._keep = frozenset(int(k) for k in keep)
        self._t0: Optional[float] = None
        self.skipped = 0

    def __getattr__(self, name):            # intrinsics、depth_scale、clock… 照原來源
        return getattr(self._source, name)

    @property
    def finished(self) -> bool:
        return self._source.finished

    def read(self) -> Optional[SourceFrame]:
        while True:
            frame = self._source.read()
            if frame is None:
                return None
            if frame.frame_number not in self._keep:
                self.skipped += 1
                continue
            if self._t0 is None:
                self._t0 = frame.now
            return replace(frame, now=frame.now - self._t0)

    def close(self) -> None:
        self._source.close()


def read_frame_numbers(per_frame_csv: str) -> list[int]:
    """--only-frames：per_frame.csv 的 frame_number 欄。"""
    with open(per_frame_csv, newline="") as fh:
        return [int(r["frame_number"]) for r in csv.DictReader(fh) if r.get("frame_number", "").strip()]


class OverlayDump:
    """--overlay-dump（疊圖影片工具用，預設關閉）：每幀一行 JSON，記下所有偵測（追蹤 ID、框、
    信心、17 個關鍵點）、目標 ID 與狀態。只讀取 pipeline 的輸出，不影響決策與 per_frame.csv。"""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._fh = open(path, "w")
        self.lines = 0

    def write(self, frame, persons, result) -> None:
        def person(p):
            kp = None if p.keypoints is None else [[round(float(v), 2) for v in row]
                                                    for row in np.asarray(p.keypoints)]
            return {"id": p.track_id, "bbox": [round(float(v), 2) for v in p.bbox],
                    "conf": round(float(p.conf), 4), "kp": kp}
        reid = result.diagnostics.reid if result.diagnostics is not None else None
        rec = {"t": round(float(frame.now), 4), "frame_number": int(frame.frame_number),
               "state": result.state.value, "target_id": result.target_id,
               "target_bbox": None if result.target is None else [round(float(v), 2) for v in result.target.bbox],
               "reid_score": None if (reid is None or reid.score is None) else round(float(reid.score), 6),
               "persons": [person(p) for p in persons]}
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.lines += 1

    def close(self) -> None:
        self._fh.close()


def plan_record_bag(out_dir: str, b0_rec: Optional[str] = None,
                    min_free_gb: float = RECORD_BAG_MIN_FREE_GB,
                    disk_usage=None) -> tuple[Optional[str], Optional[str]]:
    """--record-bag 的錄製路徑。回傳 (路徑, None)，或 (None, 拒絕原因)。

    拒絕時跟隨照常，只是不錄：輸出目錄不在 $B0_REC 之下、或該磁碟可用空間 < min_free_gb。
    """
    import shutil  # noqa: PLC0415

    root = os.path.realpath(b0_rec or os.environ.get("B0_REC") or DEFAULT_B0_REC)
    out = os.path.realpath(out_dir)
    if out != root and not out.startswith(root + os.sep):
        return None, f"輸出目錄 {out} 不在 $B0_REC（{root}）之下"
    probe = out
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    free_gb = (disk_usage or shutil.disk_usage)(probe).free / 1e9
    if free_gb < min_free_gb:
        return None, f"{probe} 可用空間 {free_gb:.1f} GB < {min_free_gb:g} GB"
    return os.path.join(out_dir, RECORD_BAG_NAME), None


# ---------------------------------------------------------------------------
# 模型路徑注入
# ---------------------------------------------------------------------------
def resolve_reid_onnx(explicit: Optional[str] = None) -> Path:
    """--reid-onnx 優先；沒給就從 FOLLOW_ASSETS 推導，慣例與 tools/reid_eval 相同。"""
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise RunnerError(f"找不到 ReID 模型檔案: {path}")
        return path
    follow_assets = os.environ.get("FOLLOW_ASSETS", "").strip()
    if not follow_assets:
        raise RunnerError(
            "未指定 --reid-onnx，且環境變數 FOLLOW_ASSETS 未設定。"
            "請擇一提供 ReID 模型的位置。"
        )
    path = Path(follow_assets) / REID_ONNX_RELPATH
    if not path.exists():
        raise RunnerError(f"找不到 ReID 模型檔案: {path}")
    return path


def build_scorer(reid_onnx: Path, config: Config):
    from .reid import ReidEncoder, build_gallery_scorer  # noqa: PLC0415 - onnxruntime 延遲載入

    return build_gallery_scorer(ReidEncoder(reid_onnx), config)


def build_perception(detector: str, conf: float = 0.25):
    from .perception import Perception  # noqa: PLC0415 - ultralytics 延遲載入

    return Perception(detector, conf=conf)


# ---------------------------------------------------------------------------
# 建檔時段
# ---------------------------------------------------------------------------
def parse_windows(spec: str) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for chunk in (spec or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        start, _, end = chunk.partition("-")
        out.append((float(start), float(end)))
    return out


def in_windows(t: float, windows: Sequence[tuple[float, float]]) -> bool:
    return any(a <= t <= b for a, b in windows)


# ---------------------------------------------------------------------------
# 主迴圈：純組裝
# ---------------------------------------------------------------------------
def run(source, perception, sampler, pipeline, scorer, config,
        windows=(), enroll_interval_s: Optional[float] = None,
        bearing_intrinsics: Optional[CameraIntrinsics] = None,
        max_seconds: Optional[float] = None,
        rows: Optional[list[dict]] = None,
        on_step=None, on_frame=None, on_row=None, pre_step=None, post_step=None,
        on_detail=None) -> list[dict]:
    """逐幀跑完一個來源，回傳每一幀一列的紀錄。

    建檔：時段內每隔 enroll_interval_s 用 follow/ 自己的 scorer.enroll() 加一張，
    時段外不主動建檔。follow/ 在跟隨途中本來就會自動補樣本（每次週期性 verify
    通過就 enroll 一次），這裡不阻止，照它原本的邏輯跑。
    """
    if enroll_interval_s is None:
        enroll_interval_s = config.verify_interval_s
    # 呼叫端可以傳自己的 list 進來：中途被 Ctrl+C 打斷時，已經處理完的幀還在裡面。
    if rows is None:
        rows = []
    next_enroll = -math.inf
    extrinsics = CameraExtrinsics.from_config(config)
    use_extrinsics = not extrinsics.is_identity
    yaw_rad = math.radians(extrinsics.yaw_deg)

    for frame in frames(source, max_seconds):
        t = frame.now
        img = frame.color_bgr
        intr = frame.intrinsics

        persons = perception.process(img)
        if on_frame is not None:         # --save-video：只排進佇列，不等待
            on_frame(frame, persons)
        depths = {}
        bearings = {}
        for person in persons:
            if person.track_id is None:
                continue
            measurement = sampler.sample(frame.depth_m, person, t)
            if measurement.distance_m is None:
                continue
            if use_extrinsics and measurement.anchor is not None:
                # 相機外參：深度 ROI 中心反投影、依仰角轉水平、平移到 base_footprint，
                # 距離與方位角都換成地面座標（follow.geometry.camera_point_to_body）。
                u, v = measurement.anchor
                xr, yr = camera_point_to_body(u, v, measurement.distance_m, intr.fx, intr.fy,
                                              intr.ppx, intr.ppy, extrinsics)
                depths[person.track_id] = math.hypot(xr, yr)
                bearings[person.track_id] = math.atan2(yr, xr)
            else:
                depths[person.track_id] = measurement.distance_m
                if use_extrinsics:
                    # 外參啟用但沒有深度錨點：方位角仍要換到機器人座標（加上 yaw）。
                    # yaw = 0 時這個值與控制器自己由 bbox 算的方位角相同。
                    bearings[person.track_id] = (bearing_from_bbox(person, config, bearing_intrinsics)
                                                 + yaw_rad)

        # web link（FOLLOW_WEB_LINK，預設關閉）：step 之前套用網頁指令，事件併進這一幀
        web_events = pre_step(t) if pre_step is not None else None
        result = pipeline.step(StepInput(now=t, persons=persons, depth=depths, frame=img,
                                         bearings=bearings))
        if web_events:
            result.events.extend(web_events)
        diag = result.diagnostics
        if on_step is not None:          # --ros2：每處理完一幀就發布一次
            on_step(result, frame.frame_number)
        if post_step is not None:        # web link：更新快照，不影響決策
            post_step(result)
        print_operator_notice(diag, None if result.target is None else result.target.track_id)

        enrolled = 0
        if (windows and in_windows(t, windows) and result.target is not None
                and result.state in (State.FOLLOWING, State.WAITING) and t >= next_enroll):
            if scorer is not None and scorer.enroll(img, result.target, source="window"):
                enrolled = 1
                next_enroll = t + enroll_interval_s

        bearing_follow = bearing_atan = None
        if result.target is not None:
            # 與控制器用的是同一組內參，CSV 才反映真正被拿去控制的角度；啟用外參時
            # 控制器用的是地面方位角
            if result.target.track_id in bearings:
                bearing_follow = math.degrees(bearings[result.target.track_id])
            else:
                bearing_follow = math.degrees(
                    bearing_from_bbox(result.target, config, bearing_intrinsics))
            cx, _ = result.target.center
            bearing_atan = -math.degrees(math.atan((cx - intr.ppx) / intr.fx))

        rows.append(_row(t, frame, persons, result, diag,
                         bearing_follow, bearing_atan, enrolled))
        if getattr(pipeline, "los", None) is not None:
            rows[-1].update(los_row(pipeline.los_decision))
        if getattr(pipeline, "unstick", None) is not None:
            rows[-1]["unstick_active"] = int(pipeline.unstick_active)
        if getattr(pipeline, "search", None) is not None:
            rows[-1].update(pipeline.search_row(t))
        if getattr(getattr(pipeline, "config", None), "log_reid_debug", False):
            rows[-1].update(pipeline.state_machine.reid_debug_row())
        av = getattr(pipeline, "avoid", None)
        if av is not None:
            d = pipeline.avoid_decision
            rows[-1].update(avoid_row(d, None if d is None else av.last_scan_age))
        if getattr(pipeline, "blind", None) is not None:
            rows[-1].update(pipeline.blind_row())
        if getattr(pipeline, "center", None) is not None:
            rows[-1].update(pipeline.center.row())
        if getattr(pipeline, "tierb", None) is not None:
            rows[-1].update(pipeline.tierb_row())
        h = getattr(pipeline, "handoff", None)
        if h is not None:
            rows[-1].update({"handoff_active": int(h.active), "handoff_reason": h.reason,
                             "handoff_x": "" if h.pos is None else f"{h.pos[0]:.3f}",
                             "handoff_y": "" if h.pos is None else f"{h.pos[1]:.3f}"})
        if on_row is not None:           # --persist-logs：邊跑邊寫，不等待
            on_row(rows[-1])
        if on_detail is not None:        # --overlay-dump：只讀取結果，不影響決策
            on_detail(frame, persons, result)
    return rows


def operator_notice(transition, target_id) -> Optional[str]:
    """給現場看的單行提示：綁定成功與建檔完成。其他轉換回 None。只讀狀態轉換，不影響任何決策。"""
    reason = getattr(getattr(transition, "reason", None), "value", None)
    if reason == "BIND_SUCCESS":
        tail = ("，請原地慢慢轉一圈" if getattr(transition, "to_state", None) == State.ENROLLING.value
                else "，可以開始走")
        return f"==== 已綁定 track {target_id}{tail} ===="
    if reason == "ENROLL_DONE":
        return "==== 建檔完成，可以開始走 ===="
    return None


def print_operator_notice(diag, target_id) -> None:
    """只寫 stdout；寫不出去（管線斷了、編碼不支援）也不能影響跟隨。"""
    try:
        line = operator_notice(getattr(diag, "transition", None), target_id)
        if line is not None:
            print(line, flush=True)
    except Exception:  # noqa: BLE001 - 提示失敗一律忽略
        pass


def _row(t, frame, persons, result, diag, bearing_follow, bearing_atan, enrolled) -> dict:
    reid = diag.reid
    depth = diag.depth
    control = diag.control
    flagged = [g for g in (diag.guards or []) if not g.ok]
    return {
        "t_rel_s": f"{t:.4f}",
        "frame_number": frame.frame_number,
        "n_persons": len(persons),
        "track_ids": " ".join(str(p.track_id) for p in persons if p.track_id is not None),
        "target_id": "" if result.target_id is None else result.target_id,
        "state": result.state.value,
        "watchdog": int(result.watchdog_tripped),
        "reid_kind": "" if reid is None else reid.kind,
        "reid_decision": "" if reid is None else reid.decision.value,
        "reid_reason": "" if reid is None else reid.reason.value,
        "reid_score": "" if (reid is None or reid.score is None) else f"{reid.score:.6f}",
        "reid_threshold": "" if (reid is None or reid.threshold is None) else reid.threshold,
        "gallery_size": "" if reid is None else reid.gallery_size,
        "reid_candidates_scored": "" if reid is None else reid.candidates_scored,
        "distance_m": "" if result.distance_m is None else f"{result.distance_m:.4f}",
        "depth_raw_m": ("" if (depth is None or depth.raw_distance_m is None)
                        else f"{depth.raw_distance_m:.4f}"),
        "depth_roi_type": "" if depth is None else (depth.roi_type or ""),
        "depth_reason": "" if depth is None else depth.reason.value,
        "depth_valid_ratio": ("" if (depth is None or depth.valid_ratio is None)
                              else f"{depth.valid_ratio:.4f}"),
        "depth_stddev": ("" if (depth is None or depth.depth_stddev is None)
                         else f"{depth.depth_stddev:.4f}"),
        "bearing_follow_deg": "" if bearing_follow is None else f"{bearing_follow:.4f}",
        "bearing_atan_deg": "" if bearing_atan is None else f"{bearing_atan:.4f}",
        "bearing_diff_deg": ("" if bearing_follow is None
                             else f"{bearing_follow - bearing_atan:.4f}"),
        "linear_x": f"{result.command.linear_x:.5f}",
        "angular_z": f"{result.command.angular_z:.5f}",
        "heading_error_rad": ("" if (control is None or control.heading_error_rad is None)
                              else f"{control.heading_error_rad:.5f}"),
        "wait_mode": "" if control is None else int(control.wait_mode),
        "guard_flagged_ids": " ".join(str(g.track_id) for g in flagged),
        "guard_codes": " ".join(c for g in flagged for c in g.codes),
        "events": " | ".join(result.events),
        "transition": ("" if diag.transition is None
                       else f"{diag.transition.from_state}->{diag.transition.to_state}"
                            f":{diag.transition.reason.value}"),
        "enrolled_this_frame": enrolled,
    }


CONFIG_ENV_NAMES = ("TARGET_DIST_M", "KP_LINEAR", "KP_ANGULAR", "CONTROL_MODE", "LOOKAHEAD_M", "BREADCRUMB_STRICT",
                    "BREADCRUMB_LOS", "PERSIST_LOGS", "MAX_LINEAR_MS", "MAX_ANGULAR_RADS", "WAIT_ENTER_DIST_M",
                    "WAIT_EXIT_DIST_M", "CAMERA_PITCH_DEG", "CAMERA_HEIGHT_M", "CAMERA_FORWARD_M", "CAMERA_LATERAL_M",
                    "CAMERA_YAW_DEG", "LOST_CONTINUE_TRAIL", "LOST_SEARCH_ROTATE", "FOLLOW_SEARCH",
                    "CLOSE_TRUNC_TOLERANT", "REACQ_SAME_TRACK_THRESH", "LOG_REID_DEBUG", "FOLLOW_AVOID",
                    "FOLLOW_AVOID_BLIND", "SEARCH_CENTER")


def config_override_note(args, environ) -> str:
    """啟動時那行 config 後面的括號：命令列與環境變數改了什麼；都沒改才是空字串（印「全部用預設值」）。"""
    notes = [note for flag, note in ((args.gallery_mode, "gallery_mode 由 --gallery-mode 指定"),
                                     (args.bind_rule, "bind_rule 由 --bind-rule 指定"),
                                     (args.no_enroll_phase or None, "enroll_phase 由 --no-enroll-phase 關閉"))
             if flag is not None]
    env = [f"{n}={environ[n]}" for n in CONFIG_ENV_NAMES if n in environ]
    if env:
        notes.append("環境變數 " + " ".join(env))
    return f"（{'；'.join(notes)}）" if notes else ""


def control_config_fields(config) -> dict:
    """meta.json config 區塊補記、meta.partial.json 也用的主要控制參數。"""
    return {"target_dist_m": config.target_dist_m, "kp_linear": config.kp_linear, "kp_angular": config.kp_angular,
            "wait_enter_dist_m": config.wait_enter_dist_m, "wait_exit_dist_m": config.wait_exit_dist_m,
            "max_linear_accel_ms2": config.max_linear_accel_ms2, "max_angular_accel_rads2": config.max_angular_accel_rads2,
            "waypoint_reached_m": config.waypoint_reached_m, "breadcrumb_min_spacing_m": config.breadcrumb_min_spacing_m,
            "control_mode": config.control_mode, "breadcrumb_strict": config.breadcrumb_strict,
            "breadcrumb_los": config.breadcrumb_los, "lookahead_m": config.lookahead_m,
            "max_linear_ms": config.max_linear_ms, "max_angular_rads": config.max_angular_rads,
            "camera_pitch_deg": config.camera_pitch_deg, "camera_height_m": config.camera_height_m,
            "camera_forward_m": config.camera_forward_m, "camera_lateral_m": config.camera_lateral_m,
            "camera_yaw_deg": config.camera_yaw_deg}


def start_web_link(config, pipeline, bridge, ros2_link, cmd_logger):
    """FOLLOW_WEB_LINK 開啟時才呼叫（關閉時連 follow.web_link 都不 import）。

    回傳 (hooks 或 None, meta 用的 info)。任何失敗（token 檔、綁定、import）只記錄錯誤、回 None，
    跟隨照常運作。
    """
    binds = [b.strip() for b in config.follow_web_bind.split(",") if b.strip()]
    info = {"enabled": False, "bind": binds, "port": config.follow_web_port,
            "token_file": config.follow_web_token_file, "error": None}
    try:
        from .web_link import WebLink, WebLinkHooks, read_token  # noqa: PLC0415 - 只有開啟時才載入
        token = read_token(config.follow_web_token_file)
        link = WebLink(token, binds, config.follow_web_port)
        bound = link.start()
        hooks = WebLinkHooks(link, pipeline, bridge=bridge,
                             guard_status=getattr(ros2_link, "guard_status", None) if ros2_link else None,
                             cmd_logger=cmd_logger)
        link.update(state=pipeline.state_machine.state.value, paused=False)
    except Exception as exc:  # noqa: BLE001 - web link 失敗不能影響跟隨
        info["error"] = str(exc)
        print(f"錯誤：web link 未啟動（{exc}），跟隨照常運作", file=sys.stderr)
        return None, info
    info["enabled"] = True
    print(f"  web link：{', '.join(f'http://{a}:{p}' for a, p in bound)}（API {link.health()['version']}，"
          f"POST 需要 X-Follow-Token）")
    if bridge is None:
        print("  注意：沒有 --ros2，web link 的 pause 不會影響任何輸出（只有 release 有作用）", file=sys.stderr)
    return hooks, info


class SafeWebHooks:
    """包住 WebLinkHooks：任何例外都只記錄、停用 web link，不讓 runner 崩潰。

    停用時**不解除**網頁暫停：已經暫停的車維持暫停（只能讓車更安全）；要恢復只能重開 runner。
    """

    def __init__(self, hooks, info: dict):
        self.hooks = hooks
        self.info = info
        self.disabled = False

    def _disable(self, where: str, exc: BaseException) -> None:
        self.disabled = True
        self.info["error"] = f"{where}: {exc!r}"
        self.info["disabled_midway"] = True
        print(f"錯誤：web link {where} 發生例外 {exc!r}，web link 停用，跟隨照常運作"
              + ("（網頁暫停維持中，要恢復請重開這一場）" if self.hooks.paused else ""), file=sys.stderr)
        try:
            self.hooks.link.stop()
        except Exception:  # noqa: BLE001
            pass

    def before_step(self, now: float):
        if self.disabled:
            return None
        try:
            return self.hooks.before_step(now)
        except Exception as exc:  # noqa: BLE001
            self._disable("before_step", exc)
            return None

    def after_step(self, result) -> None:
        if self.disabled:
            return
        try:
            self.hooks.after_step(result)
        except Exception as exc:  # noqa: BLE001
            self._disable("after_step", exc)


def write_rows(out_dir: str, rows: Sequence[dict], extra_fields: Sequence[str] = ()) -> str:
    """extra_fields（BREADCRUMB_LOS 的欄位）預設空，檔案內容與加入參數之前相同。"""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "per_frame.csv")
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS) + list(extra_fields))
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m follow.runner",
        description="把錄影或即時相機接到 follow/ 的管線上，逐幀輸出決策。",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bag", help="錄影檔（.db3/.bag）")
    source.add_argument("--live", action="store_true", help="改用實體 RealSense")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--detector", required=True, help="YOLO-pose 權重或 TensorRT engine")
    parser.add_argument("--reid-onnx", default=None,
                        help="OSNet ONNX；未給時從 FOLLOW_ASSETS 推導")
    parser.add_argument("--enroll-windows", default="",
                        help='相對秒數，例如 "13-20,23-29"；空字串代表不額外建檔')
    parser.add_argument("--enroll-interval-s", type=float, default=None,
                        help="建檔時段內每隔幾秒加一張；未給時用 config.verify_interval_s")
    parser.add_argument("--gallery-mode", choices=("fifo", "anchored"), default=None,
                        help="gallery 形式；未給時沿用 config（預設 fifo）")
    parser.add_argument("--bind-rule", choices=("r3", "r0"), default=None,
                        help="綁定手勢規則；未給時沿用 config（預設 r3）。r0 是舊規則，舊紀錄重現用")
    parser.add_argument("--no-enroll-phase", action="store_true",
                        help="關掉綁定後建檔期（ENROLLING），綁定後直接進 FOLLOWING（舊行為）")
    parser.add_argument("--legacy-bearing", action="store_true",
                        help="方位角改用舊的水平視角線性算法，不吃相機內參（回歸比對用）")
    parser.add_argument("--camera-yaw-deg", type=float, default=None,
                        help="鏡頭偏航（度，左轉為正）；未給時用環境變數 CAMERA_YAW_DEG（預設 0）")
    parser.add_argument("--control-mode", choices=("direct", "breadcrumb"), default=None,
                        help="覆寫 CONTROL_MODE（預設沿用環境變數／config，也就是 direct）")
    parser.add_argument("--breadcrumb-los", action="store_true",
                        help="沿路徑跟的混合模式：光達判斷車到人的直線暢通就直接追人，人的方位超過視野門檻也朝人；"
                             "只在 control-mode=breadcrumb 有作用，會多訂閱 /scan、per_frame.csv 多 los_* 欄位。"
                             "同環境變數 BREADCRUMB_LOS=1。預設關閉")
    parser.add_argument("--breadcrumb-los-v2", action="store_true",
                        help="混合模式第二版（要和 --breadcrumb-los 一起開）：走廊加寬、被擋後鎖住到繞過障礙物、"
                             "不朝障礙物那一側轉。同環境變數 BREADCRUMB_LOS_V2=1。預設關閉")
    parser.add_argument("--breadcrumb-unstick", action="store_true",
                        help="沿路徑跟的死結解除：v、ω 接近 0 超過 1 s 且人偏 15° 以上就只轉向朝人，清掉舊路徑點。"
                             "同環境變數 BREADCRUMB_UNSTICK=1。預設關閉")
    parser.add_argument("--lidar-handoff", action="store_true",
                        help="目標從畫面邊緣離開時用光達短暫接手追蹤（低速），回到畫面仍要通過原本的找回門檻。"
                             "會多訂閱 /scan、per_frame.csv 多 handoff_* 欄位。同環境變數 LIDAR_HANDOFF=1。預設關閉")
    parser.add_argument("--scan-topic", default="/scan", help="--breadcrumb-los 用的光達 topic（預設 /scan）")
    parser.add_argument("--breadcrumb-strict", action="store_true",
                        help="breadcrumb 上車補強：只在身分已確認的幀放 crumb、里程計過期或跳動時"
                             "線速度歸零、LOST 保留 crumb。只在 breadcrumb 模式有作用；預設關閉"
                             "（也可用 BREADCRUMB_STRICT=1）")
    parser.add_argument("--lost-continue-trail", action="store_true",
                        help="⚠️ 跟丟（TARGET_LOST）後沿已確認路徑低速續行；需要 breadcrumb＋"
                             "--breadcrumb-strict＋--ros2，且車上 guard 開 --obstacle-guard。預設關閉"
                             "（也可用 LOST_CONTINUE_TRAIL=1）")
    parser.add_argument("--lost-search-rotate", action="store_true",
                        help="續行停車後朝人最後的行進方向原地轉（只轉不前進）；預設關閉（LOST_SEARCH_ROTATE=1）")
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--label", default="")
    ros2 = parser.add_argument_group("ROS2（只有給 --ros2 才會 import rclpy）")
    ros2.add_argument("--ros2", action="store_true",
                      help="每處理完一幀發布 Twist、訂閱 Odometry；看門狗與結束送零見 follow/ros2/bridge.py")
    ros2.add_argument("--cmd-topic", default=DEFAULT_CMD_TOPIC,
                      help="發布的 Twist topic（預設 /follow/cmd_vel，由樹莓派的 cmd_vel_guard 轉發到 /cmd_vel）")
    ros2.add_argument("--dry-cmd", action="store_true",
                      help=f"乾跑：速度指令改發到 {DRY_CMD_TOPIC}，不會送到底盤；其他行為不變（--cmd-log 照常），"
                           "meta.json 記錄 dry_cmd: true。不能和指向別的 topic 的 --cmd-topic 一起用")
    ros2.add_argument("--odom-topic", default="/odom")
    ros2.add_argument("--guard-status-topic", default="/cmd_vel_guard/status",
                      help="車上 guard 的狀態（只有 --lost-continue-trail 或 --cmd-log 才訂閱）")
    ros2.add_argument("--max-linear", type=float, default=None,
                      help="線速度上限 m/s，只能比 config 的 max_linear_ms 低")
    ros2.add_argument("--max-angular", type=float, default=None,
                      help="角速度上限 rad/s，只能比 config 的 max_angular_rads 低")
    ros2.add_argument("--no-publish", action="store_true",
                      help="照常收里程計與計算，但不發布任何速度指令（空跑用）")
    parser.add_argument("--web-link", action="store_true",
                        help="開 web link 狀態／指令服務（docs/web_link.md）：綁 FOLLOW_WEB_BIND（預設 127.0.0.1）的 "
                             "FOLLOW_WEB_PORT（預設 8765），POST 要 token。同環境變數 FOLLOW_WEB_LINK=1。預設關閉")
    parser.add_argument("--persist-logs", action="store_true",
                        help="紀錄邊跑邊落盤：per_frame.csv 開跑就寫（結束時完整重寫，內容不變）、meta.partial.json、"
                             "cmd_log.csv／camera_frames.csv 定期 flush 與 fsync。同環境變數 PERSIST_LOGS=1。預設關閉")
    ros2.add_argument("--cmd-log", action="store_true",
                      help="只在 --ros2 有效：每次實際送出的指令（主迴圈、看門狗、收尾）、odom 狀態與車上 guard "
                           "的最新狀態（訂閱 --guard-status-topic）寫到 "
                           "<out-dir>/cmd_log.csv（背景寫檔）；不影響 per_frame.csv。預設關閉")
    parser.add_argument("--record-bag", action="store_true",
                        help="只在 --live 有效：同一條 RealSense pipeline 把原始 color＋depth 錄成 "
                             "<out-dir>/raw.db3，事後可用 --bag 重播。輸出目錄必須在 $B0_REC 之下、"
                             f"可用空間 ≥ {RECORD_BAG_MIN_FREE_GB:g} GB，否則不錄、跟隨照常。預設關閉")
    parser.add_argument("--record-bag-max-s", type=float, default=RECORD_BAG_DEFAULT_MAX_S,
                        help=f"--record-bag 錄到第幾秒就停止錄製（跟隨照常；預設 {RECORD_BAG_DEFAULT_MAX_S:g}）")
    parser.add_argument("--save-video", action="store_true",
                        help="只在 --live 有效：把彩色畫面縮成 640x360、每秒最多 10 張，存到 "
                             "<out-dir>/camera.mp4 與 camera_frames.csv（背景寫檔，不拖慢主迴圈）")
    # 疊圖影片用，預設關閉、不對外公開：
    # --only-frames <per_frame.csv> 只重播車上實際處理過的幀；--overlay-dump <path> 寫每幀偵測 JSONL。
    parser.add_argument("--only-frames", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--overlay-dump", default=None, help=argparse.SUPPRESS)
    # 量測寫檔對 fps 的影響用：讓錄影來源也能掛上同一套寫檔程式。不對外公開。
    parser.add_argument("--save-video-any-source", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.save_video and not args.live and not args.save_video_any_source:
        print("錯誤：--save-video 只能和 --live 一起用", file=sys.stderr)
        return 2
    if args.cmd_log and not args.ros2:
        print("錯誤：--cmd-log 只能和 --ros2 一起用", file=sys.stderr)
        return 2
    if args.dry_cmd:
        if not args.ros2:
            print("錯誤：--dry-cmd 只能和 --ros2 一起用", file=sys.stderr)
            return 2
        if args.cmd_topic not in (DEFAULT_CMD_TOPIC, DRY_CMD_TOPIC):
            print(f"錯誤：--dry-cmd 不能和 --cmd-topic {args.cmd_topic} 一起用（乾跑固定發到 {DRY_CMD_TOPIC}）",
                  file=sys.stderr)
            return 2
        args.cmd_topic = DRY_CMD_TOPIC
        print(DRY_CMD_BANNER)
    if args.only_frames and args.live:
        print("錯誤：--only-frames 只能和 --bag 一起用", file=sys.stderr)
        return 2
    if args.record_bag and not args.live:
        print("錯誤：--record-bag 只能和 --live 一起用", file=sys.stderr)
        return 2
    if args.record_bag and not args.record_bag_max_s > 0:
        print("錯誤：--record-bag-max-s 必須大於 0", file=sys.stderr)
        return 2
    config = load_config()
    if args.gallery_mode is not None and args.gallery_mode != config.gallery_mode:
        config = replace(config, gallery_mode=args.gallery_mode)
    if args.bind_rule is not None and args.bind_rule != config.bind_rule:
        config = replace(config, bind_rule=args.bind_rule)
    if args.camera_yaw_deg is not None and args.camera_yaw_deg != config.camera_yaw_deg:
        try:
            config = replace(config, camera_yaw_deg=args.camera_yaw_deg)
        except ValueError as exc:
            print(f"錯誤：--camera-yaw-deg：{exc}", file=sys.stderr)
            return 2
    if args.no_enroll_phase and config.enroll_phase:
        config = replace(config, enroll_phase=False)
    if args.control_mode is not None and args.control_mode != config.control_mode:
        config = replace(config, control_mode=args.control_mode)
    if args.breadcrumb_strict and not config.breadcrumb_strict:
        config = replace(config, breadcrumb_strict=True)
    if args.persist_logs and not config.persist_logs:
        config = replace(config, persist_logs=True)
    if args.web_link and not config.follow_web_link:
        config = replace(config, follow_web_link=True)
    if args.breadcrumb_los and not config.breadcrumb_los:
        config = replace(config, breadcrumb_los=True)
    if args.breadcrumb_los_v2 and not config.breadcrumb_los_v2:
        config = replace(config, breadcrumb_los_v2=True)
    if args.breadcrumb_unstick and not config.breadcrumb_unstick:
        config = replace(config, breadcrumb_unstick=True)
    if args.lidar_handoff and not config.lidar_handoff:
        config = replace(config, lidar_handoff=True)
    if config.breadcrumb_los_v2 and not config.breadcrumb_los:
        print("警告：breadcrumb_los_v2 要和 breadcrumb_los 一起開，不會生效", file=sys.stderr)
    if config.breadcrumb_los and config.control_mode != "breadcrumb":
        print("警告：breadcrumb_los 只在 control_mode=breadcrumb 時有作用，不會生效", file=sys.stderr)
    los_effective = config.breadcrumb_los and config.control_mode == "breadcrumb"
    los_fields = tuple(LOS_FIELDS if los_effective else ()) + tuple(
        UNSTICK_FIELDS if config.breadcrumb_unstick and config.control_mode == "breadcrumb" else ()) + tuple(
        HANDOFF_FIELDS if config.lidar_handoff and args.ros2 else ()) + tuple(
        SEARCH_FIELDS if config.follow_search else ()) + tuple(
        REID_DEBUG_FIELDS if config.log_reid_debug else ()) + tuple(
        AVOID_FIELDS if config.follow_avoid else ()) + tuple(
        BLIND_FIELDS if config.follow_avoid_blind and config.follow_avoid else ()) + tuple(
        CENTER_FIELDS if config.search_center else ()) + tuple(
        TIERB_FIELDS if config.tierb_shadow else ())
    if config.follow_avoid_blind and not config.follow_avoid:
        print("警告：FOLLOW_AVOID_BLIND 要和 FOLLOW_AVOID 一起開，不會生效", file=sys.stderr)
    if config.tierb_shadow and not config.log_reid_debug:
        print("提醒：TIERB_SHADOW 要配 LOG_REID_DEBUG=1 才拿得到一般 LOST 時每位候選人的分數（否則只有尋人模式的分數）",
              file=sys.stderr)
    if config.search_center and not config.follow_search:
        print("提醒：SEARCH_CENTER 只在尋人模式（FOLLOW_SEARCH 或盲繞）中作用", file=sys.stderr)
    if config.follow_avoid and not args.ros2:
        print("警告：FOLLOW_AVOID 需要 --ros2（收 /scan），沒有 --ros2 時永遠不介入", file=sys.stderr)
    if config.follow_search and not args.ros2:
        print("警告：FOLLOW_SEARCH 需要 --ros2（收車上護欄的狀態），沒有 --ros2 時永遠不會進尋人模式",
              file=sys.stderr)
    if args.lost_continue_trail and not config.lost_continue_trail:
        config = replace(config, lost_continue_trail=True)
    if args.lost_search_rotate and not config.lost_search_rotate:
        config = replace(config, lost_search_rotate=True)
    lost_continue_effective = (config.lost_continue_trail and config.breadcrumb_strict
                               and config.control_mode == "breadcrumb")
    if config.lost_continue_trail and not lost_continue_effective:
        print("警告：lost_continue_trail 需要 control_mode=breadcrumb 且 breadcrumb_strict，不會生效",
              file=sys.stderr)
    elif lost_continue_effective and not args.ros2:
        print("警告：lost_continue_trail 需要 --ros2（收車上 guard 的狀態），沒有 --ros2 時永遠不續行",
              file=sys.stderr)
    if config.breadcrumb_strict and config.control_mode != "breadcrumb":
        print("警告：breadcrumb_strict 只在 control_mode=breadcrumb 時有作用，目前是 "
              f"{config.control_mode}，不會生效", file=sys.stderr)
    # --max-linear／--max-angular 只能往下調：更高就拒絕，不讓命令列繞過車體上限
    for flag, value, limit, name in (("--max-linear", args.max_linear, config.max_linear_ms, "max_linear_ms"),
                                     ("--max-angular", args.max_angular, config.max_angular_rads,
                                      "max_angular_rads")):
        if value is None:
            continue
        if not 0.0 <= value <= limit:
            print(f"錯誤：{flag} {value} 超出範圍，必須在 0 到 config 的 {name}（{limit}）之間",
                  file=sys.stderr)
            return 2
        config = replace(config, **{name: value})
    windows = parse_windows(args.enroll_windows)
    enroll_dt = (args.enroll_interval_s if args.enroll_interval_s is not None
                 else config.verify_interval_s)
    started = time.time()

    try:
        reid_onnx = resolve_reid_onnx(args.reid_onnx)
    except RunnerError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 2

    print(f"來源：{'即時 RealSense' if args.live else args.bag}")
    print(f"  建檔時段：{windows or '（無）'}　建檔間隔 {enroll_dt:.2f} s")
    overridden = config_override_note(args, os.environ)
    print(f"  config{overridden or '（全部用預設值）'}：verify_th={config.reid_verify_th} "
          f"reacquire_th={config.reid_reacquire_th} "
          f"gallery_max={config.gallery_max_samples} "
          f"gallery_mode={config.gallery_mode} "
          f"verify_interval={config.verify_interval_s}s "
          f"lost_timeout={config.lost_timeout_s}s bind_rule={config.bind_rule} "
          f"bind_hold_s={config.bind_hold_s} bind_frames={config.bind_frames}")
    print(f"  實際使用：target_dist_m={config.target_dist_m} kp_linear={config.kp_linear} "
          f"kp_angular={config.kp_angular} control_mode={config.control_mode}")
    print(f"  建檔期：enroll_phase={config.enroll_phase} "
          f"interval={config.enroll_sample_interval_s}s "
          f"min={config.enroll_min_s}s max={config.enroll_max_s}s "
          f"min_front={config.enroll_min_front} min_back={config.enroll_min_back} "
          f"max_gap={config.enroll_max_gap_s}s abort_iou={config.enroll_abort_iou}")
    if config.reacquire_ambiguity:
        print(f"  尋回歧義拒絕：開啟 margin={config.reacquire_ambiguity_margin} "
              f"hold={config.reacquire_ambiguity_hold_s}s（REACQUIRE_AMBIGUITY）")
    print(f"  ReID 模型：{reid_onnx}")

    # 模型要在開串流之前載入。載 ONNX 與 TensorRT engine 要好幾秒，而錄影
    # 來源的 now 取自 playback.get_position()，那個值會隨「開串流到第一次
    # wait_for_frames 之間經過多久」而位移一個幀間隔；即時來源同理，開了
    # 串流卻晚幾秒才開始讀，等於一開始就丟掉那幾秒。先載模型再開來源，
    # 兩種來源的時間軸才是可重現的。
    scorer = build_scorer(reid_onnx, config)
    sampler = DepthSampler(config)
    perception = build_perception(args.detector)

    record_info = None
    live_kwargs = {}
    if args.record_bag:
        record_path, refused = plan_record_bag(args.out_dir)
        record_info = {"enabled": record_path is not None, "refused": refused}
        if record_path is None:
            print(f"  注意：--record-bag 不錄（{refused}），跟隨照常", file=sys.stderr)
        else:
            os.makedirs(args.out_dir, exist_ok=True)
            live_kwargs = {"record_path": record_path, "record_max_s": args.record_bag_max_s}
            print(f"  錄原始串流：{record_path}（最多 {args.record_bag_max_s:g} s）")
    try:
        source = (LiveRealSenseSource(**live_kwargs) if args.live
                  else RecordedSource(args.bag, max_seconds=args.max_seconds))
        if args.only_frames:
            source = FrameNumberFilter(source, read_frame_numbers(args.only_frames))
    except RunnerError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 3
    except Exception as exc:  # SDK 沒裝、裝置節點不存在等
        print(f"錯誤：無法建立影像來源：{exc!r}", file=sys.stderr)
        return 3
    intr = source.intrinsics
    # 內參要等來源開起來才知道；FollowPipeline 的建構很便宜，放在這裡不影響
    # 「模型先載入」那條時序要求。
    bearing_intrinsics = (None if args.legacy_bearing
                          else CameraIntrinsics(fx=intr.fx, ppx=intr.ppx))
    ros2_link = bridge = cmd_logger = None
    stop_signals = None
    if args.ros2:
        try:
            from .ros2.bridge import CommandBridge  # noqa: PLC0415 - 只有 --ros2 才載入
            from .ros2.runner_link import RunnerRos2Link  # noqa: PLC0415 - rclpy
            # guard 狀態只在需要時才訂閱（不需要時呼叫方式與加入之前相同）
            want_status = lost_continue_effective or args.cmd_log or config.follow_search
            link_extra = {"status_topic": args.guard_status_topic} if want_status else {}
            if los_effective or config.lidar_handoff or config.follow_avoid:
                link_extra["scan_topic"] = args.scan_topic
            ros2_link = RunnerRos2Link(args.cmd_topic, args.odom_topic, **link_extra)
        except Exception as exc:  # noqa: BLE001
            print(f"錯誤：無法建立 ROS2 node：{exc!r}", file=sys.stderr)
            source.close()
            return 6
        bridge_extra = {}
        if args.cmd_log:
            from .ros2.cmd_log import CmdLogger  # noqa: PLC0415 - 只有 --cmd-log 才載入
            cmd_logger = CmdLogger(args.out_dir, **({"persist": True} if config.persist_logs else {}))
            bridge_extra = {"logger": cmd_logger,
                            "odom_snapshot": getattr(ros2_link.odometry, "snapshot", None),
                            "guard_snapshot": getattr(ros2_link, "guard_status", None)}
        bridge = CommandBridge(ros2_link.publish, max_linear=config.max_linear_ms,
                               max_angular=config.max_angular_rads,
                               odom_is_stale=ros2_link.odometry.is_stale,
                               no_publish=args.no_publish, **bridge_extra)
        # rclpy 沒有裝自己的 handler（runner_link.py）；Ctrl+C 與 SIGTERM 由這裡接手
        stop_signals = StopSignals().install()
        bridge.start_watchdog(20.0)
        print(f"  ROS2：發布 {args.cmd_topic}{'（--no-publish：不發布）' if args.no_publish else ''}、"
              f"訂閱 {args.odom_topic}；上限 {config.max_linear_ms} m/s、{config.max_angular_rads} rad/s；"
              f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '（未設，預設 0）')}；"
              f"control_mode={config.control_mode}"
              + (" breadcrumb_strict" if config.breadcrumb_strict else "")
              + (" ⚠️lost_continue_trail" if lost_continue_effective else ""))
    pipeline = FollowPipeline(config=config, scorer=scorer, depth=sampler,
                              intrinsics=bearing_intrinsics,
                              odometry=None if ros2_link is None else ros2_link.odometry,
                              guard_status=(getattr(ros2_link, "guard_status", None)
                                            if ros2_link is not None
                                            and (lost_continue_effective or config.follow_search) else None),
                              **({"scan_provider": getattr(ros2_link, "scan_snapshot", None)}
                                 if (los_effective or config.lidar_handoff) and ros2_link is not None else {}),
                              **({"avoid_scan_provider": getattr(ros2_link, "avoid_scan", None)}
                                 if config.follow_avoid and ros2_link is not None else {}))

    web_hooks = None
    web_info: Optional[dict] = None
    if config.follow_web_link:
        web_hooks, web_info = start_web_link(config, pipeline, bridge, ros2_link, cmd_logger)
    print(f"  encoder providers: {scorer.encoder.providers}")
    print(f"  color 內參：{intr.width}x{intr.height} fx={intr.fx:.2f} ppx={intr.ppx:.2f}；"
          f"depth scale={source.depth_scale}")
    print("  方位角："
          + ("舊的水平視角線性算法（--legacy-bearing）" if bearing_intrinsics is None
             else f"atan((u - {intr.ppx:.2f}) / {intr.fx:.2f})"))

    saver = None
    if args.save_video:
        from .frame_saver import FrameSaver  # noqa: PLC0415 - 只有 --save-video 才載入
        saver = FrameSaver(args.out_dir, **({"persist": True} if config.persist_logs else {}))
        print(f"  存相機畫面：{saver.video_path}（{saver.width}x{saver.height}，每秒最多 "
              f"{saver.max_fps:g} 張，背景寫檔）")
    on_frame = (None if saver is None
                else (lambda fr, persons: saver.offer(fr.frame_number, fr.now, fr.color_bgr, persons)))

    rows: list[dict] = []
    streamer = FrameRowStreamer(args.out_dir, list(CSV_FIELDS) + list(los_fields)) if config.persist_logs else None
    if config.persist_logs:
        write_partial_meta(args.out_dir, {"written_at_epoch": time.time(), "argv": sys.argv[1:], "args": vars(args),
                                          "config": control_config_fields(config)})
    interrupted = False
    stop_signal: Optional[str] = None
    exit_code = 0
    error: Optional[str] = None
    shutdown_errors: list[str] = []
    on_step = (None if bridge is None
               else (lambda r, frame_number=None: bridge.publish_command(
                   r.command.linear_x, r.command.angular_z, frame_number=frame_number)))
    pre_step = post_step = None
    if web_hooks is not None:
        web_guard = SafeWebHooks(web_hooks, web_info)
        pre_step, post_step = web_guard.before_step, web_guard.after_step

    def build_meta() -> dict:
        meta = {
            "source": "live" if args.live else args.bag,
            "label": args.label,
            "detector": args.detector,
            "reid_onnx": str(reid_onnx),
            "enroll_windows": windows,
            "enroll_interval_s": enroll_dt,
            "color_intrinsics": {"width": intr.width, "height": intr.height,
                                 "fx": intr.fx, "fy": intr.fy,
                                 "ppx": intr.ppx, "ppy": intr.ppy},
            "depth_scale": source.depth_scale,
            "bearing_intrinsics": (None if bearing_intrinsics is None
                                   else {"fx": bearing_intrinsics.fx,
                                         "ppx": bearing_intrinsics.ppx}),
            "frames": len(rows),
            "interrupted": interrupted,
            "error": error,
            "save_video": {"enabled": False} if saver is None else {"enabled": True, **saver.stats()},
            "ros2": ({"enabled": False} if bridge is None else {
                "enabled": True,
                "cmd_topic": args.cmd_topic,
                "odom_topic": args.odom_topic,
                "no_publish": args.no_publish,
                "max_linear": bridge.max_linear,
                "max_angular": bridge.max_angular,
                "command_timeout_s": bridge.command_timeout_s,
                "odom_timeout_s": ros2_link.odom_timeout_s,
                "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
                "ros_localhost_only": os.environ.get("ROS_LOCALHOST_ONLY"),
                "rmw_implementation": os.environ.get("RMW_IMPLEMENTATION"),
                "odom_msgs": ros2_link.odom_msgs,
                "guard_status_topic": getattr(ros2_link, "status_topic", None),
                "guard_status_msgs": getattr(ros2_link, "status_msgs", 0),
                "published": ros2_link.published,
                "stats": vars(bridge.stats),
            }),
            "repeated_colour_frames": getattr(getattr(source, "clock", None),
                                              "repeated_frames", None),
            "timestamp_domain": getattr(source, "timestamp_domain", None),
            "playback_wrapped": getattr(source, "wrapped", None),
            "encoder_providers": list(scorer.encoder.providers),
            "config": {
                "reid_verify_th": config.reid_verify_th,
                "reid_reacquire_th": config.reid_reacquire_th,
                "gallery_max_samples": config.gallery_max_samples,
                "gallery_mode": config.gallery_mode,
                "anchor_max_samples": config.anchor_max_samples,
                "rolling_max_samples": config.rolling_max_samples,
                "verify_interval_s": config.verify_interval_s,
                "lost_timeout_s": config.lost_timeout_s,
                "reacquire_ambiguity": config.reacquire_ambiguity,
                "reacquire_ambiguity_margin": config.reacquire_ambiguity_margin,
                "reacquire_ambiguity_hold_s": config.reacquire_ambiguity_hold_s,
                "bind_rule": config.bind_rule,
                "bind_hold_s": config.bind_hold_s,
                "bind_frames": config.bind_frames,
                "control_mode": config.control_mode,
                "breadcrumb_strict": config.breadcrumb_strict,
                "lost_continue_trail": config.lost_continue_trail,
                "lost_search_rotate": config.lost_search_rotate,
                "lookahead_m": config.lookahead_m,
                "max_linear_ms": config.max_linear_ms,
                "max_angular_rads": config.max_angular_rads,
                "camera_pitch_deg": config.camera_pitch_deg,
                "camera_height_m": config.camera_height_m,
                "camera_forward_m": config.camera_forward_m,
                "camera_lateral_m": config.camera_lateral_m,
                "camera_yaw_deg": config.camera_yaw_deg,
                "enroll_phase": config.enroll_phase,
                "enroll_sample_interval_s": config.enroll_sample_interval_s,
                "enroll_min_s": config.enroll_min_s,
                "enroll_max_s": config.enroll_max_s,
                "enroll_min_front": config.enroll_min_front,
                "enroll_min_back": config.enroll_min_back,
                "enroll_max_gap_s": config.enroll_max_gap_s,
                "enroll_abort_iou": config.enroll_abort_iou,
                "depth_roi_size_px": config.depth_roi_size_px,
                "horizontal_fov_deg": config.horizontal_fov_deg,
                "frame_width": config.frame_width,
                **control_config_fields(config),
            },
            # anchored 模式的收錄／拒收計數；fifo 模式沒有這個屬性，寫 None。
            "gallery_counters": dict(getattr(scorer, "counters", {})) or None,
            "elapsed_s": time.time() - started,
        }
        if args.dry_cmd:
            meta["dry_cmd"] = True
        if config.follow_search or config.close_trunc_tolerant or config.reacq_same_track_thresh is not None:
            meta["search"] = {k: getattr(config, k) for k in (
                "follow_search", "search_block_s", "search_timeout_s", "search_step_deg", "search_omega",
                "search_dwell_s", "search_max_deg", "search_status_max_age_s", "search_slow_block_mps",
                "search_reacq_min_m", "search_reacq_max_m", "search_reacq_frames",
                "close_trunc_tolerant", "close_trunc_dist_m", "reacq_same_track_thresh")}
            if getattr(pipeline, "search_monitor", None) is not None:
                meta["search"]["obstacle_events"] = pipeline.search_monitor.events
        if args.only_frames:
            meta["only_frames"] = {"csv": args.only_frames, "skipped": getattr(source, "skipped", None)}
        if args.overlay_dump:
            meta["overlay_dump"] = {"path": args.overlay_dump}
        if cmd_logger is not None:
            meta["cmd_log"] = {"enabled": True, **cmd_logger.stats()}
        if streamer is not None:
            meta["persist_logs"] = streamer.stats()
        if web_info is not None:
            meta["web_link"] = {**web_info, **(web_hooks.stats() if web_hooks is not None else {})}
        if los_effective:
            meta["breadcrumb_los"] = {
                "scan_topic": getattr(ros2_link, "scan_topic", None),
                "scan_msgs": getattr(ros2_link, "scan_msgs", 0),
                "counts": dict(pipeline.los.counts) if pipeline.los is not None else {},
                "block_margin_m": config.los_block_margin_m, "half_width_m": config.los_half_width_m,
                "lidar_x_m": config.los_lidar_x_m, "scan_max_age_s": config.los_scan_max_age_s,
                "fov_left_deg": config.los_fov_left_deg, "fov_right_deg": config.los_fov_right_deg}
        if config.follow_avoid:
            av = getattr(pipeline, "avoid", None)
            meta["follow_avoid"] = {
                "scan_topic": getattr(ros2_link, "scan_topic", None),
                "scan_msgs": getattr(ros2_link, "scan_msgs", 0),
                "counts": dict(av.counts) if av is not None else {},
                "scan_max_age_s": config.avoid_scan_max_age_s, "engage_clear_m": config.avoid_engage_clear_m,
                "horizon_s": config.avoid_horizon_s, "target_mask_m": config.avoid_target_mask_m,
                "fov_margin_deg": config.avoid_fov_margin_deg,
                "weights": {"heading": config.avoid_w_heading, "clear": config.avoid_w_clear,
                            "speed": config.avoid_w_speed, "dev": config.avoid_w_dev,
                            "switch": config.avoid_w_switch},
                "v_cap_ratio": config.avoid_v_cap_ratio, "clear_margin_m": config.avoid_clear_margin_m,
                "path_margin_m": config.avoid_path_margin_m}
            if config.avoid_commit > 0 or config.avoid_speckle_sector:
                meta["follow_avoid"].update({
                    "commit_frames": config.avoid_commit, "commit_max_s": config.avoid_commit_max_s,
                    "speckle_sector": config.avoid_speckle_sector,
                    "commit_stats": dict(av.commit_stats) if av is not None else {}})
        if config.follow_avoid_blind and config.follow_avoid:
            meta["follow_avoid_blind"] = {
                "episodes": [list(map(lambda x: round(x, 3) if isinstance(x, float) else x, e))
                             for e in getattr(pipeline, "blind_log", [])],
                "max_s": config.avoid_blind_max_s, "max_turn_deg": config.avoid_blind_max_turn_deg,
                "w_trail": config.avoid_w_trail, "trail_s": config.avoid_trail_s,
                "center_deg": config.avoid_blind_center_deg, "dwell_s": config.avoid_blind_dwell_s}
            if config.avoid_blind_sweep or config.avoid_blind_update or config.avoid_blind_continue:
                meta["follow_avoid_blind"].update({
                    "sweep": config.avoid_blind_sweep, "sweep_deg": config.avoid_blind_sweep_deg,
                    "vel_min_ms": config.avoid_blind_vel_min_ms, "update": config.avoid_blind_update,
                    "continue": config.avoid_blind_continue, "event_s": config.avoid_blind_event_s,
                    "cont_max_s": config.avoid_blind_cont_max_s,
                    "stats": dict(getattr(pipeline, "blind_stats", {}))})
        if config.search_center:
            c = getattr(pipeline, "center", None)
            meta["search_center"] = {"checked": c.checked if c is not None else 0,
                                     "min_score": config.search_center_min_score, "deg": config.search_center_deg,
                                     "dwell_s": config.search_center_dwell_s, "skip_s": config.search_center_skip_s}
        if record_info is not None:
            stats_fn = getattr(source, "record_stats", None)
            meta["record_bag"] = {**record_info,
                                  **(stats_fn() if record_info["enabled"] and callable(stats_fn) else {})}
        if args.ros2:
            meta["stop_signal"] = stop_signal          # "SIGINT"／"SIGTERM"／None
            meta["shutdown_errors"] = list(shutdown_errors)
        return meta

    def write_meta(meta: dict) -> None:
        with open(os.path.join(args.out_dir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)

    def report(meta: dict, path: Optional[str]) -> None:
        repeated = meta["repeated_colour_frames"]
        print(f"  送進 pipeline {len(rows)} 幀"
              + (f"（另略過 {repeated} 幀重複的彩色幀）" if repeated else "")
              + f"，額外建檔 {sum(int(r['enrolled_this_frame']) for r in rows)} 張，"
              f"耗時 {meta['elapsed_s']:.0f} s → {path}")
        print(f"  彩色幀時間戳 domain：{meta['timestamp_domain']}")

    def ros2_shutdown() -> tuple[Optional[dict], Optional[str]]:
        """--ros2 的收尾，順序固定；每一步各自 try/except，失敗不阻止後面的步驟。

        (1) context 仍有效：連送零速度
        (2) 關影片檔、關來源、寫 per_frame.csv 與 meta.json
        (3) destroy node、rclpy shutdown；這一步若失敗，把錯誤補寫進 meta.json
        """
        stop_signals.hold()                       # 收尾期間再按 Ctrl+C 也不能打斷
        shutdown_step("zero_command", lambda: shutdown_errors.extend(
            bridge.shutdown_zero(count=STOP_ZERO_COUNT, interval_s=STOP_ZERO_INTERVAL_S)),
            shutdown_errors)
        for msg in shutdown_errors:
            print(f"錯誤：停車零指令發布失敗 {msg}", file=sys.stderr)
        if cmd_logger is not None:
            shutdown_step("cmd_log_close", cmd_logger.close, shutdown_errors)
        if saver is not None:
            shutdown_step("save_video_close", saver.close, shutdown_errors)
        shutdown_step("source_close", source.close, shutdown_errors)
        shutdown_step("pipeline_close", pipeline.close, shutdown_errors)
        path = shutdown_step("write_per_frame", lambda: (streamer.close() if streamer else None,
                                                     write_rows(args.out_dir, rows, los_fields))[1],
                             shutdown_errors)
        meta = shutdown_step("build_meta", build_meta, shutdown_errors)
        meta_ok = meta is not None and shutdown_step(
            "write_meta", lambda: write_meta(meta) or True, shutdown_errors) is True
        n_before_close = len(shutdown_errors)
        shutdown_step("ros2_close", ros2_link.close, shutdown_errors)
        if meta_ok and len(shutdown_errors) > n_before_close:
            meta["shutdown_errors"] = list(shutdown_errors)
            shutdown_step("rewrite_meta", lambda: write_meta(meta), shutdown_errors)
        stop_signals.restore()
        return meta, path

    overlay_dump = OverlayDump(args.overlay_dump) if args.overlay_dump else None
    try:
        run(source, perception, sampler, pipeline, scorer, config,
            windows=windows, enroll_interval_s=enroll_dt,
            bearing_intrinsics=bearing_intrinsics,
            max_seconds=args.max_seconds, rows=rows, on_step=on_step, on_frame=on_frame,
            on_row=None if streamer is None else streamer.log, pre_step=pre_step, post_step=post_step,
            **({"on_detail": overlay_dump.write} if overlay_dump is not None else {}))
    except KeyboardInterrupt as exc:
        # Ctrl+C 通常打在 GMC 或 rs.align 裡；已處理完的幀照常寫出，
        # 正在處理的那一拍不完整，不寫。--ros2 時 SIGTERM 也走這裡（StopSignal）。
        interrupted = True
        stop_signal = getattr(exc, "signame", "SIGINT")
        what = "Ctrl+C" if stop_signal == "SIGINT" else stop_signal
        print(f"\n  收到 {what}，已處理 {len(rows)} 幀，照常寫檔後結束", file=sys.stderr)
    except TimestampWentBackward as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        if not args.ros2:
            source.close()
            pipeline.close()
            return 5
        exit_code, error = 5, repr(exc)
    except RunnerError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        if not args.ros2:
            source.close()
            pipeline.close()
            return 4
        exit_code, error = 4, repr(exc)
    except Exception as exc:
        if not args.ros2:
            raise
        # --ros2：任何例外都要先讓車停，再照常寫檔，最後以 exit 1 結束
        import traceback  # noqa: PLC0415
        traceback.print_exc()
        exit_code, error = 1, repr(exc)
    finally:
        if overlay_dump is not None:
            overlay_dump.close()
        if web_hooks is not None:
            try:
                web_hooks.link.stop()
            except Exception:  # noqa: BLE001 - 關 web link 失敗不能影響收尾
                pass
        if args.ros2:
            ros2_result = ros2_shutdown()
        else:
            if saver is not None:
                saver.close()              # 任何結束方式都關閉影片檔，檔案才能播放
            try:
                source.close()
            except Exception:
                pass

    if args.ros2:
        meta, path = ros2_result
        if meta is not None:
            report(meta, path)
        if shutdown_errors:
            print(f"  收尾有 {len(shutdown_errors)} 個步驟失敗，見 meta.json 的 shutdown_errors",
                  file=sys.stderr)
        if interrupted:
            print(f"  （被 {stop_signal} 中斷；meta.json 的 interrupted 為 true、stop_signal 為 {stop_signal}）")
            return SIGNAL_EXIT_CODES.get(stop_signal, 130)
        if exit_code == 0 and shutdown_errors:
            return 7
        return exit_code

    pipeline.close()
    if streamer is not None:
        streamer.close()
    path = write_rows(args.out_dir, rows, los_fields)
    meta = build_meta()
    write_meta(meta)
    report(meta, path)
    if interrupted:
        print("  （被 Ctrl+C 中斷；meta.json 的 interrupted 為 true）")
        return 130
    return exit_code

if __name__ == "__main__":
    raise SystemExit(main())
