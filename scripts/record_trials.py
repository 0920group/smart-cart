#!/usr/bin/env python3
"""
依場次清單錄製商品影片，一筆一段（評估用）。相機對位、ROI 校正工具也用這裡的 open_camera 開相機。

為什麼要錄而不是直接對著相機量：實機每一次呈現都不同，改版前後永遠沒辦法
比較同一個輸入。錄成固定的 corpus 之後，準確率的改版比較才是真的可比，
而且 replay 不需要人顧。

但錄影量不到誠實的 FPS——影片檔逐幀播放不丟幀，實機跟不上時會丟。
延遲、FPS、資源那幾項仍然要用實機另外量。

用法：
    python3 scripts/record_trials.py \\
        --trial-plan trials_baseline.csv \\
        --outdir <輸出目錄> \\
        --device /dev/video0

    操作鍵（視窗有焦點時）：
        n  開始錄下一筆場次
        s  停止目前這段
        d  丟棄目前這段，同一筆重錄
        q  結束

    無頭時改用檔案訊號（在 outdir 底下）：
        touch next_trial / touch stop_clip / touch discard_clip
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from instrumentation import TegraStatsSampler, TrialBook, now_ts
from preview import FrameBroadcaster, start_mjpeg_server

MIN_FREE_GB = 20


class KeyReader:
    """
    從終端機非阻塞讀取單一按鍵。

    SSH 連線沒有 DISPLAY，cv2.waitKey 拿不到按鍵（而且 cv2.imshow 本身就會
    core dump）。操作者仍然需要按鍵推進場次，所以直接讀終端機。
    stdin 不是 tty 時（管線、背景執行）退回 -1，由檔案訊號接手。
    """

    def __init__(self) -> None:
        self.enabled = sys.stdin.isatty()
        self._old = None
        self._fd = None

    def __enter__(self) -> "KeyReader":
        if self.enabled:
            import termios, tty
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)          # 不等 Enter，單鍵即觸發
        return self

    def get(self) -> int:
        if not self.enabled:
            return -1
        import select
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return -1
        ch = sys.stdin.read(1)
        return ord(ch) if ch else -1

    def __exit__(self, *exc) -> None:
        if self._old is not None:
            import termios
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

# 自動曝光與自動白平衡在長場次裡會漂移，早期與晚期的畫面特性不同，
# 那是會直接混進準確率的系統性變因。控制項名稱在不同核心版本不一樣，
# 兩種都試，設不到就明講而不是假裝成功。
CONTROL_ALIASES = {
    "focus_auto":    ("focus_automatic_continuous", "focus_auto"),
    "focus_value":   ("focus_absolute",),
    "exposure_auto": ("auto_exposure", "exposure_auto"),
    "exposure_value": ("exposure_time_absolute", "exposure_absolute"),
    "wb_auto":       ("white_balance_automatic", "white_balance_temperature_auto"),
    "wb_value":      ("white_balance_temperature",),
    # gain 跟著自動曝光一起變（實測對著場景收斂後由 255 掉到 23），
    # 只鎖曝光時間不鎖 gain 等於沒鎖住畫面亮度。
    "gain":          ("gain",),
}

# 自動模式對著實際場景收斂之後，讀回來的值就是它選的結果（實測
# exposure_time_absolute 250→333、white_balance_temperature 2660→2560、
# gain 255→23）。所以最可靠的鎖定方式不是人工試誤，而是讓自動先看一眼現場，
# 再把它選的值凍住。這些是要從自動模式抄下來的控制項。
SETTLE_PROBE = ("exposure_time_absolute", "white_balance_temperature",
                "gain", "focus_absolute")


def _v4l2(device: str, *args: str) -> Optional[str]:
    try:
        r = subprocess.run(["v4l2-ctl", "-d", device, *args],
                           capture_output=True, text=True, timeout=10)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def list_controls(device: str) -> Dict[str, str]:
    """回傳 {控制項名稱: 目前值}。v4l2-ctl 不存在或裝置不支援時回空字典。"""
    out = _v4l2(device, "--list-ctrls")
    if not out:
        return {}
    ctrls = {}
    for line in out.splitlines():
        m = re.match(r"\s*(\w+)\s+0x[0-9a-f]+\s+\(\w+\)\s*:.*?value=(-?\d+)", line)
        if m:
            ctrls[m.group(1)] = m.group(2)
    return ctrls


def enable_auto(device: str) -> None:
    """
    收斂之前先把自動模式打開。

    相機的控制項是裝置狀態，跨程序保留：上一次錄製把它鎖在手動之後，
    這一次再跑時自動演算法根本不會動，讀回來的會是上次凍住的舊值。
    場景或燈光換過的話那組值已經不對，而且完全沒有徵兆。
    """
    for alias, value in (("focus_auto", 1), ("wb_auto", 1), ("exposure_auto", 3)):
        for name in CONTROL_ALIASES[alias]:
            _v4l2(device, "--set-ctrl", f"{name}={value}")


def settle_and_probe(cap, seconds: float) -> Dict[str, str]:
    """
    讓自動曝光/白平衡對著現場跑一段時間，回傳它收斂到的控制項值。

    相機必須已經開著且正在取像——自動演算法只有在有影像流過時才會動作，
    對著關閉的裝置讀控制項只會拿到上一次的殘值。
    """
    t0 = time.perf_counter()
    frames = 0
    while time.perf_counter() - t0 < seconds:
        ok, _ = cap.read()
        frames += bool(ok)
    print(f"[camera] 自動模式收斂 {seconds:.1f}s（{frames} 幀）")
    return {}


def lock_camera(device: str, exposure: Optional[int], wb: Optional[int],
                focus: Optional[int], gain: Optional[int] = None) -> Dict[str, object]:
    """
    關掉自動曝光/白平衡/對焦並固定數值。回傳實際套用結果供寫進 manifest。

    設不到的控制項不會讓錄製中止——有些相機根本沒有那個控制項。但必須讓
    操作者知道，因為沒鎖成功代表這批錄影帶著漂移，事後無法補救。
    """
    available = set(list_controls(device))
    applied: Dict[str, object] = {"device": device, "set": {}, "failed": [],
                                  "not_supported": []}

    def apply(alias: str, value) -> None:
        names = [n for n in CONTROL_ALIASES[alias] if n in available]
        if not names:
            applied["not_supported"].append(alias)
            return
        name = names[0]
        if _v4l2(device, "--set-ctrl", f"{name}={value}") is None:
            applied["failed"].append(f"{name}={value}")
        else:
            applied["set"][name] = value

    if not available:
        applied["not_supported"] = ["(v4l2-ctl 無法列舉控制項)"]
        return applied

    # 順序不能顛倒：數值控制項在自動模式開著時是 flags=inactive，設不進去。
    apply("focus_auto", 0)
    if focus is not None:
        apply("focus_value", focus)
    # auto_exposure: 1 = manual mode, 3 = aperture priority(自動)
    apply("exposure_auto", 1)
    if exposure is not None:
        apply("exposure_value", exposure)
    if gain is not None:
        apply("gain", gain)
    apply("wb_auto", 0)
    if wb is not None:
        apply("wb_value", wb)

    applied["readback"] = list_controls(device)
    return applied


def throughput_probe(cap, w: int, h: int, fps: float, outdir: Path,
                     seconds: float = 3.0) -> float:
    """
    錄之前先量一次「取像→寫檔」實際跟得上幾 fps。

    這條路徑每一幀都要把相機的 MJPG 解碼成 BGR、再編碼回 MJPG，1080p 時
    在 Jetson CPU 上只跑得到 16.9fps。糟糕的是檔案標頭照樣寫 30fps，
    replay 會以約 1.8 倍速播放、取樣行為全錯，而且過程中沒有任何徵兆。
    錄完 32 段才發現等於整場重來，所以寧可在開始前擋下來。
    """
    probe = outdir / ".throughput_probe.avi"
    writer = cv2.VideoWriter(str(probe), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for _ in range(10):
        cap.read()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, frame = cap.read()
        if ok:
            writer.write(frame)
            n += 1
    elapsed = time.perf_counter() - t0
    writer.release()
    probe.unlink(missing_ok=True)
    return n / elapsed if elapsed > 0 else 0.0


def _as_int(raw) -> Optional[int]:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def check_free_space(directory: Path) -> None:
    free_gb = shutil.disk_usage(directory).free / (1024 ** 3)
    if free_gb < MIN_FREE_GB:
        print(f"輸出目錄剩餘空間不足：{free_gb:.2f} GB（需要至少 {MIN_FREE_GB} GB）。"
              f"拒絕執行。", file=sys.stderr)
        sys.exit(1)
    # eMMC 根分割區寫大檔會把 Docker 和 apt 一起弄壞（CLAUDE.md 絕對禁止第 7 條）
    if not str(directory).startswith("/home/user01/project"):
        print(f"[警告] 輸出目錄 {directory} 不在 NVMe 上。")
        print(f"       eMMC 根分割區目前使用率偏高，錄影請寫到 "
              f"/home/user01/project/ 底下。")


def resolve_device(device: str) -> str:
    """
    把 --device 解析成真正的 /dev/videoN。

    接受 /dev/v4l/by-id/... 這種以 USB 序號命名的穩定路徑。video 節點的編號
    是插入順序決定的——先插哪台、重開機後誰先列舉，都會改變 video0 指向誰。
    量測要能重現，就不能讓「錄的是哪台相機」取決於今天先插了什麼。
    """
    resolved = str(Path(device).resolve()) if device.startswith("/dev/") else device
    if resolved != device:
        print(f"[camera] {device}\n          → {resolved}")
    return resolved


def open_camera(device: str, width: int, height: int, fps: int):
    device = resolve_device(device)
    if device.startswith("/dev/video"):
        index = int(device[len("/dev/video"):])
    else:
        index = int(device)
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟 {device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    ok, _ = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"{device} 已開啟但讀不到影像")
    return cap


def main() -> int:
    p = argparse.ArgumentParser(description="依場次清單錄製商品影片")
    p.add_argument("--trial-plan", required=True, help="場次清單 CSV（trial_id、ground_truth 等欄位）")
    p.add_argument("--outdir", required=True, help="輸出目錄（務必在 NVMe 上）")
    p.add_argument("--device", default="/dev/video0", help="攝影機裝置節點")
    # 預設 720p 不是 1080p：實測 1080p 時 cv2 的「解碼→再編碼」吃不消，
    # 相機 30fps 只錄得到 16.9fps，檔案標頭仍寫 30fps，replay 會以約 1.8 倍速
    # 播放而毫無徵兆。720p 實測 29.9fps 跟得上。詳見 --no-throughput-check。
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-preview", action="store_true",
                   help="不開預覽視窗（純 SSH 無 DISPLAY 時用），改以檔案訊號操作")
    p.add_argument("--no-throughput-check", action="store_true",
                   help="跳過錄製前的寫檔速度檢查")
    p.add_argument("--stream-port", type=int,
                   default=int(os.environ.get("RECORD_STREAM_PORT", "0")),
                   help="MJPEG 預覽埠（0=關閉）。SSH 無 DISPLAY 時用瀏覽器看畫面")
    p.add_argument("--exposure", type=int, default=None,
                   help="固定曝光值；不給則只關自動、不改數值")
    p.add_argument("--white-balance", type=int, default=None, help="固定白平衡色溫")
    p.add_argument("--focus", type=int, default=None, help="固定對焦值")
    p.add_argument("--auto-settle", type=float, default=3.0,
                   help="鎖定前先讓自動模式對著現場收斂幾秒，再把它選的值凍住 "
                        "(default: 3)")
    p.add_argument("--no-lock", action="store_true",
                   help="不要鎖自動曝光/白平衡（不建議，長場次會漂移）")
    p.add_argument("--append", action="store_true",
                   help="接續既有的 corpus 繼續錄（先錄幾筆確認再錄完時用）")
    p.add_argument("--operator", default="")
    p.add_argument("--site-note", default="")
    args = p.parse_args()

    args.device = resolve_device(args.device)    # 只解析一次，後續一律用實體節點
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    check_free_space(outdir)

    trials = TrialBook.load(args.trial_plan)
    print(f"[plan] 已載入 {len(trials.rows)} 筆場次")

    # 重跑會把整批 corpus 覆蓋掉，而且沒有任何徵兆——錄了兩小時的東西就這樣沒了。
    # 「先錄幾筆確認、再錄完剩下的」是預期中的流程，所以提供接續而不是只會擋。
    clips_path = outdir / "clips.csv"
    done_ids = set()
    if clips_path.exists():
        with open(clips_path, newline="", encoding="utf-8") as f:
            done_ids = {r["trial_id"] for r in csv.DictReader(f) if r.get("trial_id")}
    if done_ids and not args.append:
        print(f"[錯誤] {clips_path} 已經有 {len(done_ids)} 筆錄好的場次。",
              file=sys.stderr)
        print(f"       加 --append 接續錄剩下的，或換一個 --outdir 重新錄一批。",
              file=sys.stderr)
        return 1
    if done_ids:
        # 場次順序固定，已錄的必為前綴；跳到最後一筆已錄的位置，下次按 n 就是下一筆
        last = max((i for i, r in enumerate(trials.rows)
                    if r["trial_id"] in done_ids), default=-1)
        trials.index = last
        print(f"[plan] 接續模式：已錄 {len(done_ids)} 筆，從第 {last + 2} 筆繼續")

    cap = open_camera(args.device, args.width, args.height, args.fps)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
    print(f"[camera] {args.device}  {w}x{h} @ {actual_fps:.1f} fps  (要求 "
          f"{args.width}x{args.height}@{args.fps})")

    cam_lock: Dict[str, object] = {"locked": False}
    if not args.no_lock:
        # 鎖定必須在相機開啟之後：數值控制項在自動模式下是 flags=inactive，
        # 而自動模式只有在有影像流過時才會收斂到現場的正確值。
        enable_auto(args.device)
        settle_and_probe(cap, args.auto_settle)
        probed = list_controls(args.device)
        chosen = {
            "exposure": args.exposure if args.exposure is not None
                        else _as_int(probed.get("exposure_time_absolute")),
            "wb": args.white_balance if args.white_balance is not None
                  else _as_int(probed.get("white_balance_temperature")),
            "focus": args.focus if args.focus is not None
                     else _as_int(probed.get("focus_absolute")),
            "gain": _as_int(probed.get("gain")),
        }
        shown = {k: v for k, v in chosen.items() if v is not None}
        print(f"[camera] 自動模式收斂到：{shown}")
        cam_lock = lock_camera(args.device, chosen["exposure"], chosen["wb"],
                               chosen["focus"], chosen["gain"])
        cam_lock["locked"] = True
        cam_lock["probed_from_auto"] = shown
        if cam_lock.get("not_supported"):
            print(f"[camera][警告] 這些控制項設不到：{cam_lock['not_supported']}")
        if cam_lock.get("failed"):
            print(f"[camera][警告] 這些設定失敗：{cam_lock['failed']}")
        if cam_lock.get("set"):
            print(f"[camera] 已鎖定：{cam_lock['set']}")
    else:
        print("[camera][警告] 未鎖定自動曝光/白平衡，長場次會漂移，"
              "早期與晚期的畫面特性不同")

    # cv2.imshow 在沒有 DISPLAY 時不是拋例外，是直接 core dump。
    # 從 NoMachine 圖形桌面跑沒問題，純 SSH 連線跑會當場掛掉。
    preview = not args.no_preview
    if preview and not os.environ.get("DISPLAY"):
        if args.stream_port > 0:
            # 已經有 MJPEG 串流可以看畫面了，沒有視窗不構成問題
            preview = False
            print(f"[camera] DISPLAY 未設定，關閉視窗預覽，改用 MJPEG 串流")
        else:
            cap.release()
            print("[錯誤] DISPLAY 未設定，cv2.imshow 會讓程序直接崩潰（core dump），"
                  "而且沒有其他方式可以看到畫面。", file=sys.stderr)
            print("       三選一：加 --stream-port 8090 用瀏覽器看、"
                  "從 NoMachine 圖形桌面執行、或 --no-preview 盲錄。",
                  file=sys.stderr)
            return 1

    broadcaster = None
    if args.stream_port > 0:
        broadcaster = FrameBroadcaster()
        start_mjpeg_server(broadcaster, args.stream_port)

    if not args.no_throughput_check:
        # 預覽串流要先開：它每幀多做一次 JPEG 編碼，不含進來的話預檢會高估
        achieved = throughput_probe(cap, w, h, actual_fps, outdir)
        ratio = achieved / actual_fps if actual_fps else 0
        print(f"[camera] 寫檔實測 {achieved:.1f} fps / 相機 {actual_fps:.1f} fps "
              f"({ratio*100:.0f}%)")
        # 兩級門檻：小幅落後只是 replay 稍快，可接受；大幅落後會讓取樣行為失真。
        # 實測 1080p 只跟到 56%（replay 快 1.8 倍）是致命的，
        # 720p 跟到 93%（replay 快 7%）對準確率量測沒有實質影響。
        if ratio < 0.85:
            cap.release()
            print(f"[錯誤] 寫檔嚴重跟不上。檔案標頭會寫 {actual_fps:.0f}fps 但實際"
                  f"只有 {achieved:.1f}fps，replay 會以 "
                  f"{actual_fps/max(achieved,1):.1f} 倍速播放，取樣行為失真。",
                  file=sys.stderr)
            print(f"       降低解析度（--width 1280 --height 720）、改 "
                  f"--fps {int(achieved)}、關閉 --stream-port，"
                  f"或加 --no-throughput-check 強制繼續。", file=sys.stderr)
            return 1
        if ratio < 0.95:
            print(f"[camera][注意] 寫檔略慢於相機，replay 會快約 "
                  f"{(actual_fps/max(achieved,1)-1)*100:.0f}%。"
                  f"對準確率無實質影響，但延遲與 FPS 請以實機量測為準。")

    clips_fh = open(clips_path, "a" if done_ids else "w", newline="", encoding="utf-8")
    clips_w = csv.DictWriter(clips_fh, fieldnames=[
        "trial_id", "clip", "ground_truth", "kind", "condition", "angle", "note",
        "frames", "duration_s", "effective_fps", "bytes", "recorded_at"])
    if not done_ids:
        clips_w.writeheader()
    clips_fh.flush()

    # 接續錄製時相機會重新收斂，鎖到的曝光值可能與上一輪不同。覆蓋掉舊 manifest
    # 就再也看不出哪幾段是在哪組設定下錄的，所以每一輪各存一份。
    manifest_name = (f"manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                     if done_ids else "manifest.json")
    (outdir / manifest_name).write_text(json.dumps({
        "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S%z"),
        "operator": args.operator, "site_note": args.site_note,
        "trial_plan": args.trial_plan,
        "camera": {"device": args.device, "requested": f"{args.width}x{args.height}@{args.fps}",
                   "actual_width": w, "actual_height": h, "actual_fps": actual_fps,
                   "fourcc": "MJPG"},
        "camera_controls": cam_lock,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # MJPG：每幀獨立的 JPEG，沒有時間域壓縮。相機本來就吐 MJPG，
    # 再壓一次 H.264 會加上 DINOv2 看得到的偽影。
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = None
    clip_path: Optional[Path] = None
    clip_frames = 0
    clip_start = 0.0
    recorded = 0

    sig_next = outdir / "next_trial"
    sig_stop = outdir / "stop_clip"
    sig_discard = outdir / "discard_clip"
    for s in (sig_next, sig_stop, sig_discard):
        s.unlink(missing_ok=True)

    sysmon = TegraStatsSampler(
        outdir / f"sysmon_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    sysmon.start()

    print()
    print("  n = 開始下一筆   s = 停止這段   d = 丟棄重錄   q = 結束")
    print(f"  無頭訊號: touch {sig_next} / {sig_stop} / {sig_discard}")
    print()

    def start_clip() -> bool:
        nonlocal writer, clip_path, clip_frames, clip_start
        row = trials.advance()
        if row is None:
            print("[plan] 清單已全部錄完")
            return False
        # 檔名帶商品與角度，用眼睛掃目錄就看得出每段是什麼，
        # 不必回去對 clips.csv。空白換成連字號避免 shell 引號問題。
        slug = row["ground_truth"].replace(" ", "-").replace("/", "-")
        clip_path = (outdir /
                     f"{row['trial_id']}_{slug}_{row.get('angle', 'na')}"
                     f"_{row['condition']}.avi")
        writer = cv2.VideoWriter(str(clip_path), fourcc, actual_fps, (w, h))
        if not writer.isOpened():
            print(f"[錯誤] 無法建立 {clip_path}")
            writer = None
            return False
        clip_frames = 0
        clip_start = time.perf_counter()
        print(f"[rec] ● {row['trial_id']}  {row['ground_truth']} "
              f"[{row.get('angle', '-')}/{row['condition']}]"
              f"  {row.get('note', '')}")
        return True

    def stop_clip(discard: bool = False) -> None:
        nonlocal writer, clip_path, recorded
        if writer is None:
            return
        elapsed = time.perf_counter() - clip_start
        writer.release()
        writer = None
        row = trials.current()
        if discard:
            clip_path.unlink(missing_ok=True)
            # 退回同一筆，下次按 n 重錄
            trials.index -= 1
            print(f"[rec] ✗ 已丟棄 {clip_path.name}，同一筆可重錄")
            return
        size = clip_path.stat().st_size if clip_path.exists() else 0
        eff = clip_frames / elapsed if elapsed > 0 else 0.0
        # 寫檔跟不上時實際幀率會低於相機幀率，replay 會比真實情況快。
        # 差太多就要降解析度或改寫到更快的碟。
        flag = "  ⚠ 幀率偏低" if eff < actual_fps * 0.85 else ""
        print(f"[rec] ■ {row['trial_id']}  {clip_frames} 幀 / {elapsed:.1f}s "
              f"= {eff:.1f} fps  {size/1e6:.1f} MB{flag}")
        clips_w.writerow({
            "trial_id": row["trial_id"], "clip": str(clip_path),
            "ground_truth": row["ground_truth"], "kind": row["kind"],
            "condition": row["condition"], "angle": row.get("angle", ""),
            "note": row.get("note", ""),
            "frames": clip_frames, "duration_s": round(elapsed, 3),
            "effective_fps": round(eff, 2), "bytes": size,
            "recorded_at": round(now_ts(), 3)})
        clips_fh.flush()
        recorded += 1

    try:
      with KeyReader() as keys:
        if keys.enabled:
            print("  （偵測到終端機，可直接在這個 SSH 視窗按鍵操作）")
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[錯誤] 讀取影像失敗，中止。")
                break

            if writer is not None:
                writer.write(frame)
                clip_frames += 1

            for sig, act in ((sig_next, "n"), (sig_stop, "s"), (sig_discard, "d")):
                if sig.exists():
                    sig.unlink(missing_ok=True)
                    key = ord(act)
                    break
            else:
                key = -1

            view = frame.copy()
            row = trials.current()
            if writer is not None:
                cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
                status = (f"REC {row['trial_id']} {row['ground_truth']} "
                          f"[{row.get('angle','-')}/{row['condition']}]  "
                          f"{clip_frames} 幀")
                colour = (0, 0, 255)
            else:
                nxt = trials.rows[trials.index + 1] if trials.index + 1 < len(trials.rows) else None
                status = (f"待命  下一筆: {nxt['trial_id']} {nxt['ground_truth']} "
                          f"[{nxt.get('angle','-')}/{nxt['condition']}]"
                          if nxt else "待命  清單已錄完")
                colour = (0, 220, 255)
            cv2.putText(view, status, (60, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, colour, 2)
            cv2.putText(view, f"已完成 {recorded}/{len(trials.rows)}   n=錄 s=停 d=丟棄 q=結束",
                        (60, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            if preview:
                cv2.imshow("Smart Cart — 錄製", view)
            if broadcaster is not None:
                broadcaster.update(view)

            # 按鍵來源優先序：檔案訊號 → 終端機 → 預覽視窗。
            # SSH 情境下只有前兩者會有作用。
            if key == -1:
                key = keys.get()
            if key == -1 and preview:
                key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                if writer is None:
                    start_clip()
                else:
                    # 錄製中按 n 原本靜默無反應，操作者會以為已經換到下一筆，
                    # 結果兩筆的畫面被錄進同一個檔案。明講比較安全。
                    print("[rec] 這一段還在錄，請先按 s 停止存檔，再按 n 進下一筆。")
            elif key == ord("s"):
                if writer is None:
                    print("[rec] 目前沒有在錄製。按 n 開始下一筆。")
                else:
                    stop_clip()
            elif key == ord("d"):
                stop_clip(discard=True)
    except KeyboardInterrupt:
        print("\n收到 Ctrl-C。")
    finally:
        if writer is not None:
            print("[rec] 結束前仍在錄製，自動收尾這一段。")
            stop_clip()
        cap.release()
        sysmon.stop()
        if preview:
            cv2.destroyAllWindows()
        clips_fh.close()

    sysm = sysmon.summary()
    if sysm:
        g, t = sysm.get("gpu_pct"), sysm.get("tj_c")
        print(f"\n資源：CPU mean {sysm['cpu_avg_pct']['mean']}%"
              + (f"  GPU mean {g['mean']}%" if g else "")
              + (f"  溫度 max {t['max']}°C" if t else ""))
    print(f"\n本輪錄製 {recorded} 段，清單累計寫於 {clips_path}")
    print(f"replay: python3 main.py --source-list {clips_path} --measure <dir>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
