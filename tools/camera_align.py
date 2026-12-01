#!/usr/bin/env python3
"""
相機對位：把參考畫面的邊緣（紅線）疊在即時畫面上，用瀏覽器邊看邊調相機。

移動過相機或籃子、要回到某次錄影的架設時用。紅線是參考畫面的籃框與背景輪廓，
把相機調到即時畫面的籃子和紅線籃框重合即可。背景物（路由器、紙張）常被挪動，
只當參考；以籃框為準。

畫面上的參考線：
  紅線      參考畫面的邊緣（Canny）
  綠色直線  畫面中心
  橘色直線  左右建議邊界（--margin，預設 150 px）
  紫色橫線  參考畫面的近端籃框高度（--near-rim-y，不給就不畫）

用法（從 repo 根目錄，在 AGX 上）：
    python3 tools/camera_align.py serve --ref <AGX_DATA>/camera_align/ref_<日期>.png
    python3 tools/camera_align.py serve --ref <錄影檔>.avi --near-rim-y 592
    python3 tools/camera_align.py snap --out <AGX_DATA>/camera_align/ref_<日期>.png

serve 開 http://<jetson>:8092/ （?mode=edge 預設、blend 半透明疊圖、raw 只有參考線）。
--ref 可以是圖片或影片（取第一幀）。停止用 Ctrl+C 或 kill <pid>；
執行期間占著相機，錄影前要先停掉。
snap 從相機拍一張存起來，當作之後的參考畫面。
操作說明見 docs/MEASUREMENT.md「相機對位」。
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parent.parent

DEFAULT_DEVICE = "/dev/v4l/by-id/usb-046d_Logitech_StreamCam_A6CF8855-video-index0"
DEFAULT_PORT = 8092          # 8090 web 容器、8091 錄影預覽
VIDEO_EXT = (".avi", ".mp4", ".mkv", ".mov")
MODES = ("edge", "blend", "raw")

RED = (0, 0, 255)
GREEN = (0, 255, 0)
ORANGE = (0, 200, 255)
PURPLE = (255, 0, 255)


# ── 參考畫面 ─────────────────────────────────────────────────────────────────

def load_reference(path: Path, width: int, height: int) -> np.ndarray:
    """讀參考畫面（圖片或影片第一幀），縮放到相機解析度。"""
    import cv2
    path = Path(path)
    if path.suffix.lower() in VIDEO_EXT:
        cap = cv2.VideoCapture(str(path))
        ok, img = cap.read()
        cap.release()
        if not ok:
            img = None
    else:
        img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"讀不到參考畫面 {path}")
    if img.shape[:2] != (height, width):
        img = cv2.resize(img, (width, height))
    return img


def edge_mask(img: np.ndarray, low: int = 80, high: int = 160) -> np.ndarray:
    """參考畫面的邊緣遮罩（bool），加粗一點讓細鐵線在瀏覽器上看得清楚。"""
    import cv2
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), low, high)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    return edges > 0


# ── 疊圖 ─────────────────────────────────────────────────────────────────────

def draw_guides(img: np.ndarray, margin: int, near_rim_y: Optional[int], label: str) -> np.ndarray:
    import cv2
    h, w = img.shape[:2]
    cv2.line(img, (w // 2, 0), (w // 2, h), GREEN, 2)
    cv2.putText(img, "center", (w // 2 + 6, 30), 0, 0.8, GREEN, 2)
    if 0 < margin < w // 2:
        for x in (margin, w - margin):
            cv2.line(img, (x, 0), (x, h), ORANGE, 1)
    if near_rim_y is not None and 0 <= near_rim_y < h:
        cv2.line(img, (0, near_rim_y), (w, near_rim_y), PURPLE, 1)
        cv2.putText(img, "ref near rim", (10, max(near_rim_y - 7, 20)), 0, 0.7, PURPLE, 2)
    if label:
        cv2.putText(img, label, (10, 30), 0, 0.8, RED, 2)
    return img


def compose(frame: np.ndarray, ref: np.ndarray, edges: np.ndarray, mode: str,
            margin: int, near_rim_y: Optional[int], label: str) -> np.ndarray:
    """依模式產生一張疊圖，不改動傳入的 frame。"""
    import cv2
    if mode not in MODES:
        raise ValueError(f"mode 只能是 {MODES}，收到 {mode!r}")
    if frame.shape != ref.shape:
        frame = cv2.resize(frame, (ref.shape[1], ref.shape[0]))
    if mode == "blend":
        out = cv2.addWeighted(frame, 0.5, ref, 0.5, 0)
    else:
        out = frame.copy()
        if mode == "edge":
            out[edges] = RED
    return draw_guides(out, margin, near_rim_y, f"red = {label}" if mode == "edge" else "")


# ── 指令 ─────────────────────────────────────────────────────────────────────

def open_camera(args):
    sys.path.insert(0, str(REPO / "scripts"))
    from record_trials import open_camera as _open
    return _open(args.device, args.width, args.height, args.fps)


# 瀏覽器每 0.2 秒抓一張 /frame.jpg，載入完成才換上去：某一張失敗時畫面停在上一張，
# 不會像 multipart 串流那樣一斷線就整片黑掉
PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Camera align</title><body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
<div style="padding:8px">mode: <a href="/?mode=edge" style="color:#8cf">edge</a> |
<a href="/?mode=blend" style="color:#8cf">blend</a> | <a href="/?mode=raw" style="color:#8cf">raw</a>
　ref: {label}　<span id=s style="color:#888"></span></div>
<img id=v style="width:100%;max-width:{width}px;display:block">
<script>
const v = document.getElementById('v'), s = document.getElementById('s');
const mode = new URLSearchParams(location.search).get('mode') || 'edge';
let last = Date.now();
function next() {{
  const im = new Image();
  im.onload = () => {{ v.src = im.src; last = Date.now(); s.textContent = ''; setTimeout(next, {interval}); }};
  im.onerror = () => setTimeout(next, 500);
  im.src = '/frame.jpg?mode=' + mode + '&t=' + Date.now();
}}
setInterval(() => {{ if (Date.now() - last > 3000) s.textContent = '連線中斷，重試中…'; }}, 1000);
next();
</script></body>"""


def cmd_serve(args) -> int:
    import cv2
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    ref = load_reference(Path(args.ref), args.width, args.height)
    edges = edge_mask(ref)
    label = Path(args.ref).stem[:40]
    latest = {"frame": None}
    lock = threading.Lock()
    stop = threading.Event()
    cap = open_camera(args)

    def grab():
        while not stop.is_set():
            ok, f = cap.read()
            if ok:
                with lock:
                    latest["frame"] = f

    def render(mode: str) -> Optional[bytes]:
        with lock:
            f = latest["frame"]
        if f is None:
            return None
        out = compose(f, ref, edges, mode, args.margin, args.near_rim_y, label)
        return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, args.quality])[1].tobytes()

    page = PAGE.format(label=label, width=args.width,
                       interval=int(1000 / max(args.view_fps, 1))).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            mode = parse_qs(u.query).get("mode", ["edge"])[0]
            if mode not in MODES:
                mode = "edge"
            if u.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(page)
                return
            if u.path == "/frame.jpg":
                jpg = render(mode)
                if jpg is None:
                    self.send_error(503, "camera not ready")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(jpg)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if u.path != "/stream":
                self.send_error(404)
                return
            # 連續串流（舊介面，給腳本抓圖用）
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while not stop.is_set():
                    jpg = render(mode)
                    if jpg:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / max(args.view_fps, 1))
            except (BrokenPipeError, ConnectionResetError):
                pass

    # 背景執行（&）時 SIGINT 會被 shell 忽略，所以 kill <pid>（SIGTERM）也要能正常收尾、放掉相機
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    grabber = threading.Thread(target=grab, daemon=True)
    grabber.start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"[align] 參考畫面 {args.ref}", flush=True)
    print(f"[align] 瀏覽器開 http://<jetson>:{args.port}/ ，Ctrl+C 停止（停止後才能錄影）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        stop.set()
        grabber.join(timeout=2)          # 讀取中的 cap.read() 被 release 會讓 OpenCV abort
        cap.release()
    return 0


def cmd_snap(args) -> int:
    import cv2
    out = Path(args.out)
    if out.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        print("[錯誤] --out 要是 .png 或 .jpg", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    cap = open_camera(args)
    frame, t0 = None, time.time()
    try:
        # 自動曝光要有影像流過才會收斂
        while time.time() - t0 < args.settle or frame is None:
            ok, f = cap.read()
            if ok:
                frame = f
            elif time.time() - t0 > args.settle + 5:
                break
    finally:
        cap.release()
    if frame is None:
        print("[錯誤] 相機讀不到影像", file=sys.stderr)
        return 1
    if not cv2.imwrite(str(out), frame):
        print(f"[錯誤] 寫不進 {out}", file=sys.stderr)
        return 1
    print(f"[align] {frame.shape[1]}x{frame.shape[0]} → {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="相機對位：參考畫面紅線疊在即時畫面上（操作見 docs/MEASUREMENT.md「相機對位」）")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "snap"):
        s = sub.add_parser(name, help="開瀏覽器對位畫面" if name == "serve" else "拍一張存成參考畫面")
        s.add_argument("--device", default=DEFAULT_DEVICE)
        s.add_argument("--width", type=int, default=1280)
        s.add_argument("--height", type=int, default=720)
        s.add_argument("--fps", type=int, default=30)
        if name == "serve":
            s.add_argument("--ref", required=True, help="參考畫面：圖片，或影片（取第一幀）")
            s.add_argument("--port", type=int, default=DEFAULT_PORT)
            s.add_argument("--margin", type=int, default=150, help="左右建議邊界（px，0=不畫）")
            s.add_argument("--near-rim-y", type=int, default=None, help="參考畫面近端籃框的 y（px）")
            s.add_argument("--view-fps", type=float, default=5, help="瀏覽器更新率（張／秒）；Wi-Fi 不穩時調低")
            s.add_argument("--quality", type=int, default=70, help="JPEG 畫質")
        else:
            s.add_argument("--out", required=True, help="<AGX_DATA>/camera_align/ref_<日期>.png")
            s.add_argument("--settle", type=float, default=3.0, help="開相機後等自動曝光收斂的秒數")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"serve": cmd_serve, "snap": cmd_snap}[args.cmd](args)
    except (ValueError, RuntimeError) as e:
        print(f"[align][錯誤] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
