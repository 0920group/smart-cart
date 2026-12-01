"""
無頭環境下的畫面預覽：把最新一幀以 MJPEG 推給瀏覽器。

SSH 連線沒有 DISPLAY，cv2.imshow 在那種環境不是拋例外而是直接 core dump，
所以需要另一條看畫面的路。原本只有 main.py 需要，錄製工具同樣需要——
盲錄等於白錄，操作者必須看得到商品有沒有進到辨識區。
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
import numpy as np


class FrameBroadcaster:
    """執行緒安全的最新標註幀持有者，供 MJPEG handler 取用。"""

    def __init__(self, jpeg_quality: int = 80):
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._quality = jpeg_quality

    def update(self, frame_bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr,
                               [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if ok:
            with self._lock:
                self._jpeg = buf.tobytes()

    def latest(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg


def start_mjpeg_server(broadcaster: FrameBroadcaster, port: int) -> None:
    """背景執行緒啟動 MJPEG server：/stream 為串流、/ 為簡易預覽頁。"""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):   # 靜音 access log
            pass

        def do_GET(self):
            # dashboard 斷線重連時帶 ?r=N：同一個網址瀏覽器會直接拿快取的最後一張，不會真的重連
            if self.path.split("?", 1)[0] == "/stream":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    while True:
                        jpeg = broadcaster.latest()
                        if jpeg is None:
                            time.sleep(0.1)
                            continue
                        self.wfile.write(b"--FRAME\r\n")
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(jpeg)))
                        self.end_headers()
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        time.sleep(1 / 15)          # 串流上限 15 fps，減少頻寬
                except (BrokenPipeError, ConnectionResetError):
                    pass                             # 觀看者關閉分頁
            elif self.path == "/":
                body = (b"<html><body style='margin:0;background:#111'>"
                        b"<img src='/stream' style='max-width:100%'>"
                        b"</body></html>")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

    server = ThreadingHTTPServer(("0.0.0.0", port), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"[MJPEG] 標註畫面串流: http://<host>:{port}/  （容器需發布此埠）")
