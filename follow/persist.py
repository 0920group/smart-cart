"""--persist-logs（PERSIST_LOGS=1，預設關閉）：紀錄邊跑邊落盤，突然斷電時不要全丟。

背景執行緒寫檔，每 1 s flush、每 5 s fsync；fsync 可能卡幾十毫秒，所以不放主迴圈。佇列滿時丟列，
所以結束時仍由 follow.runner.write_rows 完整重寫一次，最後的 per_frame.csv 與關閉時完全相同。
即使 fsync，斷電時最多仍可能丟最後約 5 s。
"""
from __future__ import annotations

import csv
import json
import os
import queue
import threading
import time
from typing import Callable, Optional, Sequence

FLUSH_S = 1.0
FSYNC_S = 5.0


class PeriodicSync:
    """tick(fh) 由寫檔執行緒呼叫：到時間才 flush／fsync。"""

    def __init__(self, flush_s: float = FLUSH_S, fsync_s: float = FSYNC_S, clock: Callable[[], float] = time.monotonic):
        self.flush_s, self.fsync_s, self.clock = flush_s, fsync_s, clock
        now = clock()
        self._next_flush, self._next_fsync = now + flush_s, now + fsync_s
        self.flushes = 0
        self.fsyncs = 0

    def tick(self, fh) -> None:
        now = self.clock()
        if now >= self._next_flush:
            fh.flush()
            self.flushes += 1
            self._next_flush = now + self.flush_s
        if now >= self._next_fsync:
            fh.flush()
            os.fsync(fh.fileno())
            self.fsyncs += 1
            self._next_fsync = now + self.fsync_s


class FrameRowStreamer:
    """per_frame.csv 邊跑邊寫。log() 不阻塞。close() 之後呼叫端照常用 write_rows 完整重寫。"""

    def __init__(self, out_dir: str, fields: Sequence[str], *, queue_max: int = 5000, sync: Optional[PeriodicSync] = None):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "per_frame.csv")
        self.fields = list(fields)
        self._queue: queue.Queue = queue.Queue(maxsize=queue_max)
        self._sync = sync
        self.logged = 0
        self.written = 0
        self.dropped = 0
        self.error: Optional[str] = None
        self._closed = False
        self._started = threading.Event()
        self._thread = threading.Thread(target=self._work, name="follow-per-frame", daemon=True)
        self._thread.start()
        self._started.wait(timeout=2.0)       # 開跑就有表頭

    def log(self, row: dict) -> bool:
        if self._closed:
            return False
        self.logged += 1
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1
            return False
        return True

    def _work(self) -> None:
        sync = self._sync or PeriodicSync()
        try:
            with open(self.path, "w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.fields)
                writer.writeheader()
                fh.flush()
                self._started.set()
                while True:
                    try:
                        row = self._queue.get(timeout=0.25)
                    except queue.Empty:
                        row = False
                    if row is None:
                        break
                    if row is not False and self.error is None:
                        writer.writerow(row)
                        self.written += 1
                    if self.error is None:
                        sync.tick(fh)
        except Exception as exc:  # noqa: BLE001 - 記錄失敗不能拖垮跟隨
            self.error = repr(exc)
            self._started.set()

    def close(self, timeout_s: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=timeout_s)

    def stats(self) -> dict:
        return {"logged": self.logged, "written": self.written, "dropped_queue_full": self.dropped, "error": self.error}


def write_partial_meta(out_dir: str, content: dict) -> str:
    """啟動時寫 meta.partial.json 並 fsync（結束時仍照常寫 meta.json；這個檔不刪）。"""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "meta.partial.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(content, fh, indent=2, ensure_ascii=False, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


__all__ = ["FLUSH_S", "FSYNC_S", "FrameRowStreamer", "PeriodicSync", "write_partial_meta"]
