"""runner --cmd-log：逐筆記錄實際送出的速度指令（O2，預設關閉）。

guard_* 欄位是當下收到的最新一則車上 guard 狀態（runner 開 --cmd-log 時才訂閱 /cmd_vel_guard/status）。

per_frame.csv 記的是 pipeline 算出來的指令，也就是 bridge 夾限與 odom 閘之前的值；
這裡記的是 bridge 真的交給 publisher 的值，以及當下的 odom 狀態，主迴圈與看門狗
每送一次都寫一列。主迴圈兩次送出的間隔超過 stall_threshold_s 時，另寫一列 stall。

和 frame_saver 同一個模式：呼叫端只 put_nowait 進有上限的佇列，寫檔在背景執行緒；
佇列滿就丟掉並計數（stats() 的 dropped_queue_full，runner 寫進 meta.json）。
**呼叫端絕不等待。**
"""
from __future__ import annotations

import csv
import os
import queue
import threading
from typing import Optional

from ..persist import PeriodicSync

FILENAME = "cmd_log.csv"
FIELDS = [
    "source", "t_mono", "frame_number",
    "req_linear", "req_angular", "sent_linear", "sent_angular",
    "odom_gated", "zero_reason", "odom_age_s",
    "odom_x", "odom_y", "odom_yaw", "odom_linear", "odom_angular",
    "publish_s", "stall_s",
    # 車上 guard 的最新狀態（cmd_vel_guard/status，；obstacle_r1 項目 F）。從未收到時留空。
    "guard_msg_age_s", "guard_enabled", "guard_scan_age_s", "guard_nearest_front_m", "guard_action",
]


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


class CmdLogger:
    def __init__(self, out_dir: str, *, queue_max: int = 2000, persist: bool = False):
        self.path = os.path.join(out_dir, FILENAME)
        os.makedirs(out_dir, exist_ok=True)
        self._queue: queue.Queue = queue.Queue(maxsize=queue_max)
        self.logged = 0
        self.written = 0
        self.dropped = 0
        self.error: Optional[str] = None
        self._closed = False
        self._persist = persist          # --persist-logs：定期 flush、fsync（follow/persist.py）
        self._thread = threading.Thread(target=self._work, name="follow-cmd-log", daemon=True)
        self._thread.start()

    def log(self, row: dict) -> bool:
        """不會阻塞；回傳這一列有沒有排進佇列。"""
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
        with open(self.path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(FIELDS)
            sync = PeriodicSync() if self._persist else None
            while True:
                try:
                    row = self._queue.get() if sync is None else self._queue.get(timeout=0.25)
                except queue.Empty:
                    row = False
                if row is None:
                    break
                if self.error is not None:
                    continue
                try:
                    if row is not False:
                        writer.writerow([_fmt(row.get(k)) for k in FIELDS])
                        self.written += 1
                    if sync is not None:
                        sync.tick(fh)
                except Exception as exc:  # noqa: BLE001 - 記錄失敗不能拖垮跟隨
                    self.error = repr(exc)

    def close(self, timeout_s: float = 5.0) -> None:
        """可以重複呼叫。結束時可以等：佇列會被背景執行緒清空。"""
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=timeout_s)

    def stats(self) -> dict:
        return {"path": self.path, "logged": self.logged, "written": self.written,
                "dropped_queue_full": self.dropped, "error": self.error}


__all__ = ["CmdLogger", "FIELDS", "FILENAME"]
