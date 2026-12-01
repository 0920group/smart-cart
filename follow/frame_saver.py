"""runner --save-video：把相機彩色畫面縮小後存成影片，事後用
疊圖工具疊上決策（報告影片用）。

主迴圈只做兩件事：依 t_rel_s 判斷要不要存這一張（每秒最多 max_fps 張），以及
put_nowait 進有上限的佇列。取樣時槽對齊固定格線（0、1/max_fps、2/max_fps …），每個時槽存
第一張落在裡面的幀；不是「上一張 + 1/max_fps」——來源是 30 fps 的格點，那樣下一張常落在
+0.133 s，平均只剩約 8.9 張/秒，與 VideoWriter 宣告的 max_fps 不符，影片直接播放會偏快。佇列滿了就丟掉這張並計數，**主迴圈絕不等待**。縮圖、
編碼、寫 camera_frames.csv 都在背景執行緒做。

camera_frames.csv：index, frame_number, t_rel_s, persons。persons 是這一幀所有人的
bbox（"tid:x1:y1:x2:y2;..."，原始影像座標），render_overlay 用它畫框。

close() 可以重複呼叫；runner 在任何結束方式（正常、Ctrl+C、例外）都會呼叫它，
影片檔才會完整關閉、可以播放。
"""
from __future__ import annotations

import csv
import math
import os
import queue
import threading
from typing import Optional, Sequence

from .persist import PeriodicSync

FOURCC = "mp4v"
EXT = "mp4"


def persons_field(persons: Sequence) -> str:
    return ";".join(f"{p.track_id}:{p.bbox[0]:.1f}:{p.bbox[1]:.1f}:{p.bbox[2]:.1f}:{p.bbox[3]:.1f}"
                    for p in persons if p.track_id is not None)


class FrameSaver:
    def __init__(self, out_dir: str, *, width: int = 640, height: int = 360, max_fps: float = 10.0,
                 queue_max: int = 30, writer_factory=None, persist: bool = False):
        self.out_dir = out_dir
        self.width, self.height = width, height
        self.max_fps = max_fps
        self.video_path = os.path.join(out_dir, f"camera.{EXT}")
        self.index_path = os.path.join(out_dir, "camera_frames.csv")
        self._queue: queue.Queue = queue.Queue(maxsize=queue_max)
        self._next_t: Optional[float] = None
        self.offered = 0
        self.accepted = 0
        self.saved = 0
        self.dropped = 0
        self.error: Optional[str] = None
        self._closed = False
        self._persist = persist          # --persist-logs：camera_frames.csv 定期 flush、fsync
        self._writer_factory = writer_factory or self._cv2_writer
        os.makedirs(out_dir, exist_ok=True)
        self._thread = threading.Thread(target=self._work, name="follow-frame-saver", daemon=True)
        self._thread.start()

    # -- 主迴圈 -------------------------------------------------------------------------
    def offer(self, frame_number: int, t_rel_s: float, image, persons: Sequence = ()) -> bool:
        """每一幀呼叫一次。不會阻塞；回傳這一張有沒有排進佇列。"""
        if self._closed:
            return False
        self.offered += 1
        if self._next_t is not None and t_rel_s < self._next_t - 1e-9:
            return False
        try:
            self._queue.put_nowait((frame_number, t_rel_s, image, persons_field(persons)))
        except queue.Full:
            self.dropped += 1
            return False
        self._next_t = self._slot_end(t_rel_s)
        self.accepted += 1
        return True

    def _slot_end(self, t_rel_s: float) -> float:
        """t_rel_s 所在時槽的結束時間，也就是下一個時槽的開始。"""
        period = 1.0 / self.max_fps
        return (math.floor(t_rel_s / period + 1e-6) + 1) * period

    # -- 背景執行緒 -----------------------------------------------------------------------
    def _cv2_writer(self):
        import cv2  # noqa: PLC0415

        w = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*FOURCC), self.max_fps,
                            (self.width, self.height))
        if not w.isOpened():
            raise RuntimeError(f"無法開啟影片輸出 {self.video_path}（{FOURCC}）")

        def write(img):
            if img.shape[1] != self.width or img.shape[0] != self.height:
                img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
            w.write(img)

        return write, w.release

    def _work(self) -> None:
        write = release = None
        fh = open(self.index_path, "w", newline="")
        idx = csv.writer(fh)
        idx.writerow(["index", "frame_number", "t_rel_s", "persons"])
        sync = PeriodicSync() if self._persist else None
        try:
            while True:
                try:
                    item = self._queue.get() if sync is None else self._queue.get(timeout=0.25)
                except queue.Empty:
                    item = False
                if item is None:
                    break
                if self.error is not None:
                    continue
                if item is False:
                    self._sync_tick(sync, fh)
                    continue
                fn, t, img, persons = item
                try:
                    if write is None:
                        write, release = self._writer_factory()
                    write(img)
                except Exception as exc:  # noqa: BLE001 - 寫檔失敗不能拖垮跟隨
                    self.error = repr(exc)
                    continue
                idx.writerow([self.saved, fn, f"{t:.4f}", persons])
                self.saved += 1
                if sync is not None:
                    self._sync_tick(sync, fh)
        finally:
            if release is not None:
                release()
            fh.close()

    def _sync_tick(self, sync, fh) -> None:
        try:
            sync.tick(fh)
        except Exception as exc:  # noqa: BLE001 - 記錄失敗不能拖垮跟隨
            self.error = repr(exc)

    def close(self, timeout_s: float = 10.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)            # 結束時可以等：佇列會被背景執行緒清空
        self._thread.join(timeout=timeout_s)

    def stats(self) -> dict:
        return {"path": self.video_path, "index": self.index_path, "codec": FOURCC,
                "size": [self.width, self.height], "max_fps": self.max_fps,
                "offered": self.offered, "accepted": self.accepted, "saved": self.saved,
                "dropped_queue_full": self.dropped, "error": self.error}


__all__ = ["FrameSaver", "persons_field"]
