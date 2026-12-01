"""--record-raw：實機時錄 vision 實際處理的原始幀，錄出來的檔可以 replay。"""

import cv2
import numpy as np

from main import RawFrameWriter


def test_writes_readable_mjpg(tmp_path):
    path = str(tmp_path / "sub" / "raw.avi")
    w = RawFrameWriter(path, 30.0, (64, 48))
    for i in range(10):
        w.write(np.full((48, 64, 3), i * 20, np.uint8))
    w.close()
    assert w.written == 10 and w.dropped == 0
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == 10


def test_full_queue_drops_and_counts(tmp_path):
    w = RawFrameWriter(str(tmp_path / "raw.avi"), 30.0, (64, 48), queue_frames=1)
    for _ in range(200):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.close()
    assert w.written + w.dropped == 200


def test_writer_keeps_copy(tmp_path):
    """主迴圈之後會在同一個陣列上畫框，佇列裡要是複本。"""
    w = RawFrameWriter(str(tmp_path / "raw.avi"), 30.0, (64, 48))
    f = np.zeros((48, 64, 3), np.uint8)
    w.write(f)
    f[:] = 255
    w.close()
    cap = cv2.VideoCapture(str(tmp_path / "raw.avi"))
    ok, got = cap.read()
    cap.release()
    assert ok and got.mean() < 30
