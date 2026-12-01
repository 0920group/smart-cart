"""runner --save-video（follow/frame_saver.py）：背景寫檔、佇列滿就丟、各種結束方式都關檔。"""
import csv
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow import runner as R
from follow.frame_saver import FrameSaver, persons_field

INTR = R.Intrinsics(width=1280, height=720, fx=900.0, fy=900.0, ppx=640.0, ppy=360.0)


def img(k):
    return np.full((720, 1280, 3), (k * 5) % 255, np.uint8)


def read_video(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    n, shape = 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        shape = frame.shape
    cap.release()
    return n, shape


def read_index(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# --- FrameSaver 本身 ---------------------------------------------------------------------
def test_rate_limit_and_index(tmp_path):
    s = FrameSaver(str(tmp_path))
    persons = [make_person(track_id=3, cx=400), make_person(track_id=None)]
    for k in range(60):                                   # 30 fps × 2 s
        s.offer(k, k / 30.0, img(k), persons)
    s.close()
    rows = read_index(tmp_path / "camera_frames.csv")
    assert [int(r["frame_number"]) for r in rows] == list(range(0, 60, 3))
    assert [float(r["t_rel_s"]) for r in rows] == pytest.approx([k / 10 for k in range(20)], abs=1e-4)
    assert [int(r["index"]) for r in rows] == list(range(20))
    assert rows[0]["persons"] == "3:310.0:150.0:490.0:570.0"
    n, shape = read_video(tmp_path / "camera.mp4")
    assert n == 20 and shape == (360, 640, 3)
    st = s.stats()
    assert st["saved"] == 20 and st["dropped_queue_full"] == 0 and st["offered"] == 60


def _null_writer():
    return (lambda image: None), (lambda: None)


@pytest.mark.parametrize("steps", [(1, 2), (2,), (1, 2, 2), (3,)])   # 處理速率都 ≥ 10 fps
def test_saved_rate_matches_declared_fps(tmp_path, steps):
    """實車 dry run：30 fps 相機、處理約 20 fps，舊的「上一張 + 0.1 s」只存到 8.9 張/秒，
    但 VideoWriter 宣告 10 fps，影片直接播放快 12%。存檔速率要等於宣告的 max_fps。"""
    s = FrameSaver(str(tmp_path), writer_factory=_null_writer, queue_max=5000)   # 只測取樣，不測佇列
    fn, k = 0, 0
    while fn / 30.0 <= 100.0:                              # 30 fps 格點上、依 steps 跳幀處理
        s.offer(fn, fn / 30.0, None)
        fn += steps[k % len(steps)]
        k += 1
    s.close()
    rows = read_index(tmp_path / "camera_frames.csv")
    span = float(rows[-1]["t_rel_s"]) - float(rows[0]["t_rel_s"])
    assert (len(rows) - 1) / span == pytest.approx(s.max_fps, rel=0.01)
    assert len(rows) == 1001                               # 0.0 … 100.0 s，每個 0.1 s 時槽一張


def test_queue_full_drops_without_blocking(tmp_path):
    gate = threading.Event()

    def slow_writer():
        def write(image):
            gate.wait(5.0)                                # 寫檔卡住
        return write, lambda: None

    s = FrameSaver(str(tmp_path), queue_max=3, writer_factory=slow_writer)
    t0 = time.perf_counter()
    for k in range(200):
        s.offer(k, k * 0.2, img(0))                        # 每張都超過 0.1 s 間隔，全部想排進去
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, "offer 不可以等待寫檔"
    assert s.dropped >= 190
    gate.set()
    s.close()
    assert s.saved == s.accepted and s.saved <= 4


def test_writer_error_does_not_raise_in_main_loop(tmp_path):
    def broken():
        raise RuntimeError("no codec")

    s = FrameSaver(str(tmp_path), writer_factory=broken)
    s.offer(0, 0.0, img(0))
    s.close()
    assert "no codec" in s.stats()["error"] and s.saved == 0


def test_close_is_idempotent(tmp_path):
    s = FrameSaver(str(tmp_path))
    s.offer(0, 0.0, img(0))
    s.close()
    s.close()
    assert s.offer(1, 1.0, img(1)) is False
    assert read_video(tmp_path / "camera.mp4")[0] == 1


def test_persons_field_skips_untracked():
    assert persons_field([make_person(track_id=None)]) == ""


# --- runner：只有 --live 可以用、各種結束方式都關檔 ---------------------------------------------
class Src:
    intrinsics = INTR
    depth_scale = 0.001
    timestamp_domain = "fake"
    finished = False

    def __init__(self, fail_on=None, exc=KeyboardInterrupt):
        self.i = 0
        self.fail_on, self.exc = fail_on, exc

    def read(self):
        self.i += 1
        if self.fail_on is not None and self.i == self.fail_on:
            raise self.exc() if self.exc is KeyboardInterrupt else self.exc("boom")
        return R.SourceFrame(now=(self.i - 1) / 30.0, color_bgr=img(self.i),
                             depth_m=np.full((720, 1280), 2.0, np.float32), intrinsics=INTR,
                             frame_number=self.i)

    def close(self):
        pass


@pytest.fixture
def fakes(monkeypatch):
    class Scorer(FakeScorer):
        class encoder:
            providers = ["Fake"]

    class Perc:
        def process(self, image):
            return [make_person(track_id=1)]

    monkeypatch.setattr(R, "resolve_reid_onnx", lambda explicit=None: Path("fake.onnx"))
    monkeypatch.setattr(R, "build_scorer", lambda path, config: Scorer())
    monkeypatch.setattr(R, "build_perception", lambda detector: Perc())

    def use(src):
        monkeypatch.setattr(R, "LiveRealSenseSource", lambda: src)
    return use


def _check_outputs(out, frames):
    meta = json.loads((out / "meta.json").read_text())
    sv = meta["save_video"]
    assert sv["enabled"] and sv["saved"] >= 1 and sv["dropped_queue_full"] == 0
    idx = read_index(out / "camera_frames.csv")
    n, shape = read_video(out / "camera.mp4")
    assert n == sv["saved"] == len(idx) and shape == (360, 640, 3)
    assert meta["frames"] == frames
    # 對照表：每一張落在不同的 0.1 s 時槽，frame_number 都是 runner 處理過的幀
    slots = [int(float(r["t_rel_s"]) / 0.1 + 1e-6) for r in idx]
    assert all(b > a for a, b in zip(slots, slots[1:]))
    with open(out / "per_frame.csv", newline="") as fh:
        processed = {r["frame_number"] for r in csv.DictReader(fh)}
    assert {r["frame_number"] for r in idx} <= processed
    assert idx[0]["persons"].startswith("1:")
    return meta


def test_normal_end_closes_video(fakes, tmp_path):
    fakes(Src())
    out = tmp_path / "o"
    assert R.main(["--live", "--save-video", "--out-dir", str(out), "--detector", "x",
                   "--max-seconds", "1"]) == 0
    meta = _check_outputs(out, 31)                        # t = 0 … 1.0 s（含端點）
    assert meta["save_video"]["saved"] == 11              # 0.0, 0.1, …, 1.0


def test_ctrl_c_closes_video(fakes, tmp_path):
    fakes(Src(fail_on=20))
    out = tmp_path / "o"
    assert R.main(["--live", "--save-video", "--out-dir", str(out), "--detector", "x"]) == 130
    _check_outputs(out, 19)


def test_exception_still_closes_video(fakes, tmp_path):
    fakes(Src(fail_on=15, exc=ValueError))
    out = tmp_path / "o"
    with pytest.raises(ValueError):
        R.main(["--live", "--save-video", "--out-dir", str(out), "--detector", "x"])
    n, _ = read_video(out / "camera.mp4")                 # 沒有 --ros2 時例外照舊拋出，但影片已關閉可讀
    assert n == len(read_index(out / "camera_frames.csv")) == 5


def test_without_flag_no_video(fakes, tmp_path):
    fakes(Src())
    out = tmp_path / "o"
    assert R.main(["--live", "--out-dir", str(out), "--detector", "x", "--max-seconds", "0.3"]) == 0
    assert not (out / "camera.mp4").exists()
    assert json.loads((out / "meta.json").read_text())["save_video"] == {"enabled": False}


def test_save_video_requires_live(tmp_path, capsys):
    code = R.main(["--bag", "x.db3", "--save-video", "--out-dir", str(tmp_path / "o"), "--detector", "x"])
    assert code == 2
    assert "--live" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_hidden_flag_not_in_help(capsys):
    with pytest.raises(SystemExit):
        R.parse_args(["--help"])
    help_text = capsys.readouterr().out
    assert "--save-video" in help_text and "--save-video-any-source" not in help_text
