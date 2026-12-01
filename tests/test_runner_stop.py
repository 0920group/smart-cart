"""runner 的停止與中斷：--max-seconds 對即時來源也生效；Ctrl+C 時照常寫出已處理的幀。

不碰相機、不載模型：main() 用到的模型載入與來源都換成假的，其餘（DepthSampler、
FollowPipeline、狀態機、寫檔）都是真的。
"""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow import runner as R
from follow.runner import Intrinsics, SourceFrame, frames

INTR = Intrinsics(width=1280, height=720, fx=908.52, fy=908.73, ppx=627.24, ppy=345.75)
DT = 1.0 / 30.0


def make_frame(i):
    return SourceFrame(
        now=i * DT,
        color_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        depth_m=np.full((720, 1280), 2.0, dtype=np.float32),
        intrinsics=INTR,
        frame_number=i,
    )


class EndlessLiveSource:
    """像即時相機一樣一直給幀，自己不會結束；可以指定第 N 次 read 時丟 KeyboardInterrupt。"""

    instances = []

    def __init__(self, interrupt_on_read=None):
        self.intrinsics = INTR
        self.depth_scale = 0.001
        self.timestamp_domain = "fake"
        self.reads = 0
        self.closed = False
        self.interrupt_on_read = interrupt_on_read
        EndlessLiveSource.instances.append(self)

    @property
    def finished(self):
        return False

    def read(self):
        self.reads += 1
        if self.interrupt_on_read is not None and self.reads == self.interrupt_on_read:
            raise KeyboardInterrupt
        if self.reads > 100_000:
            raise AssertionError("runner 沒有停下來")
        return make_frame(self.reads - 1)

    def close(self):
        self.closed = True


class FakeRecordedSource:
    """模擬 RecordedSource 自己的 max_seconds 判斷（runner.py 的 RecordedSource.read）。"""

    instances = []

    def __init__(self, bag_path, max_seconds=None):
        self.intrinsics = INTR
        self.depth_scale = 0.001
        self.timestamp_domain = "fake"
        self.max_seconds = max_seconds
        self.i = 0
        self.closed = False
        self._finished = False
        FakeRecordedSource.instances.append(self)

    @property
    def finished(self):
        return self._finished

    def read(self):
        if self._finished or self.i >= 300:
            self._finished = True
            return None
        frame = make_frame(self.i)
        self.i += 1
        if self.max_seconds is not None and frame.now > self.max_seconds:
            self._finished = True
            return None
        return frame

    def close(self):
        self.closed = True


class FakePerception:
    def process(self, image):
        return [make_person(track_id=1)]


class ScorerWithEncoder(FakeScorer):
    class encoder:
        providers = ["FakeProvider"]


@pytest.fixture
def patched(monkeypatch, tmp_path):
    EndlessLiveSource.instances.clear()
    FakeRecordedSource.instances.clear()
    monkeypatch.setattr(R, "resolve_reid_onnx", lambda explicit=None: Path("fake.onnx"))
    monkeypatch.setattr(R, "build_scorer", lambda path, config: ScorerWithEncoder())
    monkeypatch.setattr(R, "build_perception", lambda detector: FakePerception())
    monkeypatch.setattr(R, "RecordedSource", FakeRecordedSource)
    return tmp_path


def read_outputs(out_dir):
    with open(out_dir / "per_frame.csv") as fh:
        rows = list(csv.DictReader(fh))
    meta = json.loads((out_dir / "meta.json").read_text())
    return rows, meta


# --- frames() 的規則 ---------------------------------------------------------
def test_frames_stops_after_max_seconds_with_same_comparison_as_recorded_source():
    """超過（>）才停；剛好等於 max_seconds 的那一拍照送，與 RecordedSource 相同。"""
    source = EndlessLiveSource()
    got = [f.now for f in frames(source, max_seconds=10 * DT)]
    assert got == [i * DT for i in range(11)]


def test_frames_without_max_seconds_is_unchanged():
    source = FakeRecordedSource("x")
    assert len(list(frames(source))) == 300


# --- 即時來源 ------------------------------------------------------------------
def test_live_stops_at_max_seconds_and_writes_outputs(patched, monkeypatch):
    monkeypatch.setattr(R, "LiveRealSenseSource", lambda: EndlessLiveSource())
    out = patched / "live"
    code = R.main(["--live", "--out-dir", str(out), "--detector", "fake.engine",
                   "--max-seconds", "2"])
    assert code == 0
    rows, meta = read_outputs(out)
    ts = [float(r["t_rel_s"]) for r in rows]
    assert ts and max(ts) <= 2.0
    assert max(ts) > 2.0 - DT - 1e-6, "應該一直處理到 max_seconds 才停"
    assert meta["frames"] == len(rows)
    assert meta["interrupted"] is False
    assert EndlessLiveSource.instances[0].closed


def test_keyboard_interrupt_writes_processed_frames(patched, monkeypatch):
    n = 25
    monkeypatch.setattr(R, "LiveRealSenseSource",
                        lambda: EndlessLiveSource(interrupt_on_read=n))
    out = patched / "interrupted"
    code = R.main(["--live", "--out-dir", str(out), "--detector", "fake.engine"])
    assert code == 130
    rows, meta = read_outputs(out)
    assert len(rows) == n - 1
    assert [int(r["frame_number"]) for r in rows] == list(range(n - 1))
    assert meta["interrupted"] is True
    assert meta["frames"] == n - 1
    assert EndlessLiveSource.instances[0].closed


def test_other_exceptions_keep_their_behaviour(patched, monkeypatch):
    class Boom(EndlessLiveSource):
        def read(self):
            raise ValueError("boom")

    monkeypatch.setattr(R, "LiveRealSenseSource", lambda: Boom())
    out = patched / "boom"
    with pytest.raises(ValueError, match="boom"):
        R.main(["--live", "--out-dir", str(out), "--detector", "fake.engine"])
    assert not (out / "per_frame.csv").exists()


# --- 錄影來源 ------------------------------------------------------------------
def test_recorded_max_seconds_still_handled_by_the_source(patched):
    out = patched / "rec"
    code = R.main(["--bag", "fake.db3", "--out-dir", str(out), "--detector", "fake.engine",
                   "--max-seconds", "3"])
    assert code == 0
    src = FakeRecordedSource.instances[0]
    assert src.max_seconds == 3.0, "錄影來源仍然由 RecordedSource 自己判斷 max_seconds"
    rows, meta = read_outputs(out)
    expected = [i for i in range(300) if i * DT <= 3.0]
    assert [int(r["frame_number"]) for r in rows] == expected
    assert meta["interrupted"] is False
    assert src.closed


def test_recorded_without_max_seconds_runs_to_the_end(patched):
    out = patched / "rec_full"
    assert R.main(["--bag", "fake.db3", "--out-dir", str(out), "--detector", "fake.engine"]) == 0
    rows, _ = read_outputs(out)
    assert len(rows) == 300
