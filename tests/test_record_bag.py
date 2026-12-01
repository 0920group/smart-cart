"""runner --record-bag：實車同步錄原始串流（預設關閉）。

不開相機：LiveRealSenseSource 用假的 pyrealsense2 物件（_load_rs 換掉），只驗證
「錄製設定有沒有下、時間到有沒有 pause、旗標關閉時一個呼叫都不多」。
"""
import types
from collections import namedtuple

import pytest

from follow import runner as R
from test_runner_stop import EndlessLiveSource, patched, read_outputs  # noqa: F401

Usage = namedtuple("Usage", "total used free")


class FakeRs:
    """記下每一個呼叫。color 幀每次 wait_for_frames 前進 1/30 s。"""

    def __init__(self):
        self.calls = []
        rs = self
        self.stream = types.SimpleNamespace(color="color", depth="depth")
        self.format = types.SimpleNamespace(bgr8="bgr8", z16="z16")

        class Recorder:
            def pause(self_):
                rs.calls.append(("pause",))

        class Device:
            def as_recorder(self_):
                rs.calls.append(("as_recorder",))
                return Recorder()

            def first_depth_sensor(self_):
                return types.SimpleNamespace(get_depth_scale=lambda: 0.001)

        class Intr:
            width, height, fx, fy, ppx, ppy = 1280, 720, 908.5, 908.7, 627.2, 345.7

        class Profile:
            def get_device(self_):
                return Device()

            def get_stream(self_, s):
                return types.SimpleNamespace(
                    as_video_stream_profile=lambda: types.SimpleNamespace(get_intrinsics=lambda: Intr()))

        class Config:
            def enable_stream(self_, *a):
                rs.calls.append(("enable_stream",) + a)

            def enable_record_to_file(self_, path):
                rs.calls.append(("enable_record_to_file", path))

        import numpy as np

        class Frame:
            def __init__(self_, n):
                self_.n = n

            def __bool__(self_):
                return True

            def get_frame_number(self_):
                return self_.n

            def get_timestamp(self_):
                return 1000.0 + self_.n * 1000.0 / 30.0

            def get_frame_timestamp_domain(self_):
                return "fake"

            def get_data(self_):
                return np.zeros((720, 1280, 3), np.uint8)

            def get_profile(self_):
                return types.SimpleNamespace(format=lambda: "bgr8")

        class Aligned:
            def __init__(self_, n):
                self_.n = n

            def get_color_frame(self_):
                return Frame(self_.n)

            def get_depth_frame(self_):
                return None

        class Pipeline:
            n = 0

            def start(self_, cfg):
                rs.calls.append(("start",))
                return Profile()

            def wait_for_frames(self_, timeout_ms=0):
                Pipeline.n += 1
                return Pipeline.n

            def stop(self_):
                rs.calls.append(("stop",))

        self.config = Config
        self.pipeline = Pipeline
        self.align = lambda stream: types.SimpleNamespace(process=lambda n: Aligned(n))


@pytest.fixture
def fake_rs(monkeypatch):
    rs = FakeRs()
    monkeypatch.setattr(R, "_load_rs", lambda: rs)
    return rs


def test_live_source_without_recording_makes_no_extra_calls(fake_rs):
    src = R.LiveRealSenseSource()
    for _ in range(5):
        src.read()
    src.close()
    names = [c[0] for c in fake_rs.calls]
    assert names == ["enable_stream", "enable_stream", "start", "stop"]


def test_live_source_records_and_pauses_at_limit(fake_rs, tmp_path):
    path = str(tmp_path / "raw.db3")
    src = R.LiveRealSenseSource(record_path=path, record_max_s=0.5)
    nows = [src.read().now for _ in range(30)]          # 0 … 0.967 s
    src.close()
    assert ("enable_record_to_file", path) in fake_rs.calls
    names = [c[0] for c in fake_rs.calls]
    assert names.index("enable_record_to_file") < names.index("start")
    assert names.count("pause") == 1, "只暫停一次"
    stats = src.record_stats()
    assert stats["paused_at_s"] == pytest.approx(min(t for t in nows if t >= 0.5))
    assert stats["error"] is None and stats["path"] == path
    assert len(nows) == 30, "暫停錄製之後串流與跟隨照常"


def test_plan_record_bag(tmp_path):
    root = tmp_path / "b0"
    root.mkdir()
    plenty = lambda p: Usage(0, 0, 100e9)               # noqa: E731
    path, why = R.plan_record_bag(str(root / "car_x"), b0_rec=str(root), disk_usage=plenty)
    assert why is None and path == str(root / "car_x" / "raw.db3")
    path, why = R.plan_record_bag(str(tmp_path / "elsewhere"), b0_rec=str(root), disk_usage=plenty)
    assert path is None and "B0_REC" in why
    path, why = R.plan_record_bag(str(root / "car_x"), b0_rec=str(root),
                                  disk_usage=lambda p: Usage(0, 0, 29.9e9))
    assert path is None and "29.9 GB < 30 GB" in why


def test_cli_validation():
    assert R.parse_args(["--live", "--out-dir", "o", "--detector", "d"]).record_bag is False
    assert R.parse_args(["--live", "--out-dir", "o", "--detector", "d"]).record_bag_max_s == 180.0
    assert R.main(["--bag", "x.db3", "--out-dir", "o", "--detector", "d", "--record-bag"]) == 2
    assert R.main(["--live", "--out-dir", "o", "--detector", "d", "--record-bag",
                   "--record-bag-max-s", "0"]) == 2


def test_main_refused_recording_still_follows(patched, monkeypatch):
    """空間不足：不錄、照常跟隨，meta 記下原因；LiveRealSenseSource 不收到錄製參數。"""
    got = {}

    def make(**kw):
        got.update(kw)
        return EndlessLiveSource()

    monkeypatch.setattr(R, "LiveRealSenseSource", make)
    monkeypatch.setattr(R, "plan_record_bag", lambda out_dir: (None, "可用空間 1.0 GB < 30 GB"))
    out = patched / "rec"
    code = R.main(["--live", "--out-dir", str(out), "--detector", "d", "--max-seconds", "0.5",
                   "--record-bag"])
    assert code == 0
    rows, meta = read_outputs(out)
    assert rows and got == {}
    assert meta["record_bag"] == {"enabled": False, "refused": "可用空間 1.0 GB < 30 GB"}


def test_main_without_flag_has_no_record_meta(patched, monkeypatch):
    monkeypatch.setattr(R, "LiveRealSenseSource", lambda: EndlessLiveSource())
    out = patched / "plain"
    assert R.main(["--live", "--out-dir", str(out), "--detector", "d", "--max-seconds", "0.3"]) == 0
    _, meta = read_outputs(out)
    assert "record_bag" not in meta
