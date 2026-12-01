"""follow/runner.py 的組裝邏輯。

這裡不碰相機、不碰模型：來源是幾張合成的 numpy 陣列，perception 是假的，
scorer 用 conftest 的 FakeScorer。真正被驗證的是 runner 怎麼把這些東西接起來
——step 被呼叫幾次、深度字典怎麼組、建檔時段的行為、播放位置倒退時會結束。
"""
import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow.depth import DepthSampler
from follow.pipeline import FollowPipeline
from follow.runner import (
    ColourClock,
    Intrinsics,
    RunnerError,
    SourceFrame,
    TimestampWentBackward,
    frames,
    in_windows,
    is_repeat_frame,
    parse_windows,
    position_wrapped,
    relative_seconds,
    resolve_reid_onnx,
    run,
)

INTR = Intrinsics(width=1280, height=720, fx=908.52, fy=908.73, ppx=627.24, ppy=345.75)
DT = 1.0 / 30.0


def make_frame(i, depth_value=2.0):
    return SourceFrame(
        now=i * DT,
        color_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        depth_m=np.full((720, 1280), depth_value, dtype=np.float32),
        intrinsics=INTR,
        frame_number=i,
    )


class FakeSource:
    """讀完就回 None；close() 有沒有被呼叫也記下來。"""

    def __init__(self, n_frames, depth_value=2.0):
        self._frames = [make_frame(i, depth_value) for i in range(n_frames)]
        self._i = 0
        self.closed = False

    def read(self):
        if self._i >= len(self._frames):
            return None
        frame = self._frames[self._i]
        self._i += 1
        return frame

    @property
    def finished(self):
        return self._i >= len(self._frames)

    def close(self):
        self.closed = True


class FakePerception:
    def __init__(self, per_frame):
        self.per_frame = per_frame
        self.calls = 0

    def process(self, image):
        persons = self.per_frame[min(self.calls, len(self.per_frame) - 1)]
        self.calls += 1
        return persons


class SpyPipeline:
    """轉呼叫真正的 FollowPipeline，順便把每一拍的 StepInput 留下來。"""

    def __init__(self, inner):
        self.inner = inner
        self.inputs = []

    def step(self, step_input):
        self.inputs.append(step_input)
        return self.inner.step(step_input)

    def close(self):
        self.inner.close()


def build(config, scorer=None, n_frames=10, persons_per_frame=None, depth_value=2.0):
    scorer = scorer if scorer is not None else FakeScorer()
    sampler = DepthSampler(config)
    pipeline = SpyPipeline(FollowPipeline(config=config, scorer=scorer, depth=sampler))
    persons_per_frame = persons_per_frame or [[make_person(track_id=1)] for _ in range(n_frames)]
    perception = FakePerception(persons_per_frame)
    source = FakeSource(n_frames, depth_value)
    return source, perception, sampler, pipeline, scorer


# --- 純函式 -----------------------------------------------------------------
def test_position_wrapped_detects_playback_rewind():
    assert position_wrapped(None, 0.0) is False
    assert position_wrapped(10.0, 10.033) is False
    assert position_wrapped(10.0, 10.0) is False        # 重複時間戳不算結束
    assert position_wrapped(74.98, 0.0) is True         # 最後一幀回繞
    assert position_wrapped(10.0, 9.9995) is False      # 容差內的抖動不算
    assert position_wrapped(10.0, 9.99) is True


def test_parse_and_match_windows():
    assert parse_windows("") == []
    assert parse_windows("13-20, 23-29") == [(13.0, 20.0), (23.0, 29.0)]
    w = parse_windows("13-20,23-29")
    assert in_windows(13.0, w) and in_windows(20.0, w) and in_windows(25.0, w)
    assert not in_windows(12.9, w) and not in_windows(21.0, w)


def test_frames_iterator_stops_at_none():
    source = FakeSource(3)
    assert [f.frame_number for f in frames(source)] == [0, 1, 2]


def test_resolve_reid_onnx_reports_missing_assets(tmp_path, monkeypatch):
    monkeypatch.delenv("FOLLOW_ASSETS", raising=False)
    with pytest.raises(RunnerError, match="FOLLOW_ASSETS"):
        resolve_reid_onnx(None)
    monkeypatch.setenv("FOLLOW_ASSETS", str(tmp_path))
    with pytest.raises(RunnerError, match="找不到"):
        resolve_reid_onnx(None)
    explicit = tmp_path / "other.onnx"
    with pytest.raises(RunnerError, match="找不到"):
        resolve_reid_onnx(str(explicit))
    explicit.write_bytes(b"")
    assert resolve_reid_onnx(str(explicit)) == explicit


# --- 組裝 -------------------------------------------------------------------
def test_step_called_once_per_frame(config):
    source, perception, sampler, pipeline, scorer = build(config, n_frames=12)
    rows = run(source, perception, sampler, pipeline, scorer, config)
    assert len(rows) == 12
    assert perception.calls == 12
    assert len(pipeline.inputs) == 12
    assert [r["frame_number"] for r in rows] == list(range(12))
    # CSV 的 t_rel_s 只保留 4 位小數，容差取最後一位的一半
    assert [float(r["t_rel_s"]) for r in rows] == pytest.approx(
        [i * DT for i in range(12)], abs=5e-5)


def test_depth_dict_built_from_sampler_and_skips_untracked(config):
    persons = [[make_person(track_id=1, cx=500.0), make_person(track_id=None, cx=900.0)]
               for _ in range(5)]
    source, perception, sampler, pipeline, scorer = build(
        config, n_frames=5, persons_per_frame=persons, depth_value=2.5)
    run(source, perception, sampler, pipeline, scorer, config)
    for step_input in pipeline.inputs:
        assert set(step_input.depth) == {1}          # 沒有 track_id 的人不進字典
        assert step_input.depth[1] == pytest.approx(2.5, abs=1e-6)
        assert step_input.frame is not None           # ReID 需要原始影像


def test_depth_dict_omits_tracks_with_no_usable_depth(config):
    """深度全是 0（SDK 的「沒有讀數」）時，該 track 不該出現在字典裡。"""
    source, perception, sampler, pipeline, scorer = build(config, n_frames=4, depth_value=0.0)
    rows = run(source, perception, sampler, pipeline, scorer, config)
    assert all(step_input.depth == {} for step_input in pipeline.inputs)
    assert all(r["distance_m"] == "" for r in rows)


def test_enroll_only_inside_windows_and_respects_interval(config):
    """時段外不主動建檔；時段內每隔 enroll_interval_s 才加一張。"""
    n = 200
    persons = [[make_person(track_id=1, gesture=True)] for _ in range(n)]
    scorer = FakeScorer()
    source, perception, sampler, pipeline, _ = build(
        config, scorer=scorer, n_frames=n, persons_per_frame=persons)
    window = (1.0, 3.0)
    rows = run(source, perception, sampler, pipeline, scorer, config,
               windows=[window], enroll_interval_s=0.5)

    enrolled_at = [float(r["t_rel_s"]) for r in rows if r["enrolled_this_frame"] == 1]
    assert enrolled_at, "時段內應該至少建檔一次"
    assert all(window[0] <= t <= window[1] for t in enrolled_at)
    gaps = [b - a for a, b in zip(enrolled_at, enrolled_at[1:])]
    assert all(g >= 0.5 - 1e-9 for g in gaps)


def test_no_windows_means_runner_never_enrolls_on_its_own(config):
    """沒給時段就完全不主動建檔；follow/ 自己的補樣本行為不受影響。"""
    n = 60
    persons = [[make_person(track_id=1, gesture=True)] for _ in range(n)]
    scorer = FakeScorer()
    source, perception, sampler, pipeline, _ = build(
        config, scorer=scorer, n_frames=n, persons_per_frame=persons)
    rows = run(source, perception, sampler, pipeline, scorer, config, windows=[])
    assert all(r["enrolled_this_frame"] == 0 for r in rows)


def test_rows_carry_state_and_command(config):
    n = 40
    persons = [[make_person(track_id=1, gesture=True)] for _ in range(n)]
    source, perception, sampler, pipeline, scorer = build(
        config, n_frames=n, persons_per_frame=persons)
    rows = run(source, perception, sampler, pipeline, scorer, config)
    assert rows[0]["state"] == "IDLE"
    assert any(r["state"] == "FOLLOWING" for r in rows), "連續手勢應該綁定成功"
    bound = next(r for r in rows if r["state"] == "FOLLOWING")
    assert bound["target_id"] == 1
    assert bound["transition"].startswith("IDLE->FOLLOWING")
    for r in rows:
        float(r["linear_x"])      # 每一幀都要有 control 輸出
        float(r["angular_z"])


# --- 時間來源：彩色幀自己的時間戳 -------------------------------------------
def test_is_repeat_frame():
    assert is_repeat_frame(7, None) is False        # 第一幀沒有前一幀
    assert is_repeat_frame(7, 6) is False
    assert is_repeat_frame(7, 7) is True            # syncer 把同一張又送一次
    assert is_repeat_frame(8, 7) is False


def test_relative_seconds_converts_ms_to_s_from_first_frame():
    assert relative_seconds(1000.0, 1000.0) == pytest.approx(0.0)
    assert relative_seconds(1033.4, 1000.0) == pytest.approx(0.0334)
    assert relative_seconds(76005.0, 1000.0) == pytest.approx(75.005)


def test_colour_clock_skips_repeats_and_counts_them():
    clock = ColourClock()
    assert clock.observe(10, 1000.0) == pytest.approx(0.0)
    assert clock.observe(10, 1000.0) is None        # 同一張幀再送一次
    assert clock.observe(10, 1000.0) is None
    assert clock.observe(11, 1033.4) == pytest.approx(0.0334)
    assert clock.repeated_frames == 2
    assert clock.accepted_frames == 2


def test_colour_clock_timeline_is_independent_of_call_timing():
    """同一組 (frame_number, timestamp) 不管怎麼交錯重複，時間軸都一樣。"""
    samples = [(0, 1000.0), (1, 1033.4), (2, 1066.7), (3, 1100.1)]
    a = ColourClock()
    plain = [a.observe(fn, ts) for fn, ts in samples]
    b = ColourClock()
    noisy = [b.observe(fn, ts)
             for fn, ts in [(0, 1000.0), (0, 1000.0), (1, 1033.4),
                            (2, 1066.7), (2, 1066.7), (2, 1066.7), (3, 1100.1)]]
    assert [x for x in noisy if x is not None] == plain
    assert b.repeated_frames == 3


def test_colour_clock_raises_on_backward_timestamp():
    clock = ColourClock()
    clock.observe(0, 2000.0)
    clock.observe(1, 2033.4)
    with pytest.raises(TimestampWentBackward, match="倒退"):
        clock.observe(2, 2000.0)


def test_colour_clock_allows_equal_timestamp_on_new_frame_number():
    """時間戳相等不算倒退：只有真的往回跳才停。"""
    clock = ColourClock()
    clock.observe(0, 2000.0)
    assert clock.observe(1, 2000.0) == pytest.approx(0.0)
