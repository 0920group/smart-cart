"""RealSenseDepth: sampling policy on synthetic depth maps, plus the SDK
plumbing exercised through an injected fake device.

No hardware is touched here. The camera-attached path is checked separately
with `python3 -m follow.depth`.
"""

import numpy as np
import pytest

from conftest import make_person

from follow.config import Config
from follow.depth import (
    DepthAlignmentError,
    DepthCameraUnavailable,
    DepthFrameTimeout,
    DepthMeasurement,
    DepthSampler,
    DepthStreamError,
    FakeDepth,
    RealSenseDepth,
    hip_anchor,
    roi_bounds,
    torso_anchor,
)


@pytest.fixture
def sampler(config):
    return DepthSampler(config)


def depth_map(config, fill=3.0):
    return np.full((config.frame_height, config.frame_width), fill, dtype=np.float32)


def no_hips(person):
    """Same person with the hip keypoints dropped below confidence."""
    person.keypoints[11][2] = 0.0
    person.keypoints[12][2] = 0.0
    return person


# --- anchors ---------------------------------------------------------------

def test_hip_anchor_is_the_hip_midpoint(config):
    person = make_person(cx=640.0, cy=360.0)
    anchor = hip_anchor(person, config.hip_confidence_th)
    expected_x = (person.keypoints[11][0] + person.keypoints[12][0]) / 2
    assert anchor is not None
    assert anchor[0] == pytest.approx(expected_x)
    assert anchor[0] == pytest.approx(640.0)  # hips are symmetric about the centre


def test_low_confidence_hips_are_refused(config):
    person = make_person()
    person.keypoints[11][2] = 0.1  # left hip unreliable, right one still good
    assert hip_anchor(person, config.hip_confidence_th) is None


def test_missing_keypoints_are_refused(config):
    person = make_person()
    person.keypoints = None
    assert hip_anchor(person, config.hip_confidence_th) is None


def test_torso_anchor_sits_in_the_upper_body():
    person = make_person(cx=640.0, cy=360.0, h=400.0)
    x, y = torso_anchor(person)
    x1, y1, x2, y2 = person.bbox
    assert x == pytest.approx(640.0)
    assert y1 < y < (y1 + y2) / 2, "torso anchor should be above the bbox centre"


def test_roi_is_clipped_to_the_frame():
    assert roi_bounds((5.0, 5.0), 40, 1280, 720) == (0, 0, 25, 25)
    assert roi_bounds((-100.0, 360.0), 40, 1280, 720) is None
    assert roi_bounds((float("nan"), 360.0), 40, 1280, 720) is None


# --- sampling --------------------------------------------------------------

def test_hip_roi_is_preferred_and_measures_the_person(config, sampler):
    depth = depth_map(config, fill=9.0)
    person = make_person()
    # Paint the true distance only where the hips are.
    hx, hy = hip_anchor(person, config.hip_confidence_th)
    depth[int(hy) - 20 : int(hy) + 20, int(hx) - 20 : int(hx) + 20] = 2.4

    m = sampler.sample(depth, person, now=0.0)
    assert m.source == "hip"
    assert m.distance_m == pytest.approx(2.4)
    assert m.valid_ratio == 1.0


def test_falls_back_to_torso_without_hips(config, sampler):
    depth = depth_map(config, fill=2.0)
    m = sampler.sample(depth, no_hips(make_person()), now=0.0)
    assert m.source == "torso"
    assert m.distance_m == pytest.approx(2.0)


def test_zero_nan_and_inf_pixels_never_reach_the_median(config, sampler):
    depth = depth_map(config, fill=2.0)
    person = make_person()
    hx, hy = hip_anchor(person, config.hip_confidence_th)
    # Half the ROI is junk of every flavour the SDK can produce.
    depth[int(hy) - 20 : int(hy), int(hx) - 20 : int(hx)] = 0.0
    depth[int(hy) - 20 : int(hy), int(hx) : int(hx) + 20] = np.nan
    depth[int(hy) : int(hy) + 20, int(hx) - 20 : int(hx)] = np.inf

    m = sampler.sample(depth, person, now=0.0)
    assert m.distance_m == pytest.approx(2.0), "junk pixels leaked into the median"
    assert m.valid_ratio == pytest.approx(0.25, abs=0.05)
    assert m.valid_pixel_count > 0


def test_out_of_range_depth_is_invalid(config, sampler):
    m = sampler.sample(depth_map(config, fill=25.0), make_person(), now=0.0)
    assert m.distance_m is None
    assert m.valid_pixel_count == 0
    assert "no valid depth" in m.reason


def test_too_few_valid_pixels_is_rejected(config, sampler):
    depth = np.zeros((config.frame_height, config.frame_width), dtype=np.float32)
    person = make_person()
    hx, hy = hip_anchor(person, config.hip_confidence_th)
    depth[int(hy) - 2 : int(hy) + 2, int(hx) - 2 : int(hx) + 2] = 2.0  # ~1% of the ROI

    m = sampler.sample(depth, person, now=0.0)
    assert m.distance_m is None
    assert m.valid_ratio < config.min_valid_depth_ratio
    assert "valid ratio" in m.reason
    assert m.raw_m == pytest.approx(2.0), "raw median should still be reported"


def test_roi_straddling_a_depth_edge_is_rejected(config, sampler):
    """Half person at 2 m, half wall at 6 m: the median is meaningless."""
    depth = depth_map(config, fill=2.0)
    person = make_person()
    hx, _ = hip_anchor(person, config.hip_confidence_th)
    depth[:, int(hx) :] = 6.0

    m = sampler.sample(depth, person, now=0.0)
    assert m.distance_m is None
    assert "stddev" in m.reason
    assert m.depth_stddev > config.depth_max_stddev_m


def test_quality_metrics_are_populated(config, sampler):
    m = sampler.sample(depth_map(config, fill=3.0), make_person(), now=0.0)
    assert isinstance(m, DepthMeasurement)
    assert m.valid is True
    assert m.valid_pixel_count == (m.roi[2] - m.roi[0]) * (m.roi[3] - m.roi[1])
    assert m.valid_ratio == pytest.approx(1.0)
    assert m.depth_stddev == pytest.approx(0.0)
    assert m.track_id == 1


def test_roi_shrinks_for_a_distant_person(config, sampler):
    """A 20 px wide person must not be measured with a 40 px ROI."""
    far = make_person(w=20.0, h=48.0)
    roi, _ = sampler.roi_for(far, config.frame_width, config.frame_height)
    assert roi is not None
    assert roi[2] - roi[0] <= 10

    near = make_person(w=180.0, h=420.0)
    roi, _ = sampler.roi_for(near, config.frame_width, config.frame_height)
    assert roi[2] - roi[0] == config.depth_roi_size_px


def test_depth_map_must_be_two_dimensional(config, sampler):
    with pytest.raises(ValueError):
        sampler.sample(np.zeros((10, 10, 3), dtype=np.float32), make_person(), now=0.0)


# --- temporal filtering ----------------------------------------------------

def test_ema_smooths_a_noisy_sequence(config):
    """Filtered output must be markedly steadier than the raw readings."""
    sampler = DepthSampler(config)
    rng = np.random.default_rng(0)
    person = make_person()

    raws, filtered = [], []
    for i in range(200):
        noisy = 3.0 + float(rng.normal(0.0, 0.10))
        m = sampler.sample(depth_map(config, fill=noisy), person, now=i * 0.033)
        raws.append(m.raw_m)
        filtered.append(m.distance_m)

    # Theoretical floor for an EMA is sqrt(alpha / (2 - alpha)) == 0.5 here;
    # allow headroom for a finite sample. Ignore the warm-up frames.
    assert np.std(filtered[20:]) < 0.7 * np.std(raws[20:])
    assert np.mean(filtered[20:]) == pytest.approx(3.0, abs=0.05)
    assert max(filtered[20:]) - min(filtered[20:]) < max(raws[20:]) - min(raws[20:])


def test_ema_matches_the_configured_alpha(config):
    sampler = DepthSampler(config)
    person = make_person()
    first = sampler.sample(depth_map(config, fill=2.0), person, now=0.0)
    second = sampler.sample(depth_map(config, fill=4.0), person, now=0.05)

    assert first.distance_m == pytest.approx(2.0), "first reading seeds the filter"
    expected = config.depth_ema_alpha * 4.0 + (1 - config.depth_ema_alpha) * 2.0
    assert second.distance_m == pytest.approx(expected)


def test_filter_restarts_after_a_long_absence(config):
    sampler = DepthSampler(config)
    person = make_person()
    sampler.sample(depth_map(config, fill=2.0), person, now=0.0)
    gap = config.depth_ema_reset_gap_s + 1.0
    m = sampler.sample(depth_map(config, fill=5.0), person, now=gap)
    assert m.distance_m == pytest.approx(5.0), "stale history must not drag the new reading"


def test_a_rejected_frame_does_not_reset_the_filter(config):
    sampler = DepthSampler(config)
    person = make_person()
    sampler.sample(depth_map(config, fill=2.0), person, now=0.0)
    dropout = sampler.sample(depth_map(config, fill=0.0), person, now=0.03)
    resumed = sampler.sample(depth_map(config, fill=2.0), person, now=0.06)

    assert dropout.distance_m is None
    assert resumed.distance_m == pytest.approx(2.0), "filter state was lost over one dropout"


def test_tracks_are_filtered_independently(config):
    sampler = DepthSampler(config)
    a, b = make_person(track_id=1, cx=400.0), make_person(track_id=2, cx=900.0)
    depth = depth_map(config, fill=2.0)
    sampler.sample(depth, a, now=0.0)
    sampler.sample(depth, b, now=0.0)

    depth_a = depth_map(config, fill=6.0)
    m_a = sampler.sample(depth_a, a, now=0.05)
    m_b = sampler.sample(depth, b, now=0.05)
    assert m_a.distance_m > m_b.distance_m
    assert m_b.distance_m == pytest.approx(2.0)


def test_sampling_twice_in_one_tick_is_idempotent(config):
    sampler = DepthSampler(config)
    person = make_person()
    sampler.sample(depth_map(config, fill=2.0), person, now=0.0)
    once = sampler.sample(depth_map(config, fill=4.0), person, now=0.1)
    twice = sampler.sample(depth_map(config, fill=4.0), person, now=0.1)
    assert once.distance_m == twice.distance_m, "the filter ran twice on one frame"


def test_reset_clears_filter_state(config):
    sampler = DepthSampler(config)
    person = make_person()
    sampler.sample(depth_map(config, fill=2.0), person, now=0.0)
    sampler.reset()
    m = sampler.sample(depth_map(config, fill=5.0), person, now=0.05)
    assert m.distance_m == pytest.approx(5.0)
    assert sampler.last_measurement(999) is None


def test_untracked_person_is_measured_but_not_filtered(config):
    sampler = DepthSampler(config)
    person = make_person(track_id=None)
    m = sampler.sample(depth_map(config, fill=2.0), person, now=0.0)
    assert m.distance_m == pytest.approx(2.0)
    assert m.track_id is None
    assert sampler.measurements == {}


# --- fake SDK --------------------------------------------------------------

class _FakeFrame:
    def __init__(self, data, timestamp_ms=1234.0, present=True):
        self._data = data
        self._timestamp = timestamp_ms
        self._present = present

    def __bool__(self):
        return self._present

    def get_data(self):
        return self._data

    def get_timestamp(self):
        return self._timestamp


class _FakeFrameset:
    def __init__(self, depth, color):
        self._depth, self._color = depth, color

    def get_depth_frame(self):
        return self._depth

    def get_color_frame(self):
        return self._color


class _FakePipeline:
    def __init__(self, sdk):
        self.sdk = sdk
        self.started = False

    def start(self, config):
        if self.sdk.fail_start:
            raise RuntimeError("Couldn't resolve requests")
        self.started = True
        return self.sdk.profile

    def stop(self):
        self.started = False

    def wait_for_frames(self, timeout_ms):
        if self.sdk.raise_timeout:
            raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
        if self.sdk.raise_disconnect:
            raise RuntimeError("hwmon command 0x. failed: device disconnected")
        return _FakeFrameset(
            _FakeFrame(self.sdk.depth_units, present=self.sdk.depth_present),
            _FakeFrame(self.sdk.color),
        )


class _FakeSdk:
    """Minimum surface of pyrealsense2 that RealSenseDepth touches."""

    class stream:
        depth = "depth"
        color = "color"

    class format:
        z16 = "z16"
        bgr8 = "bgr8"

    class camera_info:
        serial_number = "serial_number"

    def __init__(self, width=64, height=48, devices=1, depth_scale=0.001):
        self.width, self.height = width, height
        self.device_count = devices
        self.scale = depth_scale
        self.fail_start = False
        self.raise_timeout = False
        self.raise_disconnect = False
        self.align_fails = False
        self.depth_present = True
        # 2 m everywhere, in raw units, plus a BGR colour image.
        self.depth_units = np.full((height, width), int(2.0 / depth_scale), dtype=np.uint16)
        self.color = np.zeros((height, width, 3), dtype=np.uint8)
        self.enabled_streams = []
        self.pipeline_instance = None

        sdk = self

        class _Sensor:
            def get_depth_scale(self):
                return sdk.scale

        class _Device:
            def first_depth_sensor(self):
                return _Sensor()

            def get_info(self, key):
                return "0000TEST"

        class _Profile:
            def get_device(self):
                return _Device()

        class _Context:
            def query_devices(self):
                return [_Device() for _ in range(sdk.device_count)]

        class _Config:
            def enable_stream(self, *args):
                sdk.enabled_streams.append(args)

            def enable_device(self, serial):
                sdk.requested_serial = serial

        class _Align:
            def __init__(self, target):
                self.target = target

            def process(self, frames):
                if sdk.align_fails:
                    raise RuntimeError("alignment failed")
                return frames

        class _Filter:
            def process(self, frame):
                return frame

        self.profile = _Profile()
        self.context = _Context
        self.config = _Config
        self.align = _Align
        self.spatial_filter = _Filter
        self.temporal_filter = _Filter

    def pipeline(self):
        self.pipeline_instance = _FakePipeline(self)
        return self.pipeline_instance


@pytest.fixture
def fake_sdk():
    return _FakeSdk()


def fake_camera(sdk, config=None, **kwargs):
    config = config or Config()
    return RealSenseDepth(
        config, width=sdk.width, height=sdk.height, fps=30, sdk=sdk, **kwargs
    )


def test_start_enables_aligned_colour_and_depth(fake_sdk):
    cam = fake_camera(fake_sdk)
    cam.start()
    try:
        assert cam.is_running
        assert cam.depth_scale == pytest.approx(fake_sdk.scale)
        kinds = {args[0] for args in fake_sdk.enabled_streams}
        assert kinds == {"depth", "color"}
        assert cam._align is not None, "depth should be aligned to colour by default"
    finally:
        cam.stop()
    assert not cam.is_running


def test_start_is_idempotent(fake_sdk):
    cam = fake_camera(fake_sdk)
    cam.start()
    cam.start()
    assert len(fake_sdk.enabled_streams) == 2
    cam.stop()
    cam.stop()  # must not raise


def test_missing_device_raises_camera_unavailable(fake_sdk):
    fake_sdk.device_count = 0
    with pytest.raises(DepthCameraUnavailable, match="no RealSense device"):
        fake_camera(fake_sdk).start()


def test_unknown_serial_raises_camera_unavailable(fake_sdk):
    with pytest.raises(DepthCameraUnavailable, match="not found"):
        fake_camera(fake_sdk, serial="NOPE").start()


def test_stream_start_failure_is_wrapped(fake_sdk):
    fake_sdk.fail_start = True
    with pytest.raises(DepthStreamError, match="could not start RealSense streams"):
        fake_camera(fake_sdk).start()


def test_poll_before_start_is_refused(fake_sdk):
    with pytest.raises(DepthStreamError, match="not started"):
        fake_camera(fake_sdk).poll()


def test_poll_returns_metric_depth_and_colour(fake_sdk):
    with fake_camera(fake_sdk) as cam:
        frame = cam.poll()
        assert frame.color.shape == (fake_sdk.height, fake_sdk.width, 3)
        assert frame.depth_m.shape == (fake_sdk.height, fake_sdk.width)
        assert frame.depth_m.dtype == np.float32
        assert frame.depth_m[0, 0] == pytest.approx(2.0), "raw units were not scaled to metres"
        assert frame.timestamp_s > 0


def test_frame_timeout_raises_depth_frame_timeout(fake_sdk):
    with fake_camera(fake_sdk) as cam:
        fake_sdk.raise_timeout = True
        with pytest.raises(DepthFrameTimeout, match="no RealSense frameset"):
            cam.poll()


def test_disconnect_raises_stream_error(fake_sdk):
    with fake_camera(fake_sdk) as cam:
        fake_sdk.raise_disconnect = True
        with pytest.raises(DepthStreamError, match="acquisition failed"):
            cam.poll()


def test_alignment_failure_is_wrapped(fake_sdk):
    with fake_camera(fake_sdk) as cam:
        fake_sdk.align_fails = True
        with pytest.raises(DepthAlignmentError, match="align depth to colour"):
            cam.poll()


def test_missing_depth_frame_is_wrapped(fake_sdk):
    with fake_camera(fake_sdk) as cam:
        fake_sdk.depth_present = False
        with pytest.raises(DepthAlignmentError, match="missing its depth frame"):
            cam.poll()


def test_failed_poll_invalidates_the_cached_depth(fake_sdk):
    person = make_person(cx=32.0, cy=24.0, w=30.0, h=40.0)
    with fake_camera(fake_sdk) as cam:
        cam.poll()
        assert cam.distance_for(person, now=0.0) is not None
        fake_sdk.raise_timeout = True
        with pytest.raises(DepthFrameTimeout):
            cam.poll()
        assert cam.latest_depth_m is None
        m = cam.measure(person, now=0.1)
        assert m.distance_m is None
        assert "no depth frame" in m.reason


def test_measure_without_a_frame_is_a_rejection_not_a_crash(fake_sdk):
    cam = fake_camera(fake_sdk)
    m = cam.measure(make_person(), now=0.0)
    assert m.distance_m is None
    assert m.valid is False
    assert "poll()" in m.reason


def test_distances_matches_the_provider_contract(fake_sdk):
    """Same shape of answer as FakeDepth: {track_id: metres}, gaps omitted."""
    people = [
        make_person(track_id=1, cx=32.0, cy=24.0, w=30.0, h=40.0),
        make_person(track_id=None, cx=32.0, cy=24.0, w=30.0, h=40.0),
    ]
    with fake_camera(fake_sdk) as cam:
        cam.poll()
        real = cam.distances(people, now=0.0)

    fake = FakeDepth(default=2.0).distances(people, now=0.0)
    assert set(real) == set(fake) == {1}
    assert real[1] == pytest.approx(2.0, abs=0.05)


def test_measure_all_reports_every_tracked_person(fake_sdk):
    people = [
        make_person(track_id=1, cx=20.0, cy=24.0, w=20.0, h=40.0),
        make_person(track_id=2, cx=44.0, cy=24.0, w=20.0, h=40.0),
    ]
    with fake_camera(fake_sdk) as cam:
        cam.poll()
        measurements = cam.measure_all(people, now=0.0)
    assert set(measurements) == {1, 2}
    assert all(m.valid for m in measurements.values())


def test_sdk_filters_can_be_disabled(fake_sdk):
    with fake_camera(fake_sdk, enable_sdk_filters=False) as cam:
        assert cam._postprocess == []
        assert cam.poll().depth_m[0, 0] == pytest.approx(2.0)


def test_state_for_vanished_tracks_is_reclaimed(config):
    """A long run must not accumulate one entry per track id ever seen."""
    sampler = DepthSampler(config)
    depth = depth_map(config, fill=2.0)
    rejecting = np.zeros_like(depth)  # all-invalid, so these never reach the filter
    for i in range(200):
        sampler.sample(depth, make_person(track_id=i), now=i * 0.5)
        sampler.sample(rejecting, make_person(track_id=10_000 + i), now=i * 0.5)
    assert len(sampler.measurements) < 10
    assert len(sampler._filters) < 10
