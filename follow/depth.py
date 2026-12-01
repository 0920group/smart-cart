"""Depth sources.

Two backends behind one abstraction, so nothing downstream learns which is in
play: FakeDepth is a scripted time -> distance mapping used by the demo and the
tests, RealSenseDepth is the hardware path (D435, depth aligned to colour).

The hardware path is split in two on purpose. DepthSampler holds the arithmetic
-- where on the body to sample, which pixels to believe, how to smooth the
result -- and is pure numpy, so every rule in it is testable without a camera.
RealSenseDepth holds the SDK: streams, alignment, frame lifetime, failures.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .config import Config, load_config
from .types import L_HIP, R_HIP, Person


class DepthError(RuntimeError):
    """Base class for depth faults, so callers can catch the whole family."""


class DepthCameraUnavailable(DepthError):
    """No usable camera: SDK missing, no device attached, or device claimed."""


class DepthStreamError(DepthError):
    """A device exists but the requested streams could not be delivered."""


class DepthFrameTimeout(DepthError):
    """No frameset arrived within the timeout."""


class DepthAlignmentError(DepthError):
    """A frameset arrived but depth could not be aligned to colour."""


class DepthProvider(ABC):
    """Distance to a detected person, in metres."""

    @abstractmethod
    def distance_for(self, person: Person, now: float) -> Optional[float]:
        """Return metres, or None when this person has no usable depth."""

    def distances(self, persons: Sequence[Person], now: float) -> dict[int, float]:
        out = {}
        for person in persons:
            if person.track_id is None:
                continue
            d = self.distance_for(person, now)
            if d is not None:
                out[person.track_id] = d
        return out


class FakeDepth(DepthProvider):
    """Scripted depth.

    Built from (time_s, distance_m) keyframes; distance is linearly interpolated
    between them and held flat outside the range. A per-track override lets a
    test give different people different distances at the same instant.
    """

    def __init__(
        self,
        keyframes: Sequence[tuple[float, float]] | None = None,
        per_track: dict[int, Sequence[tuple[float, float]]] | None = None,
        default: float = 2.0,
    ):
        self.keyframes = sorted(keyframes) if keyframes else []
        self.per_track = {k: sorted(v) for k, v in (per_track or {}).items()}
        self.default = default

    @staticmethod
    def _interp(keyframes: Sequence[tuple[float, float]], now: float) -> float:
        if now <= keyframes[0][0]:
            return keyframes[0][1]
        if now >= keyframes[-1][0]:
            return keyframes[-1][1]
        for (t0, d0), (t1, d1) in zip(keyframes, keyframes[1:]):
            if t0 <= now <= t1:
                if t1 == t0:
                    return d1
                ratio = (now - t0) / (t1 - t0)
                return d0 + ratio * (d1 - d0)
        return keyframes[-1][1]

    def distance_for(self, person: Person, now: float) -> Optional[float]:
        if person.track_id is not None and person.track_id in self.per_track:
            return self._interp(self.per_track[person.track_id], now)
        if self.keyframes:
            return self._interp(self.keyframes, now)
        return self.default


# ---------------------------------------------------------------------------
# Sampling: person + depth map -> filtered distance
# ---------------------------------------------------------------------------

# Where the torso anchor sits in the bbox when the hips are unusable: 40% down
# from the top of the box, i.e. just below the chest. Higher lands on the face
# (often at a different depth to the body), lower drifts onto the legs, which
# are the first thing an imperfect box crops away.
TORSO_Y_FRACTION = 0.40

# An ROI narrower than this is too small to median meaningfully.
MIN_ROI_PX = 4


@dataclass(frozen=True)
class DepthMeasurement:
    """One person's distance for one frame, with the evidence behind it.

    `distance_m` is the filtered, publishable value and is None whenever the
    frame did not support a trustworthy answer; `reason` then says why. The
    quality fields are always populated as far as the measurement got, so a
    rejected measurement remains useful for diagnostics.
    """

    track_id: Optional[int]
    distance_m: Optional[float]
    raw_m: Optional[float]  # this frame's ROI median, before temporal filtering
    valid_pixel_count: int
    valid_ratio: float
    depth_stddev: float  # NaN when no valid pixel was found
    roi: Optional[tuple[int, int, int, int]]  # x1, y1, x2, y2
    source: str  # "hip" | "torso" | "none"
    reason: str = ""
    # ROI 的中心像素 (u, v)，也就是取深度的那一點；相機外參換算用。
    anchor: Optional[tuple[float, float]] = None

    @property
    def valid(self) -> bool:
        return self.distance_m is not None


def hip_anchor(person: Person, min_conf: float) -> Optional[tuple[float, float]]:
    """Midpoint of the two hip keypoints, or None if they are not trustworthy.

    Both hips must clear min_conf. A single confident hip is not enough: on a
    person turned side-on the visible hip sits at the body edge, which is
    exactly where an ROI is most likely to spill onto the background.
    """
    kp = person.keypoints
    if kp is None:
        return None
    kp = np.asarray(kp)
    if kp.ndim != 2 or kp.shape[0] <= max(L_HIP, R_HIP) or kp.shape[1] < 3:
        return None
    lx, ly, lc = (float(v) for v in kp[L_HIP][:3])
    rx, ry, rc = (float(v) for v in kp[R_HIP][:3])
    if lc < min_conf or rc < min_conf:
        return None
    return (lx + rx) / 2.0, (ly + ry) / 2.0


def torso_anchor(person: Person) -> tuple[float, float]:
    """Upper-middle body point derived from the bbox alone."""
    x1, y1, x2, y2 = person.bbox
    return (x1 + x2) / 2.0, y1 + (y2 - y1) * TORSO_Y_FRACTION


def roi_bounds(
    center: tuple[float, float], size: int, frame_width: int, frame_height: int
) -> Optional[tuple[int, int, int, int]]:
    """Square ROI around `center`, clipped to the frame. None if nothing is left."""
    cx, cy = center
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    half = max(1, int(size)) / 2.0
    x1 = max(0, min(frame_width, int(round(cx - half))))
    x2 = max(0, min(frame_width, int(round(cx + half))))
    y1 = max(0, min(frame_height, int(round(cy - half))))
    y2 = max(0, min(frame_height, int(round(cy + half))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


@dataclass
class _FilterState:
    t: float
    value: float


def _rejected(
    track_id: Optional[int],
    source: str,
    reason: str,
    *,
    roi: Optional[tuple[int, int, int, int]] = None,
    raw: Optional[float] = None,
    count: int = 0,
    ratio: float = 0.0,
    stddev: float = float("nan"),
) -> DepthMeasurement:
    """An unusable measurement that still carries whatever was learned."""
    return DepthMeasurement(
        track_id=track_id,
        distance_m=None,
        raw_m=raw,
        valid_pixel_count=count,
        valid_ratio=ratio,
        depth_stddev=stddev,
        roi=roi,
        source=source,
        reason=reason,
    )


class DepthSampler:
    """Depth map + Person -> filtered distance, with quality metrics.

    Deliberately free of any SDK import: this is where the sampling and
    filtering policy lives, and it must stay testable on synthetic arrays.
    State is per-track and held here rather than in module globals, so two
    samplers (or two cameras) never interfere.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self._filters: dict[int, _FilterState] = {}
        self._last: dict[int, tuple[float, DepthMeasurement]] = {}

    def reset(self, track_id: Optional[int] = None) -> None:
        """Forget filter state for one track, or for all of them."""
        if track_id is None:
            self._filters.clear()
            self._last.clear()
        else:
            self._filters.pop(track_id, None)
            self._last.pop(track_id, None)

    def last_measurement(self, track_id: int) -> Optional[DepthMeasurement]:
        entry = self._last.get(track_id)
        return None if entry is None else entry[1]

    @property
    def measurements(self) -> dict[int, DepthMeasurement]:
        """Most recent measurement per track, for diagnostics."""
        return {tid: entry[1] for tid, entry in self._last.items()}

    def anchor_for(self, person: Person) -> tuple[tuple[float, float], str]:
        """Pick the body anchor pixel. Returns (anchor, source)."""
        anchor = hip_anchor(person, self.config.hip_confidence_th)
        if anchor is None:
            return torso_anchor(person), "torso"
        return anchor, "hip"

    def roi_for(
        self, person: Person, frame_width: int, frame_height: int
    ) -> tuple[Optional[tuple[int, int, int, int]], str]:
        """Pick the body anchor and its ROI. Returns (roi, source)."""
        anchor, source = self.anchor_for(person)
        return roi_bounds(anchor, self._roi_size(person), frame_width, frame_height), source

    def _roi_size(self, person: Person) -> int:
        """Shrink the ROI for small (distant) people.

        A fixed 40 px square is a torso patch at 2 m and a slice of the wall
        behind them at 8 m, where the whole person may be 40 px wide. Cap the
        ROI at half the bbox width so it stays on the body at every range.
        """
        size = int(self.config.depth_roi_size_px)
        x1, _, x2, _ = person.bbox
        width = max(0.0, x2 - x1)
        if width > 0:
            size = min(size, max(MIN_ROI_PX, int(width * 0.5)))
        return max(MIN_ROI_PX, size)

    def sample(self, depth_m: np.ndarray, person: Person, now: float) -> DepthMeasurement:
        """Measure one person against one metric depth map.

        `depth_m` must be metres, in the same pixel coordinates as the frame the
        bboxes were detected on (i.e. depth already aligned to colour).
        """
        cfg = self.config
        track_id = person.track_id

        # Idempotent within a tick: distances() and a later measure() for the
        # same person must not run the temporal filter twice on one frame.
        cached = self._last.get(track_id) if track_id is not None else None
        if cached is not None and cached[0] == now:
            return cached[1]
        self._prune(now)

        depth = np.asarray(depth_m)
        if depth.ndim != 2:
            raise ValueError(f"depth map must be 2-D metres, got shape {depth.shape}")

        height, width = depth.shape
        roi, source = self.roi_for(person, width, height)
        if roi is None:
            return self._remember(
                now, _rejected(track_id, source, "ROI falls outside the frame")
            )

        x1, y1, x2, y2 = roi
        patch = depth[y1:y2, x1:x2].astype(np.float32, copy=False)
        total = int(patch.size)

        # Zero is the SDK's "no reading"; NaN/inf come from post-processing, and
        # out-of-range values are sensor artefacts. None of them may reach the
        # median.
        valid_mask = (
            np.isfinite(patch)
            & (patch >= cfg.depth_min_valid_m)
            & (patch <= cfg.depth_max_valid_m)
        )
        count = int(np.count_nonzero(valid_mask))
        ratio = count / total if total else 0.0

        if count == 0:
            return self._remember(
                now,
                _rejected(track_id, source, "no valid depth pixels in ROI", roi=roi, ratio=ratio),
            )

        values = patch[valid_mask]
        raw = float(np.median(values))
        stddev = float(np.std(values))

        if ratio < cfg.min_valid_depth_ratio:
            return self._remember(
                now,
                _rejected(
                    track_id,
                    source,
                    f"valid ratio {ratio:.2f} < {cfg.min_valid_depth_ratio}",
                    roi=roi,
                    raw=raw,
                    count=count,
                    ratio=ratio,
                    stddev=stddev,
                ),
            )

        if cfg.depth_max_stddev_m > 0 and stddev > cfg.depth_max_stddev_m:
            return self._remember(
                now,
                _rejected(
                    track_id,
                    source,
                    f"ROI stddev {stddev:.2f} m > {cfg.depth_max_stddev_m} m",
                    roi=roi,
                    raw=raw,
                    count=count,
                    ratio=ratio,
                    stddev=stddev,
                ),
            )

        return self._remember(
            now,
            DepthMeasurement(
                track_id=track_id,
                distance_m=self._filter(track_id, raw, now),
                raw_m=raw,
                valid_pixel_count=count,
                valid_ratio=ratio,
                depth_stddev=stddev,
                roi=roi,
                source=source,
                anchor=self.anchor_for(person)[0],
            ),
        )

    # -- internals -------------------------------------------------------
    def _filter(self, track_id: Optional[int], raw: float, now: float) -> float:
        """EMA over consecutive readings for one track.

        A rejected frame leaves the state alone: one dropout should not restart
        the filter. A long absence does restart it, because blending across a
        gap would drag a fresh reading toward wherever the person used to be.
        Untracked detections are returned unfiltered -- there is no identity to
        attribute the history to.
        """
        if track_id is None:
            return raw
        prev = self._filters.get(track_id)
        if prev is None or not (0.0 <= now - prev.t <= self.config.depth_ema_reset_gap_s):
            value = raw
        else:
            alpha = self.config.depth_ema_alpha
            value = alpha * raw + (1.0 - alpha) * prev.value
        self._filters[track_id] = _FilterState(t=now, value=value)
        return value

    def _prune(self, now: float) -> None:
        """Drop per-track state that a future reading would reset anyway.

        Track ids climb forever on a long run, and a track that is always
        rejected never reaches the filter, so both dictionaries are swept --
        otherwise the rejected ones accumulate for the life of the process.
        """
        gap = self.config.depth_ema_reset_gap_s

        def fresh(t: float) -> bool:
            return 0.0 <= now - t <= gap

        for tid in [tid for tid, st in self._filters.items() if not fresh(st.t)]:
            self._filters.pop(tid, None)
        for tid in [tid for tid, (t, _) in self._last.items() if not fresh(t)]:
            self._last.pop(tid, None)

    def _remember(self, now: float, measurement: DepthMeasurement) -> DepthMeasurement:
        if measurement.track_id is not None:
            self._last[measurement.track_id] = (now, measurement)
        return measurement


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealSenseFrame:
    """One synchronised colour/depth pair, aligned and in metres.

    Both arrays are copies: the SDK recycles frame memory as soon as the frame
    object is released, and these outlive the poll() call that produced them.
    """

    color: np.ndarray  # HxWx3 BGR
    depth_m: np.ndarray  # HxW float32 metres, aligned to colour
    timestamp_s: float  # host monotonic clock, the one to feed the pipeline
    device_timestamp_ms: float  # SDK clock, latency diagnostics only


class RealSenseDepth(DepthProvider):
    """Intel RealSense (D435) depth, aligned to colour and sampled per person.

    The device is both the colour source and the depth source, so this class
    owns frame acquisition as well: poll() returns the colour image to run
    perception on and caches the aligned depth map that the same tick's
    distance queries are answered from. Opening a second handle just to read
    colour would fail -- the device only permits one.

        cam = RealSenseDepth(config)
        cam.start()
        while True:
            frame = cam.poll()
            result = pipeline.step_frame(frame.timestamp_s, frame.color)

    Person bboxes must be in the coordinate frame of `frame.color`; if the
    caller rescales the image before detection, it must scale boxes back.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
        serial: Optional[str] = None,
        align_to_color: bool = True,
        enable_sdk_filters: bool = True,
        sampler: Optional[DepthSampler] = None,
        sdk: Any = None,
    ):
        self.config = config or load_config()
        self.width = int(width if width is not None else self.config.frame_width)
        self.height = int(height if height is not None else self.config.frame_height)
        self.fps = int(fps if fps is not None else self.config.realsense_fps)
        self.serial = serial
        self.align_to_color = align_to_color
        self.enable_sdk_filters = enable_sdk_filters
        self.sampler = sampler if sampler is not None else DepthSampler(self.config)

        self._sdk = sdk  # injectable so the SDK plumbing is testable
        self._pipeline: Any = None
        self._align: Any = None
        self._postprocess: list[Any] = []
        self._depth_scale: Optional[float] = None
        self._depth_m: Optional[np.ndarray] = None
        self._depth_wall_t: Optional[float] = None

    # -- lifecycle -------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._pipeline is not None

    @property
    def depth_scale(self) -> Optional[float]:
        """Metres per raw depth unit, known only once started."""
        return self._depth_scale

    @property
    def latest_depth_m(self) -> Optional[np.ndarray]:
        return self._depth_m

    def _load_sdk(self) -> Any:
        if self._sdk is not None:
            return self._sdk
        try:
            import pyrealsense2 as rs  # noqa: PLC0415 - lazy, keeps package importable
        except ImportError as exc:
            raise DepthCameraUnavailable(
                "pyrealsense2 is not installed; RealSenseDepth needs the Intel "
                "RealSense SDK (the container image must provide it)"
            ) from exc
        self._sdk = rs
        return rs

    def _require_device(self, rs: Any) -> None:
        """Fail early with a readable message rather than deep inside start()."""
        try:
            devices = list(rs.context().query_devices())
        except Exception as exc:  # SDK raises bare RuntimeError on a bad backend
            raise DepthCameraUnavailable(f"could not query RealSense devices: {exc}") from exc
        if not devices:
            raise DepthCameraUnavailable(
                "no RealSense device detected (check the USB3 link, and that the "
                "container was started with the device mapped in)"
            )
        if self.serial is None:
            return
        serials = []
        for dev in devices:
            try:
                serials.append(str(dev.get_info(rs.camera_info.serial_number)))
            except Exception:  # a device that cannot be interrogated cannot be matched
                continue
        if self.serial not in serials:
            raise DepthCameraUnavailable(
                f"RealSense serial {self.serial} not found; attached: {serials or 'none'}"
            )

    def start(self) -> None:
        """Open the streams. Idempotent, so a retry loop can just call it again."""
        if self._pipeline is not None:
            return
        rs = self._load_sdk()
        self._require_device(rs)

        stream_config = rs.config()
        if self.serial is not None:
            stream_config.enable_device(self.serial)
        stream_config.enable_stream(
            rs.stream.depth, self.width, self.height, rs.format.z16, self.fps
        )
        stream_config.enable_stream(
            rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps
        )

        pipeline = rs.pipeline()
        try:
            profile = pipeline.start(stream_config)
        except Exception as exc:
            raise DepthStreamError(
                f"could not start RealSense streams at {self.width}x{self.height}@{self.fps} "
                f"(is the resolution supported, or the device already in use?): {exc}"
            ) from exc

        try:
            depth_sensor = profile.get_device().first_depth_sensor()
            depth_scale = float(depth_sensor.get_depth_scale())
        except Exception as exc:
            self._shutdown(pipeline)
            raise DepthStreamError(f"could not read the depth scale: {exc}") from exc
        if not math.isfinite(depth_scale) or depth_scale <= 0:
            self._shutdown(pipeline)
            raise DepthStreamError(f"device reported an unusable depth scale: {depth_scale}")

        try:
            self._align = rs.align(rs.stream.color) if self.align_to_color else None
            # Applied after alignment: spatial fills small holes from a single
            # frame, temporal reuses the last few. Both are conservative on
            # static-ish scenes and cheap enough for the Jetson.
            self._postprocess = (
                [rs.spatial_filter(), rs.temporal_filter()] if self.enable_sdk_filters else []
            )
        except Exception as exc:
            self._shutdown(pipeline)
            raise DepthStreamError(f"could not build the depth processing chain: {exc}") from exc

        self._depth_scale = depth_scale
        self._pipeline = pipeline

    def stop(self) -> None:
        """Close the streams. Idempotent; safe to call from a finally block."""
        pipeline, self._pipeline = self._pipeline, None
        self._align = None
        self._postprocess = []
        self._depth_m = None
        self._depth_wall_t = None
        self._shutdown(pipeline)

    close = stop

    @staticmethod
    def _shutdown(pipeline: Any) -> None:
        if pipeline is None:
            return
        try:
            pipeline.stop()
        except Exception:
            # Already stopped, or the device vanished: nothing useful is left to do.
            pass

    def __enter__(self) -> "RealSenseDepth":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    # -- acquisition -----------------------------------------------------
    def poll(self, timeout_ms: Optional[int] = None) -> RealSenseFrame:
        """Block for the next frameset; cache its depth map for this tick.

        Raises DepthFrameTimeout / DepthStreamError / DepthAlignmentError. The
        cached depth is cleared on every failure, so a later distance query
        cannot silently answer from a stale frame.
        """
        if self._pipeline is None:
            raise DepthStreamError("camera is not started; call start() first")
        timeout = int(timeout_ms if timeout_ms is not None else self.config.depth_frame_timeout_ms)

        try:
            frames = self._pipeline.wait_for_frames(timeout)
        except RuntimeError as exc:
            self._invalidate()
            message = str(exc).lower()
            if "arrive" in message or "timeout" in message or "timed out" in message:
                raise DepthFrameTimeout(
                    f"no RealSense frameset within {timeout} ms (camera stalled or unplugged): {exc}"
                ) from exc
            raise DepthStreamError(f"RealSense frame acquisition failed: {exc}") from exc

        if self._align is not None:
            try:
                frames = self._align.process(frames)
            except Exception as exc:
                self._invalidate()
                raise DepthAlignmentError(f"could not align depth to colour: {exc}") from exc

        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            self._invalidate()
            missing = "depth" if not depth_frame else "colour"
            raise DepthAlignmentError(f"frameset is missing its {missing} frame after alignment")

        for stage in self._postprocess:
            try:
                depth_frame = stage.process(depth_frame)
            except Exception:
                # A post-processing stage is an improvement, not a requirement:
                # raw aligned depth is still a usable measurement.
                break

        try:
            depth_raw = np.asanyarray(depth_frame.get_data())
            color = np.asanyarray(color_frame.get_data()).copy()
        except Exception as exc:
            self._invalidate()
            raise DepthStreamError(f"could not read frame buffers: {exc}") from exc

        depth_m = depth_raw.astype(np.float32) * float(self._depth_scale or 0.0)
        if depth_m.ndim != 2:
            self._invalidate()
            raise DepthAlignmentError(f"expected a 2-D depth image, got shape {depth_m.shape}")

        device_ts = 0.0
        try:
            device_ts = float(color_frame.get_timestamp())
        except Exception:
            pass  # metadata only; never worth failing a good frame over

        self._depth_m = depth_m
        self._depth_wall_t = time.monotonic()
        return RealSenseFrame(
            color=color,
            depth_m=depth_m,
            timestamp_s=self._depth_wall_t,
            device_timestamp_ms=device_ts,
        )

    def _invalidate(self) -> None:
        self._depth_m = None
        self._depth_wall_t = None

    # -- measurement -----------------------------------------------------
    def measure(self, person: Person, now: float) -> DepthMeasurement:
        """Full measurement for one person against the last polled frame."""
        if self._depth_m is None:
            return _rejected(
                person.track_id, "none", "no depth frame available; call poll() first"
            )
        # Staleness is judged on the host clock rather than `now`, so a caller
        # using its own time base cannot accidentally defeat the check.
        age = time.monotonic() - (self._depth_wall_t or 0.0)
        if age > self.config.depth_frame_timeout_ms / 1000.0:
            return _rejected(
                person.track_id, "none", f"depth frame is stale ({age:.2f}s old)"
            )
        return self.sampler.sample(self._depth_m, person, now)

    def measure_all(self, persons: Sequence[Person], now: float) -> dict[int, DepthMeasurement]:
        """Measurements for every tracked person, including rejected ones."""
        return {p.track_id: self.measure(p, now) for p in persons if p.track_id is not None}

    def distance_for(self, person: Person, now: float) -> Optional[float]:
        return self.measure(person, now).distance_m

    def distances(self, persons: Sequence[Person], now: float) -> dict[int, float]:
        return {
            track_id: measurement.distance_m
            for track_id, measurement in self.measure_all(persons, now).items()
            if measurement.distance_m is not None
        }

    def reset(self, track_id: Optional[int] = None) -> None:
        """Forget temporal filter state; the streams stay open."""
        self.sampler.reset(track_id)

    def last_measurement(self, track_id: int) -> Optional[DepthMeasurement]:
        """Most recent full DepthMeasurement for a track, quality metrics and
        all. This is the hook follow.diagnostics.DepthDiagnostics looks for;
        FakeDepth has no equivalent, so callers must treat its absence as
        "quality metrics unavailable", not as an error."""
        return self.sampler.last_measurement(track_id)


# ---------------------------------------------------------------------------
# Bring-up helper: python3 -m follow.depth
# ---------------------------------------------------------------------------

def _selftest(frames: int, seconds: float, width: int, height: int, fps: int) -> int:
    """Open the camera, report frame health and the centre-of-frame distance."""
    config = load_config()
    camera = RealSenseDepth(config, width=width, height=height, fps=fps)
    try:
        camera.start()
    except DepthError as exc:
        print(f"FAILED: {exc}")
        return 1

    print(f"started {width}x{height}@{fps}, depth scale {camera.depth_scale:.6f} m/unit")
    # A synthetic person filling the middle of the frame, so the sampler runs
    # end to end without needing the detector.
    probe = Person(
        track_id=0,
        bbox=(width * 0.35, height * 0.15, width * 0.65, height * 0.95),
        conf=1.0,
    )
    deadline = time.monotonic() + seconds
    ok = 0
    try:
        for i in range(frames):
            if time.monotonic() > deadline:
                print("stopping: wall-clock budget reached")
                break
            try:
                frame = camera.poll()
            except DepthError as exc:
                print(f"{i:>4} poll failed: {exc}")
                continue
            m = camera.measure(probe, frame.timestamp_s)
            ok += 1
            if i % 10 == 0 or not m.valid:
                dist = f"{m.distance_m:.3f}" if m.valid else "  -  "
                raw = f"{m.raw_m:.3f}" if m.raw_m is not None else "  -  "
                print(
                    f"{i:>4} colour={frame.color.shape} depth={frame.depth_m.shape} "
                    f"src={m.source:<5} dist={dist} raw={raw} "
                    f"valid={m.valid_ratio:.2f} std={m.depth_stddev:.3f} {m.reason}"
                )
    finally:
        camera.stop()
    print(f"polled {ok} frame(s) without error")
    return 0 if ok else 1


def main() -> int:
    import argparse  # noqa: PLC0415 - only needed for the bring-up path

    parser = argparse.ArgumentParser(description="RealSense depth bring-up check")
    parser.add_argument("--frames", type=int, default=60, help="frames to poll")
    parser.add_argument("--seconds", type=float, default=30.0, help="wall-clock budget")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    args = parser.parse_args()

    config = load_config()
    return _selftest(
        frames=args.frames,
        seconds=args.seconds,
        width=args.width if args.width is not None else config.frame_width,
        height=args.height if args.height is not None else config.frame_height,
        fps=args.fps if args.fps is not None else config.realsense_fps,
    )


if __name__ == "__main__":
    raise SystemExit(main())
