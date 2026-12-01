"""
ByteTrack wrapper for YOLOv8 segmentation detections.

Converts ultralytics Results → sv.Detections with persistent tracker_id
assigned by the ByteTrack algorithm across video frames.

Requirements:
    pip install supervision ultralytics
"""

try:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        import supervision as sv
except ImportError as e:
    raise ImportError(
        "supervision is required for ByteTrack.\n"
        "Install with:  pip install supervision"
    ) from e

try:
    from ultralytics.engine.results import Results
except ImportError as e:
    raise ImportError(
        "ultralytics is required to load YOLO results.\n"
        "Install with:  pip install ultralytics"
    ) from e

import numpy as np
from typing import Optional


class ByteTrackModule:
    """
    Assigns persistent tracking IDs to YOLOv8 detections across frames.

    Usage
    -----
        tracker = ByteTrackModule()
        for frame in video:
            results = yolo_model(frame)[0]
            tracked = tracker.update(results)
            for i, tid in enumerate(tracked.tracker_id):
                bbox = tracked.xyxy[i]        # [x1, y1, x2, y2]
                mask = tracked.mask[i]        # segmentation mask (if seg model)
                cls  = tracked.class_id[i]
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        frame_rate: int = 30,
        minimum_consecutive_frames: int = 1,
    ):
        """
        Args:
            track_activation_threshold: Min confidence to activate a new track.
            lost_track_buffer: Frames to keep a lost track alive before dropping.
            minimum_matching_threshold: IoU threshold for detection-to-track match.
            frame_rate: Source video FPS (used to scale the lost_track_buffer).
            minimum_consecutive_frames: Detections needed before confirming a track.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            _bt = sv.ByteTrack
        self._tracker = _bt(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
            frame_rate=frame_rate,
            minimum_consecutive_frames=minimum_consecutive_frames,
        )

    def update(self, yolo_result: Results) -> sv.Detections:
        """
        Process one frame's YOLO result and return tracked detections.

        Args:
            yolo_result: Single ultralytics Results object — the [0] element
                         returned by model(frame) — or an sv.Detections.

        Returns:
            sv.Detections with tracker_id filled in.
            Detections whose track has not yet been confirmed have tracker_id=None.
            Returns an empty sv.Detections when no objects are detected.
        """
        # 已經是 Detections 的（例如依類別分流後的商品）直接用
        detections = (yolo_result if isinstance(yolo_result, sv.Detections)
                      else sv.Detections.from_ultralytics(yolo_result))
        if len(detections) == 0:
            return detections
        return self._tracker.update_with_detections(detections)

    def reset(self) -> None:
        """Clear all track state. Call when switching to a new video source."""
        self._tracker.reset()

    @property
    def active_track_count(self) -> int:
        """Number of currently active tracks."""
        return len(self._tracker.tracked_tracks)