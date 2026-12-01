"""Perception: yolo26n-pose TensorRT engine + BoT-SORT, wrapped to a plain
list of Person. Nothing downstream should need to know about ultralytics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .types import Person

# 追蹤器設定納入版控：讀 repo 內的複本，不再吃 ultralytics 套件內建的預設檔。
# 套件升級或重裝時那份預設檔會變，而 GMC 方法、track_buffer 這些值直接決定
# 追蹤行為，靜默改掉會讓同一份錄影跑出不同結果。路徑相對於這個模組檔案，
# 所以從哪個 cwd 呼叫都一樣。
TRACKER_CONFIG = Path(__file__).resolve().parent / "trackers" / "botsort.yaml"


class Perception:
    """Thin adapter over ultralytics tracking.

    The engine must be loaded inside a container started with `--runtime nvidia`;
    without it the TensorRT import fails on libnvdla_compiler.so.
    """

    def __init__(
        self,
        weights: Path | str,
        tracker: Path | str = TRACKER_CONFIG,
        task: str = "pose",
        conf: float = 0.25,
    ):
        from ultralytics import YOLO  # noqa: PLC0415 - lazy, keeps package importable

        self.weights = str(weights)
        self.tracker = str(tracker)
        self.conf = conf
        self.model = YOLO(self.weights, task=task)

    def reset(self) -> bool:
        """Drop tracker state, including the GMC previous-frame buffer.

        Necessary whenever the input resolution changes: BoT-SORT's sparseOptFlow
        GMC keeps a downscaled previous frame and cv2.calcOpticalFlowPyrLK asserts
        if the next frame is a different size.
        """
        try:
            for tracker in getattr(self.model.predictor, "trackers", []):
                tracker.reset()
            return True
        except Exception:
            return False

    def process(self, frame: np.ndarray) -> list[Person]:
        result = self.model.track(
            frame, persist=True, tracker=self.tracker, conf=self.conf, verbose=False
        )[0]
        return self._to_persons(result)

    @staticmethod
    def _to_persons(result) -> list[Person]:
        persons: list[Person] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.xyxy is None:
            return persons

        xyxy = boxes.xyxy.detach().cpu().numpy()
        ids: list[Optional[int]]
        if boxes.id is not None:
            ids = [int(v) for v in boxes.id.detach().cpu().tolist()]
        else:
            ids = [None] * len(xyxy)
        confs = (
            boxes.conf.detach().cpu().numpy()
            if getattr(boxes, "conf", None) is not None
            else np.ones(len(xyxy), dtype=np.float32)
        )

        kp_data = None
        keypoints = getattr(result, "keypoints", None)
        if keypoints is not None and keypoints.data is not None:
            kp_data = keypoints.data.detach().cpu().numpy()

        for i, box in enumerate(xyxy):
            persons.append(
                Person(
                    track_id=ids[i] if i < len(ids) else None,
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    conf=float(confs[i]) if i < len(confs) else 1.0,
                    keypoints=kp_data[i] if kp_data is not None and i < len(kp_data) else None,
                )
            )
        return persons
