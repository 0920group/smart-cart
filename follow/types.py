"""Shared data types. Kept dependency-light so tests can build them by hand."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import numpy as np

from .diagnostics import StepDiagnostics

# COCO-17 keypoint indices used by yolo26n-pose.
L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12


@dataclass
class Person:
    """One detected person in one frame."""

    track_id: Optional[int]
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    conf: float = 1.0
    keypoints: Optional[np.ndarray] = None  # (17, 3) of x, y, conf

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def height(self) -> float:
        _, y1, _, y2 = self.bbox
        return max(0.0, y2 - y1)


class State(str, Enum):
    IDLE = "IDLE"
    FOLLOWING = "FOLLOWING"
    LOST = "LOST"
    WAITING = "WAITING"
    # 綁定後建檔期：車不動、顧客原地轉一圈收樣本。送零速度，視同 IDLE。
    ENROLLING = "ENROLLING"


@dataclass
class Command:
    """Velocity command. Published by follow.ros2.bridge.CommandBridge (runner --ros2)."""

    linear_x: float = 0.0
    angular_z: float = 0.0

    def is_zero(self) -> bool:
        return self.linear_x == 0.0 and self.angular_z == 0.0

    def as_tuple(self) -> tuple[float, float]:
        return self.linear_x, self.angular_z


@dataclass
class StepInput:
    """One tick of the pipeline.

    `persons is None` means perception produced no result for this tick (a stall,
    which the watchdog must catch). An empty list means perception ran and saw
    nobody -- a very different situation.
    """

    now: float
    persons: Optional[Sequence[Person]]
    depth: dict[int, float] = field(default_factory=dict)  # track_id -> metres
    frame: Optional[np.ndarray] = None
    # track_id -> 地面座標的方位角（rad，左為正）。只有啟用相機外參時才會填；
    # 有值時控制器用它和 depth 裡的地面距離，不再由 bbox 算方位角。
    bearings: dict[int, float] = field(default_factory=dict)
    # FOLLOW_SEARCH（預設關閉）：FollowPipeline 依護欄狀態算好，這一拍若進 LOST 就改為尋人模式。
    # 旗標關閉時永遠是 False，狀態機不讀它。
    search_armed: bool = False
    # CROSS_GUARD（預設關閉）：FollowPipeline 在這一拍先取好的車體位姿（有 x、y、theta），狀態機用它把人的
    # 位置換成世界座標。旗標關閉時永遠是 None，狀態機不讀它。
    robot_pose: Optional[object] = None


@dataclass
class StepResult:
    state: State
    target_id: Optional[int]
    target: Optional[Person]
    distance_m: Optional[float]
    command: Command
    watchdog_tripped: bool
    events: list[str] = field(default_factory=list)
    # Full "why" for this tick. Always populated by FollowPipeline.step();
    # see follow.diagnostics.StepDiagnostics.
    diagnostics: Optional[StepDiagnostics] = None
