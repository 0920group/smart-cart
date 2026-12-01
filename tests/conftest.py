import sys
from pathlib import Path

import numpy as np
import pytest

# follow/ lives at the repo root, one level above this file; insert that
# path explicitly so imports work regardless of the invocation cwd, and
# guard against duplicate entries if it's already on sys.path.
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from follow.config import Config  # noqa: E402
from follow.types import Person  # noqa: E402


@pytest.fixture
def config():
    # make_person(gesture=True) 是舊的 R0 姿勢（手腕過肩），既有測試都以它綁定，
    # 所以共用 fixture 明確指定 r0。R3 的行為在 tests/test_bind_rule.py。
    # 既有測試假設綁定後直接進 FOLLOWING，所以也關掉建檔期；ENROLLING 的行為在
    # tests/test_enroll_phase.py。
    return Config(bind_rule="r0", enroll_phase=False)


@pytest.fixture
def frame(config):
    return np.zeros((config.frame_height, config.frame_width, 3), dtype=np.uint8)


def make_person(track_id=1, cx=640.0, cy=360.0, w=180.0, h=420.0, gesture=False, conf=0.9):
    """Synthetic Person with a plausible COCO-17 keypoint layout."""
    bbox = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    top = cy - h / 2
    kp = np.zeros((17, 3), dtype=np.float32)
    shoulder_y = top + h * 0.22
    kp[5] = (cx - w * 0.3, shoulder_y, 0.9)
    kp[6] = (cx + w * 0.3, shoulder_y, 0.9)
    wrist_y = shoulder_y - h * 0.1 if gesture else shoulder_y + h * 0.35
    kp[9] = (cx - w * 0.4, wrist_y, 0.9)
    kp[10] = (cx + w * 0.4, wrist_y, 0.9)
    kp[11] = (cx - w * 0.25, top + h * 0.55, 0.9)
    kp[12] = (cx + w * 0.25, top + h * 0.55, 0.9)
    return Person(track_id=track_id, bbox=bbox, conf=conf, keypoints=kp)


class FakeScorer:
    """Configurable ReID stand-in: score per track id, overridable at runtime."""

    def __init__(self, scores=None, default=0.4):
        self.scores = dict(scores or {})
        self.default = default
        self.enrolled = 0
        self.enroll_sources: list[str] = []
        self.return_none = False

    @property
    def sample_count(self):
        return self.enrolled

    def reset(self):
        self.enrolled = 0

    def enroll(self, frame, person, *, source="auto"):
        self.enrolled += 1
        self.enroll_sources.append(source)
        return True

    def score(self, frame, person):
        if self.return_none or self.enrolled == 0:
            return None
        return self.scores.get(person.track_id, self.default)


@pytest.fixture
def make_person_fixture():
    return make_person


@pytest.fixture
def scorer():
    return FakeScorer()
