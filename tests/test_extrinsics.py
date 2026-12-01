"""相機外參：深度 Z → 地面距離與方位角（follow.geometry.camera_point_to_body）。"""
import math

import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.depth import DepthSampler
from follow.geometry import CameraExtrinsics, camera_point_to_body
from follow.pipeline import FollowPipeline
from follow.runner import Intrinsics, SourceFrame, run

FX, FY, PPX, PPY = 908.52, 908.73, 627.24, 345.75


def project(fwd, left, up, pitch_deg):
    """水平座標的一點（相機為原點）→ 相機會看到的 (u, v, Z)。camera_point_to_body 的反函數。"""
    th = math.radians(pitch_deg)
    z = fwd * math.cos(th) + up * math.sin(th)
    y_cam = fwd * math.sin(th) - up * math.cos(th)
    x_cam = -left
    return PPX + x_cam * FX / z, PPY + y_cam * FY / z, z


def test_pitch_30_person_at_1_5m_hip_0_65m_above_lens():
    u, v, z = project(1.5, 0.0, 0.65, 30.0)
    assert z == pytest.approx(1.624, abs=0.001)
    x, y = camera_point_to_body(u, v, z, FX, FY, PPX, PPY, CameraExtrinsics(pitch_deg=30.0))
    assert math.hypot(x, y) == pytest.approx(1.5, abs=0.01)
    assert abs(y) < 1e-9


@pytest.mark.parametrize("fwd,left,up,pitch", [(2.5, 0.3, 0.6, 30.0), (1.0, -0.4, 0.7, 30.0),
                                               (3.0, 0.0, 0.2, 10.0), (1.2, 0.5, -0.1, -5.0)])
def test_round_trip(fwd, left, up, pitch):
    u, v, z = project(fwd, left, up, pitch)
    x, y = camera_point_to_body(u, v, z, FX, FY, PPX, PPY, CameraExtrinsics(pitch_deg=pitch))
    assert (x, y) == (pytest.approx(fwd, abs=1e-9), pytest.approx(left, abs=1e-9))


def test_lateral_sign():
    """人在畫面左邊（u < ppx）→ y > 0；相機裝在車體中線左邊（lateral > 0）→ 整體 y 再加上去。"""
    u, v, z = project(2.0, 0.5, 0.5, 30.0)
    assert u < PPX
    x, y = camera_point_to_body(u, v, z, FX, FY, PPX, PPY, CameraExtrinsics(pitch_deg=30.0))
    assert y == pytest.approx(0.5)
    x2, y2 = camera_point_to_body(u, v, z, FX, FY, PPX, PPY,
                                  CameraExtrinsics(pitch_deg=30.0, lateral_m=0.1))
    assert y2 == pytest.approx(0.6) and x2 == pytest.approx(x)
    x3, y3 = camera_point_to_body(u, v, z, FX, FY, PPX, PPY,
                                  CameraExtrinsics(pitch_deg=30.0, lateral_m=-0.1))
    assert y3 == pytest.approx(0.4)


def test_forward_offset_adds_to_distance():
    u, v, z = project(1.5, 0.0, 0.65, 30.0)
    base = camera_point_to_body(u, v, z, FX, FY, PPX, PPY, CameraExtrinsics(pitch_deg=30.0))
    moved = camera_point_to_body(u, v, z, FX, FY, PPX, PPY,
                                 CameraExtrinsics(pitch_deg=30.0, forward_m=0.12))
    assert moved[0] == pytest.approx(base[0] + 0.12)
    assert math.hypot(*moved) == pytest.approx(1.62, abs=0.01)


def test_identity_flag():
    assert CameraExtrinsics().is_identity
    assert CameraExtrinsics.from_config(Config()).is_identity
    assert not CameraExtrinsics(forward_m=0.1).is_identity
    assert not CameraExtrinsics(height_m=0.25).is_identity


@pytest.mark.parametrize("kw", [{"camera_pitch_deg": 90.0}, {"camera_height_m": -0.1},
                                {"camera_forward_m": 2.0}, {"camera_lateral_m": -1.5}])
def test_invalid_extrinsics_rejected(kw):
    with pytest.raises(ValueError):
        Config(**kw)


def test_env_sets_extrinsics(monkeypatch):
    monkeypatch.setenv("CAMERA_PITCH_DEG", "30")
    monkeypatch.setenv("CAMERA_FORWARD_M", "0.1")
    c = Config()
    assert c.camera_pitch_deg == 30.0 and c.camera_forward_m == 0.1


# --- runner：全部是 0 時與舊路徑完全相同；有外參時距離與方位角換掉 --------------------------
INTR = Intrinsics(width=1280, height=720, fx=FX, fy=FY, ppx=PPX, ppy=PPY)


class Src:
    def __init__(self, n, depth):
        self.frames = [SourceFrame(now=i / 30.0, color_bgr=np.zeros((720, 1280, 3), np.uint8),
                                   depth_m=np.full((720, 1280), depth, np.float32),
                                   intrinsics=INTR, frame_number=i) for i in range(n)]
        self.i = 0

    def read(self):
        if self.i >= len(self.frames):
            return None
        self.i += 1
        return self.frames[self.i - 1]

    finished = False

    def close(self):
        pass


class Perc:
    def __init__(self, persons):
        self.persons = persons

    def process(self, img):
        return self.persons


def _run(config, persons, n=30, depth=2.0):
    sampler = DepthSampler(config)
    scorer = FakeScorer(default=0.95)
    pipe = FollowPipeline(config=config, scorer=scorer, depth=sampler)
    return run(Src(n, depth), Perc(persons), sampler, pipe, scorer, config)


def test_zero_extrinsics_rows_identical_to_old_path():
    base = Config(bind_rule="r0", enroll_phase=False)
    persons = [make_person(track_id=1, cx=400, gesture=True)]
    rows_a = _run(base, persons)
    rows_b = _run(Config(bind_rule="r0", enroll_phase=False, camera_pitch_deg=0.0,
                         camera_forward_m=0.0, camera_lateral_m=0.0, camera_height_m=0.0), persons)
    assert rows_a == rows_b
    assert any(r["state"] == "FOLLOWING" for r in rows_a)


def test_extrinsics_change_distance_and_bearing():
    cfg = Config(bind_rule="r0", enroll_phase=False, camera_pitch_deg=30.0)
    persons = [make_person(track_id=1, cx=400, gesture=True)]
    rows = _run(cfg, persons)
    followed = [r for r in rows if r["state"] == "FOLLOWING" and r["distance_m"]]
    assert followed
    old = _run(Config(bind_rule="r0", enroll_phase=False), persons)
    old_f = [r for r in old if r["state"] == "FOLLOWING" and r["distance_m"]]
    # 同一個 Z：仰角 30° 下地面距離與方位角都不一樣，且方位角仍是左正
    assert float(followed[-1]["distance_m"]) != float(old_f[-1]["distance_m"])
    assert float(followed[-1]["bearing_follow_deg"]) > 0
    assert followed[-1]["depth_raw_m"] == old_f[-1]["depth_raw_m"]


# --- 鏡頭偏航 camera_yaw_deg：左轉為正，機器人方位角 = 相機方位角 + yaw ----------------
@pytest.mark.parametrize("yaw", [10.0, -10.0])
def test_yaw_rotates_bearing(yaw):
    """正前方（u = ppx）的人：相機方位角 0，機器人方位角 = yaw；距離不變。"""
    x, y = camera_point_to_body(PPX, PPY, 2.0, FX, FY, PPX, PPY, CameraExtrinsics(yaw_deg=yaw))
    assert math.degrees(math.atan2(y, x)) == pytest.approx(yaw)
    assert math.hypot(x, y) == pytest.approx(2.0)


def test_yaw_applies_before_translation():
    """偏航只轉相機看到的那一段，鏡頭本身的安裝位置（forward/lateral）不跟著轉。"""
    x, y = camera_point_to_body(PPX, PPY, 2.0, FX, FY, PPX, PPY,
                                CameraExtrinsics(yaw_deg=90.0, forward_m=0.1, lateral_m=0.05))
    assert (x, y) == (pytest.approx(0.1), pytest.approx(2.05))


def test_yaw_flags_and_validation(monkeypatch):
    assert not CameraExtrinsics(yaw_deg=1.0).is_identity
    assert Config().camera_yaw_deg == 0.0
    monkeypatch.setenv("CAMERA_YAW_DEG", "-3.5")
    assert CameraExtrinsics.from_config(Config()).yaw_deg == -3.5
    with pytest.raises(ValueError):
        Config(camera_yaw_deg=60.0)


@pytest.mark.parametrize("yaw,sign", [(10.0, 1), (-10.0, -1)])
def test_yaw_runner_bearing_and_angular_sign(yaw, sign):
    """畫面正中央的人：yaw=+10° → 方位角 +10°（偏左）、angular_z > 0；yaw=−10° 相反。"""
    cfg = Config(bind_rule="r0", enroll_phase=False, camera_yaw_deg=yaw)
    rows = _run(cfg, [make_person(track_id=1, cx=PPX, gesture=True)], n=40)
    followed = [r for r in rows if r["state"] == "FOLLOWING" and r["distance_m"]]
    assert followed
    last = followed[-1]
    assert float(last["bearing_follow_deg"]) == pytest.approx(yaw, abs=0.05)
    assert sign * float(last["angular_z"]) > 0
    assert sign * float(last["heading_error_rad"]) > 0


@pytest.mark.parametrize("mode", ["direct", "breadcrumb"])
def test_yaw_breadcrumb_mode_same_sign(mode):
    cfg = Config(bind_rule="r0", enroll_phase=False, camera_yaw_deg=10.0, control_mode=mode)
    rows = _run(cfg, [make_person(track_id=1, cx=PPX, gesture=True)], n=40)
    assert float([r for r in rows if r["state"] == "FOLLOWING"][-1]["angular_z"]) > 0
