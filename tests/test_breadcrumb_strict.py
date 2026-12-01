"""breadcrumb_strict（obstacle_r1 項目 D）：只在身分已確認的幀放 crumb、里程計過期或跳動的處理、
crumb 的保留與清除。預設關閉，關閉時行為與加入之前相同。"""
import math

import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.geometry import RobotPose
from follow.odometry import OdometryProvider
from follow.pipeline import FollowPipeline
from follow.runner import parse_args
from follow.types import State, StepInput

DT = 0.1
FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


class FakeOdom(OdometryProvider):
    def __init__(self):
        self.pose = RobotPose(0.0, 0.0, 0.0, 0.0)
        self.age = 0.05

    def get_pose(self, now):
        return RobotPose(self.pose.x, self.pose.y, self.pose.yaw, now)

    def age_s(self):
        return self.age


def truncated(track_id=1):
    p = make_person(track_id=track_id)
    p.keypoints[:, 2] = 0.1        # 頭與雙肩都看不到 → 規則 Q 延後
    return p


def build(strict=True, mode="breadcrumb", odom=None):
    cfg = Config(bind_rule="r0", enroll_phase=False, control_mode=mode, breadcrumb_strict=strict)
    odom = odom or FakeOdom()
    pipe = FollowPipeline(config=cfg, scorer=FakeScorer(default=0.95), odometry=odom)
    t = -1.0
    for _ in range(cfg.bind_frames):
        pipe.step(StepInput(now=t, persons=[make_person(gesture=True)], depth={1: 2.0},
                            bearings={1: 0.0}, frame=FRAME))
        t += DT
    assert pipe.state_machine.state is State.FOLLOWING
    return pipe, odom


def walk(pipe, t0, n, person_fn=make_person, y0=0.0, visible=True):
    """人往左橫移（每拍 0.3 m，超過 crumb 間距 0.25 m），回傳最後一拍的結果。"""
    r = None
    for k in range(n):
        y = y0 + 0.3 * k
        persons = [person_fn()] if visible else []
        r = pipe.step(StepInput(now=t0 + k * DT, persons=persons,
                                depth={1: math.hypot(2.0, y)} if visible else {},
                                bearings={1: math.atan2(y, 2.0)} if visible else {}, frame=FRAME))
    return r


def test_defaults_off_and_validation(monkeypatch):
    c = Config()
    assert c.breadcrumb_strict is False
    assert (c.breadcrumb_odom_max_age_s, c.breadcrumb_odom_jump_m, c.breadcrumb_odom_jump_rad) == (0.5, 0.3, 0.6)
    monkeypatch.setenv("BREADCRUMB_STRICT", "1")
    assert Config().breadcrumb_strict is True
    with pytest.raises(ValueError):
        Config(breadcrumb_odom_max_age_s=0)


def test_strict_has_no_effect_in_direct_mode():
    pipe, _ = build(strict=True, mode="direct")
    assert not pipe.breadcrumb_strict


def test_crumbs_laid_on_confirmed_frames():
    pipe, _ = build()
    walk(pipe, 0.0, 5)
    assert len(pipe.controller.trail) >= 4


@pytest.mark.parametrize("strict", [False, True])
def test_no_crumbs_while_verify_is_deferred(strict):
    pipe, _ = build(strict=strict)
    walk(pipe, 0.0, 10)
    grew_while_deferred = 0
    deferred_frames = 0
    for k in range(18):                           # 之後全是截斷畫面：verify 在 1.2 s 到期後一直延後（3.2 s 逾時）
        before = len(pipe.controller.trail)
        was_deferred = pipe.state_machine.verify_deferred
        r = walk(pipe, 1.0 + k * DT, 1, person_fn=truncated, y0=0.3 * (10 + k))
        if was_deferred and pipe.state_machine.verify_deferred:
            deferred_frames += 1
            grew_while_deferred += len(pipe.controller.trail) - before
        assert r.state is State.FOLLOWING
    assert deferred_frames >= 5
    if strict:
        assert grew_while_deferred == 0            # 延後中不放
    else:
        assert grew_while_deferred > 0             # 既有行為：照放


def test_odom_stale_no_crumb_and_zero_linear():
    pipe, odom = build()
    walk(pipe, 0.0, 3)
    n = len(pipe.controller.trail)
    odom.age = 0.8
    r = walk(pipe, 0.3, 3, y0=0.9)
    assert len(pipe.controller.trail) == n
    assert r.command.linear_x == 0.0
    assert any(e.startswith("BREADCRUMB odom stale") for e in r.events)
    odom.age = None                                # 從未收到也算過期
    r = walk(pipe, 0.6, 1, y0=2.0)
    assert r.command.linear_x == 0.0


def test_odom_jump_clears_trail_and_zeroes_linear():
    pipe, odom = build()
    walk(pipe, 0.0, 4)
    assert len(pipe.controller.trail) > 0
    odom.pose = RobotPose(3.0, -2.0, 1.0, 0.0)       # bringup 重啟、odom 歸零之類
    r = walk(pipe, 0.4, 1, y0=1.2)
    assert len(pipe.controller.trail) == 0
    assert r.command.linear_x == 0.0
    assert any("odom jump" in e for e in r.events)
    r = walk(pipe, 0.5, 2, y0=1.5)                 # 之後穩定 → 恢復
    assert len(pipe.controller.trail) > 0


@pytest.mark.parametrize("strict", [False, True])
def test_lost_keeps_trail_only_when_strict_and_idle_clears(strict):
    pipe, _ = build(strict=strict)
    walk(pipe, 0.0, 4)
    n = len(pipe.controller.trail)
    r = walk(pipe, 0.4, 3, visible=False)
    assert r.state is State.LOST and r.command.linear_x == 0.0 and r.command.angular_z == 0.0
    assert len(pipe.controller.trail) == (n if strict else 0)
    # 找回：保留舊 crumb（strict）
    r = walk(pipe, 0.7, 1, y0=1.2)
    assert r.state is State.FOLLOWING
    if strict:
        assert len(pipe.controller.trail) >= 1
    # LOST 逾時 → IDLE：清空
    walk(pipe, 0.8, 2, visible=False)
    r = walk(pipe, 12.0, 1, visible=False)
    assert r.state is State.IDLE and len(pipe.controller.trail) == 0


def test_runner_flags():
    a = parse_args(["--bag", "x.db3", "--out-dir", "o", "--detector", "d"])
    assert a.control_mode is None and a.breadcrumb_strict is False
    a = parse_args(["--bag", "x.db3", "--out-dir", "o", "--detector", "d",
                    "--control-mode", "breadcrumb", "--breadcrumb-strict"])
    assert a.control_mode == "breadcrumb" and a.breadcrumb_strict is True
