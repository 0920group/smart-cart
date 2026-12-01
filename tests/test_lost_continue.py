"""⚠️ lost_continue_trail（obstacle_r1 項目 E）：跟丟後沿已確認路徑續行的每一條限制。"""
import math

import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.geometry import RobotPose
from follow.lost_continue import guard_status_ok
from follow.odometry import OdometryProvider
from follow.pipeline import FollowPipeline
from follow.runner import parse_args
from follow.types import State, StepInput

DT = 0.1
FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)
GOOD = {"obstacle_guard_enabled": True, "scan_age_s": 0.1, "nearest_front_m": None, "action": "none"}


class FakeOdom(OdometryProvider):
    def __init__(self):
        self.pose = RobotPose(0.0, 0.0, 0.0, 0.0)
        self.age = 0.05

    def get_pose(self, now):
        return RobotPose(self.pose.x, self.pose.y, self.pose.yaw, now)

    def age_s(self):
        return self.age


class FakeStatus:
    def __init__(self, status=GOOD, age=0.1):
        self.status, self.age = dict(status) if status else status, age

    def __call__(self):
        return None if self.status is None else (self.status, self.age)


def build(status=None, strict=True, cont=True, scorer=None, **cfg_kw):
    cfg = Config(bind_rule="r0", enroll_phase=False, control_mode="breadcrumb", breadcrumb_strict=strict,
                 lost_continue_trail=cont, **cfg_kw)
    odom = FakeOdom()
    status = FakeStatus() if status is None else status
    pipe = FollowPipeline(config=cfg, scorer=scorer or FakeScorer(default=0.95), odometry=odom,
                          guard_status=status)
    t = -1.0
    for _ in range(cfg.bind_frames):
        pipe.step(StepInput(now=t, persons=[make_person(gesture=True)], depth={1: 2.0},
                            bearings={1: 0.0}, frame=FRAME))
        t += DT
    assert pipe.state_machine.state is State.FOLLOWING
    return pipe, odom, status


def see(pipe, t, x, y=0.0, person=None):
    return pipe.step(StepInput(now=t, persons=[person or make_person()], depth={1: math.hypot(x, y)},
                               bearings={1: math.atan2(y, x)}, frame=FRAME))


def gone(pipe, t):
    return pipe.step(StepInput(now=t, persons=[], frame=FRAME))


def walk_away(pipe, n=12, x0=2.0, dx=0.2):
    """車不動，人沿 +x 走（每拍 0.2 m）；回傳下一拍的時間。"""
    for k in range(n):
        see(pipe, k * DT, x0 + dx * k)
    return n * DT


def test_defaults_off_and_validation():
    c = Config()
    assert c.lost_continue_trail is False and c.lost_search_rotate is False
    assert (c.lost_continue_max_linear_ms, c.lost_continue_max_s, c.lost_continue_max_m) == (0.10, 3.0, 1.5)
    assert c.lost_continue_status_max_age_s == 0.5
    with pytest.raises(ValueError):
        Config(lost_continue_max_linear_ms=0.3)          # 不可超過 max_linear_ms
    with pytest.raises(ValueError):
        Config(lost_continue_max_s=0)


def test_guard_status_ok_conditions():
    assert guard_status_ok(None, 0.5)[0] is False
    assert guard_status_ok(lambda: None, 0.5) == (False, "guard status never received")
    assert guard_status_ok(FakeStatus(GOOD, 0.6), 0.5)[0] is False                         # 訊息不新鮮
    assert guard_status_ok(FakeStatus({**GOOD, "obstacle_guard_enabled": False}), 0.5)[0] is False
    assert guard_status_ok(FakeStatus({**GOOD, "scan_age_s": 0.5}), 0.5)[0] is False       # 須 < 0.5
    assert guard_status_ok(FakeStatus({**GOOD, "scan_age_s": None}), 0.5)[0] is False
    assert guard_status_ok(FakeStatus(GOOD, 0.1), 0.5) == (True, "ok")


def test_target_lost_with_fresh_guard_continues_slowly_without_new_crumbs():
    pipe, odom, _ = build()
    t = walk_away(pipe)
    crumbs = pipe.controller.trail.points
    assert len(crumbs) >= 5
    r = gone(pipe, t)
    assert r.state is State.LOST
    assert any(e.startswith("CONTINUE start") for e in r.events)
    assert 0.0 < r.command.linear_x <= 0.10 + 1e-12          # 從 0.22 直接截到 0.10
    for k in range(1, 10):
        r = gone(pipe, t + k * DT)
        assert r.state is State.LOST and 0.0 <= r.command.linear_x <= 0.10 + 1e-12
        assert pipe.controller.trail.points == crumbs        # 不新增路徑點


def test_continuation_end_is_last_confirmed_point():
    pipe, _, _ = build()
    t = walk_away(pipe)
    gone(pipe, t)
    assert pipe._continuer.path[-1] == pytest.approx((2.0 + 0.2 * 11, 0.0))


@pytest.mark.parametrize("status", [
    FakeStatus(None),                                         # 從未收到
    FakeStatus(GOOD, 0.8),                                    # 訊息不新鮮
    FakeStatus({**GOOD, "obstacle_guard_enabled": False}),    # 第一層沒開
    FakeStatus({**GOOD, "scan_age_s": 0.7}),                  # 光達過期
])
def test_no_fresh_guard_status_means_immediate_stop(status):
    pipe, _, _ = build(status=status)
    t = walk_away(pipe)
    r = gone(pipe, t)
    assert r.state is State.LOST and (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)
    assert any(e.startswith("CONTINUE refused") for e in r.events)


def test_no_status_source_means_immediate_stop():
    cfg = Config(bind_rule="r0", enroll_phase=False, control_mode="breadcrumb", breadcrumb_strict=True,
                 lost_continue_trail=True)
    pipe = FollowPipeline(config=cfg, scorer=FakeScorer(default=0.95), odometry=FakeOdom())
    for k in range(cfg.bind_frames):
        pipe.step(StepInput(now=-1.0 + k * DT, persons=[make_person(gesture=True)], depth={1: 2.0},
                            bearings={1: 0.0}, frame=FRAME))
    t = walk_away(pipe)
    r = gone(pipe, t)
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)


@pytest.mark.parametrize("strict,cont", [(False, True), (True, False)])
def test_requires_flag_and_breadcrumb_strict(strict, cont):
    pipe, _, _ = build(strict=strict, cont=cont)
    t = walk_away(pipe)
    r = gone(pipe, t)
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)
    assert not any(e.startswith("CONTINUE") for e in r.events)


def test_verify_failed_means_immediate_stop():
    scorer = FakeScorer(default=0.95)
    pipe, _, _ = build(scorer=scorer)
    t = walk_away(pipe, n=12)
    scorer.default = 0.3                                     # 下一次 verify 失敗
    r = None
    for k in range(20):
        r = see(pipe, t + k * DT, 4.4)
        if r.state is State.LOST:
            break
    assert r.state is State.LOST and r.diagnostics.transition.reason.value == "VERIFY_FAILED"
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)
    assert any(e.startswith("CONTINUE refused (lost reason VERIFY_FAILED") for e in r.events)


def test_verify_deferred_timeout_means_immediate_stop():
    pipe, _, _ = build()
    t = walk_away(pipe, n=12)
    trunc = make_person()
    trunc.keypoints[:, 2] = 0.1
    r = None
    for k in range(40):
        r = see(pipe, t + k * DT, 4.4, person=trunc)
        if r.state is State.LOST:
            break
    assert r.diagnostics.transition.reason.value == "VERIFY_DEFERRED_TIMEOUT"
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)


def test_guard_suspicious_means_immediate_stop():
    pipe, _, _ = build()
    t = walk_away(pipe, n=12)
    r = see(pipe, t, 9.5)                                     # 0.1 s 內跳 5 m：物理上不可能
    assert r.state is State.LOST and r.diagnostics.transition.reason.value == "GUARD_SUSPICIOUS"
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)


def test_time_limit():
    pipe, _, _ = build()
    t = walk_away(pipe)
    lin = []
    for k in range(40):
        r = gone(pipe, t + k * DT)
        lin.append(r.command.linear_x)
        if any("CONTINUE stop" in e for e in r.events):
            assert any("time limit" in e for e in r.events)
            break
    assert k * DT == pytest.approx(3.0, abs=DT + 1e-9)
    assert r.command.linear_x == 0.0
    r = gone(pipe, t + (k + 1) * DT)
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)


def test_distance_limit():
    pipe, odom, _ = build()
    t = walk_away(pipe)
    for k in range(30):
        r = gone(pipe, t + k * DT)
        if any("CONTINUE stop" in e for e in r.events):
            break
        odom.pose = RobotPose(odom.pose.x + 0.2, 0.0, 0.0, 0.0)    # 車照指令往前（模擬里程計）
    assert any("distance limit" in e for e in r.events)
    assert odom.pose.x == pytest.approx(1.6, abs=0.21)
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)


def test_reached_end():
    pipe, odom, _ = build(lost_continue_max_m=20.0, lost_continue_max_s=100.0)
    t = walk_away(pipe, n=6)                                  # 終點在 x = 3.0
    for k in range(60):
        r = gone(pipe, t + k * DT)
        if any("CONTINUE stop" in e for e in r.events):
            break
        odom.pose = RobotPose(odom.pose.x + 0.1, 0.0, 0.0, 0.0)
    assert any("reached" in e for e in r.events)
    assert abs(odom.pose.x - 3.0) <= 0.36


def test_odom_stale_during_continuation_stops():
    pipe, odom, _ = build()
    t = walk_away(pipe)
    r = gone(pipe, t)
    assert r.command.linear_x > 0
    odom.age = 0.9
    r = gone(pipe, t + DT)
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)
    assert any("odom not trusted" in e for e in r.events)


def test_status_goes_stale_during_continuation_stops():
    pipe, _, status = build()
    t = walk_away(pipe)
    assert gone(pipe, t).command.linear_x > 0
    status.age = 0.7
    r = gone(pipe, t + DT)
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)


def test_reacquire_during_continuation_returns_to_normal_flow():
    pipe, _, _ = build()
    t = walk_away(pipe)
    gone(pipe, t)
    gone(pipe, t + DT)
    r = see(pipe, t + 2 * DT, 4.4)
    assert r.state is State.FOLLOWING and any("reacquired" in e for e in r.events)
    assert pipe._continuer.mode == "idle"


def test_search_rotate_only_turns_and_is_off_by_default():
    # 人往左走後消失：最後的行進方向是 +y；車不動 → 3 s 後時間上限停車，接著原地左轉
    pipe, odom, _ = build(lost_search_rotate=True)
    for k in range(12):
        see(pipe, k * DT, 2.0, 0.2 * k)
    t = 12 * DT
    seen_rotate = False
    for k in range(80):
        r = gone(pipe, t + k * DT)
        if pipe._continuer.mode == "searching" and r.command.angular_z != 0.0:
            seen_rotate = True
            assert r.command.linear_x == 0.0
        if pipe._continuer.mode == "done":
            break
    assert seen_rotate and pipe._continuer.mode == "done"
    r = gone(pipe, t + (k + 1) * DT)
    assert (r.command.linear_x, r.command.angular_z) == (0.0, 0.0)


def test_runner_flags():
    a = parse_args(["--bag", "x.db3", "--out-dir", "o", "--detector", "d"])
    assert a.lost_continue_trail is False and a.lost_search_rotate is False
    assert a.guard_status_topic == "/cmd_vel_guard/status"
    a = parse_args(["--bag", "x.db3", "--out-dir", "o", "--detector", "d", "--lost-continue-trail",
                    "--lost-search-rotate"])
    assert a.lost_continue_trail and a.lost_search_rotate
