"""控制律閉環模擬：人的軌跡 ＋ SimulatedOdometryProvider，兩種 control_mode 都跑。

整條 FollowPipeline（狀態機、WAITING 遲滯、guard、控制器）都是真的；觀測則由模擬
直接給：人相對車的地面距離與方位角經 StepInput.depth／bearings 餵進去（與相機外參
啟用時的路徑相同），不經過影像幾何。車的位置由 pipeline 每拍呼叫
SimulatedOdometryProvider.integrate() 推進，閉環成立。
"""
import math
from dataclasses import dataclass, field

import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.control import FollowController
from follow.geometry import RobotPose, TargetObservation, wrap_angle, world_to_body
from follow.odometry import SimulatedOdometryProvider
from follow.pipeline import FollowPipeline
from follow.types import State, StepInput

DT = 0.1
MODES = ("direct", "breadcrumb")


@dataclass
class Log:
    t: list = field(default_factory=list)
    dist: list = field(default_factory=list)
    lin: list = field(default_factory=list)
    ang: list = field(default_factory=list)
    state: list = field(default_factory=list)
    pose: list = field(default_factory=list)
    person: list = field(default_factory=list)


def simulate(mode, traj, duration, visible=lambda t: True, start=(2.0, 0.0)):
    """traj(t) -> 人的世界座標 (x, y)，t 從綁定完成（t=0）算起。"""
    cfg = Config(bind_rule="r0", enroll_phase=False, control_mode=mode)
    sim = SimulatedOdometryProvider(RobotPose(0.0, 0.0, 0.0, -1.0))
    pipe = FollowPipeline(config=cfg, scorer=FakeScorer(default=0.95), odometry=sim)
    # 綁定：人站在 start，比手勢 bind_frames 拍（綁定期間車不動）
    t = -1.0
    for _ in range(cfg.bind_frames):
        d = math.hypot(*start)
        pipe.step(StepInput(now=t, persons=[make_person(track_id=1, gesture=True)],
                            depth={1: d}, bearings={1: math.atan2(start[1], start[0])}))
        t += DT
    assert pipe.state_machine.state is State.FOLLOWING
    log = Log()
    n = int(round(duration / DT))
    for k in range(n + 1):
        t = k * DT
        pose = sim.get_pose(t)
        px, py = traj(t)
        bx, by = world_to_body(pose, px, py)
        d, b = math.hypot(bx, by), math.atan2(by, bx)
        persons = [make_person(track_id=1)] if visible(t) else []
        r = pipe.step(StepInput(now=t, persons=persons, depth={1: d} if persons else {},
                                bearings={1: b} if persons else {}))
        log.t.append(t)
        log.dist.append(d)
        log.lin.append(r.command.linear_x)
        log.ang.append(r.command.angular_z)
        log.state.append(r.state)
        log.pose.append(sim.get_pose(t))
        log.person.append((px, py))
    return log, cfg


def straight_away(t):
    return 2.0 + 0.2 * t, 0.0


def left_turn(t):
    """沿 +x 走 10 s（0.2 m/s），在 (4, 0) 左轉 90°，沿 +y 再走。"""
    if t <= 10.0:
        return 2.0 + 0.2 * t, 0.0
    return 4.0, 0.2 * (t - 10.0)


def path_deviation(p):
    """車的位置離人走過的折線多遠：前段是 y=0 (x≤4)，後段是 x=4 (y≥0)。"""
    x, y = p
    d1 = abs(y) if x <= 4.0 else math.hypot(x - 4.0, y)
    d2 = abs(x - 4.0) if y >= 0.0 else math.hypot(x - 4.0, y)
    return min(d1, d2)


@pytest.mark.parametrize("mode", MODES)
def test_s1_follows_a_person_walking_straight_away(mode):
    log, _ = simulate(mode, straight_away, 30.0)
    after = [d for t, d in zip(log.t, log.dist) if t >= 5.0]
    assert min(after) >= 1.2 and max(after) <= 2.0, (min(after), max(after))
    assert min(log.dist) >= 0.8


@pytest.mark.parametrize("mode", MODES)
def test_regression_does_not_stall_with_odometry(mode):
    """曾經的問題：接上里程計約 5 s 後 linear_x 變 0、人越走越遠（30 s 時 7.5 m）。"""
    log, _ = simulate(mode, straight_away, 30.0)
    i10 = log.t.index(10.0)
    assert log.lin[i10] > 0.1
    assert log.dist[-1] < 2.0
    assert log.pose[-1].x > 4.0


def _s2(mode):
    log, _ = simulate(mode, left_turn, 40.0)
    final_heading_err = abs(wrap_angle(log.pose[-1].yaw - math.pi / 2))
    max_dev = max(path_deviation((p.x, p.y)) for p in log.pose)
    return log, final_heading_err, max_dev


@pytest.mark.parametrize("mode", MODES)
def test_s2_left_turn_keeps_direction(mode):
    log, heading_err, _ = _s2(mode)
    assert math.degrees(heading_err) <= 20.0
    assert log.dist[-1] < 2.5


def test_s2_breadcrumb_cuts_the_corner_less_than_direct():
    _, _, dev_direct = _s2("direct")
    _, _, dev_crumb = _s2("breadcrumb")
    assert dev_crumb < dev_direct, (dev_crumb, dev_direct)


@pytest.mark.parametrize("mode", MODES)
def test_s3_person_stops(mode):
    stop_t = 10.0

    def traj(t):
        return 2.0 + 0.2 * min(t, stop_t), 0.0

    log, _ = simulate(mode, traj, stop_t + 5.0)
    i = log.t.index(stop_t + 3.0)
    assert 1.3 <= log.dist[i] <= 1.7
    assert all(abs(v) < 0.03 for v in log.lin[i:])


@pytest.mark.parametrize("mode", MODES)
def test_s4_person_comes_close_never_reverse(mode):
    def traj(t):
        return max(0.6, 2.0 - 0.3 * t), 0.0

    log, cfg = simulate(mode, traj, 10.0)
    assert all(v >= 0.0 for v in log.lin)
    close = [i for i, d in enumerate(log.dist) if d < cfg.wait_enter_dist_m]
    assert close
    assert all(log.state[i] is State.WAITING and log.lin[i] == 0.0 for i in close)


@pytest.mark.parametrize("mode", MODES)
def test_s5_target_disappears_zero_next_tick(mode):
    log, _ = simulate(mode, straight_away, 12.0, visible=lambda t: t < 10.0)
    i = log.t.index(10.0)
    assert log.lin[i - 1] > 0.0
    assert log.lin[i] == 0.0 and log.ang[i] == 0.0
    assert log.state[i] is State.LOST


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("traj", [straight_away, left_turn], ids=["straight", "left_turn"])
def test_s6_limits(mode, traj):
    log, cfg = simulate(mode, traj, 30.0)
    assert max(abs(v) for v in log.lin) <= cfg.max_linear_ms + 1e-9
    assert max(abs(w) for w in log.ang) <= cfg.max_angular_rads + 1e-9
    for a, b in zip(zip(log.lin, log.ang), zip(log.lin[1:], log.ang[1:])):
        assert abs(b[0] - a[0]) <= cfg.max_linear_accel_ms2 * DT + 1e-9
        assert abs(b[1] - a[1]) <= cfg.max_angular_accel_rads2 * DT + 1e-9


@pytest.mark.parametrize("mode", MODES)
def test_s7_person_on_left_turns_left(mode):
    # 綁定時人就站在左前方（不要瞬移：breadcrumb 模式會先沿綁定位置留下的 crumb 走）
    log, _ = simulate(mode, lambda t: (2.5, 0.8), 1.0, start=(2.5, 0.8))
    assert all(w > 0.0 for w in log.ang)


@pytest.mark.parametrize("mode", MODES)
def test_controller_alone_without_distance_decelerates(mode):
    """這一拍沒有距離（深度被拒）：不做任何估計，依加速度限制減速。"""
    cfg = Config(control_mode=mode)
    c = FollowController(cfg)
    obs = TargetObservation(x=3.0, y=0.0, distance=3.0, bearing=0.0, timestamp=0.0)
    first = c.update(0.0, True, True, target_obs=obs)
    assert first.linear_x > 0
    nxt = c.update(0.1, True, True)
    assert 0.0 <= nxt.linear_x < first.linear_x


def test_control_mode_defaults_and_validation(monkeypatch):
    assert Config().control_mode == "direct"
    assert Config().lookahead_m == 0.6
    with pytest.raises(ValueError):
        Config(control_mode="pid")
    monkeypatch.setenv("CONTROL_MODE", "Breadcrumb")
    assert Config().control_mode == "breadcrumb"
