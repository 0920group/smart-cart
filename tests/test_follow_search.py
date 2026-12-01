"""遇障礙尋人（FOLLOW_SEARCH）：障礙事件、尋人模式（保留 gallery、逾時、release）、找回條件 a–d、
分段原地轉向（里程計累計、停留、360° 停止、rot_block 換方向、里程計逾時）。預設關閉；關閉時行為與加入之前相同
（另由回歸重播的 per_frame SHA 比對保證）。
"""
import math
from dataclasses import replace

import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.diagnostics import ReidReasonCode, TransitionReason
from follow.geometry import RobotPose
from follow.odometry import OdometryProvider
from follow.pipeline import FollowPipeline
from follow.search import BlockMonitor, SearchRotator, read_guard
from follow.state_machine import FollowStateMachine
from follow.types import State, StepInput

DT = 0.1


# --- helpers -------------------------------------------------------------------------
def bind(sm_or_pipe, frame, config, track_id=1, t=0.0, dist=2.0, **pk):
    for _ in range(config.bind_frames + 1):
        sm_or_pipe.step(StepInput(now=t, persons=[make_person(track_id=track_id, gesture=True, **pk)],
                                  depth={track_id: dist}, frame=frame))
        t += DT
    return t


def seen(t, frame, *, tid=1, dist=2.0, cx=640.0, armed=False, **kw):
    p = make_person(track_id=tid, cx=cx, **kw)
    return StepInput(now=t, persons=[p], depth={} if dist is None else {tid: dist}, frame=frame,
                     search_armed=armed)


def empty(t, frame, armed=False):
    return StepInput(now=t, persons=[], depth={}, frame=frame, search_armed=armed)


@pytest.fixture
def scfg(config):
    return replace(config, follow_search=True)


class FakeGuard:
    """模擬 /cmd_vel_guard/status：status dict 與年齡由測試控制。"""

    def __init__(self, action="stop", age=0.1, **extra):
        self.status = {"obstacle_guard_enabled": True, "scan_age_s": 0.1, "action": action,
                       "scale": 0.0 if action == "stop" else 1.0, **extra}
        self.age = age
        self.never = False

    def __call__(self):
        return None if self.never else (dict(self.status), self.age)


class FakeOdom(OdometryProvider):
    """yaw 依 pipeline 下的角速度積分（模擬底盤照做）；age 可設定。"""

    def __init__(self):
        self.yaw = 0.0
        self.age = 0.05
        self.follow = True

    def get_pose(self, now):
        return RobotPose(0.0, 0.0, self.yaw, now)

    def age_s(self, now=None):
        return self.age

    def apply(self, omega, dt=DT):
        if self.follow:
            self.yaw = math.atan2(math.sin(self.yaw + omega * dt), math.cos(self.yaw + omega * dt))


def make_pipe(cfg, guard, odom, scorer=None):
    return FollowPipeline(config=cfg, scorer=scorer or FakeScorer(scores={1: 0.95}), odometry=odom,
                          guard_status=guard)


def run(pipe, odom, inp):
    r = pipe.step(inp)
    odom.apply(r.command.angular_z)
    return r


# --- 預設值與設定 -----------------------------------------------------------------------
def test_defaults_are_off():
    c = Config()
    assert c.follow_search is False
    assert (c.search_block_s, c.search_timeout_s, c.search_step_deg, c.search_omega, c.search_dwell_s,
            c.search_max_deg) == (2.0, 60.0, 30.0, 0.4, 0.8, 360.0)
    assert (c.search_reacq_min_m, c.search_reacq_max_m, c.search_reacq_frames) == (0.6, 4.0, 3)


def test_env_and_validation(monkeypatch, config):
    monkeypatch.setenv("FOLLOW_SEARCH", "1")
    assert Config().follow_search
    with pytest.raises(ValueError):
        replace(config, search_omega=5.0)


def test_pipeline_without_flag_builds_nothing(config):
    pipe = FollowPipeline(config=config, guard_status=FakeGuard())
    assert pipe.search is None and pipe.search_monitor is None


# --- 護欄狀態判讀與障礙事件 --------------------------------------------------------------
def test_read_guard_variants(scfg):
    assert read_guard(FakeGuard("stop"), scfg).blocked
    assert not read_guard(FakeGuard("none"), scfg).blocked
    slow = FakeGuard("slow")
    slow.status["scale"] = 0.05             # 0.05 × 0.15 m/s < 0.02
    assert read_guard(slow, scfg).blocked
    slow.status["scale"] = 0.5
    assert not read_guard(slow, scfg).blocked
    assert not read_guard(FakeGuard("stop", age=1.5), scfg).valid          # 超過 1.0 s：未知
    g = FakeGuard("stop")
    g.status["obstacle_guard_enabled"] = False
    assert not read_guard(g, scfg).valid
    assert not read_guard(FakeGuard("scan_stale"), scfg).valid
    assert not read_guard(None, scfg).valid
    rb = FakeGuard("none", rot_block=True, rot_block_dir=-1)
    v = read_guard(rb, scfg)
    assert v.rot_blocked and v.rot_block_dir == -1
    sw = FakeGuard("none", omega_scale=0.0, limit_reason="turn")       # 現有 --swept-path 的轉向限制
    assert read_guard(sw, scfg).rot_blocked


def test_block_monitor_needs_block_s_and_fresh_status(scfg):
    m, g = BlockMonitor(scfg), FakeGuard("stop")
    assert not m.update(0.0, g)
    assert not m.update(1.9, g)
    assert m.update(2.0, g)                  # 持續 2.0 s 才算障礙事件
    g.status["action"] = "none"
    assert m.update(30.0, g)                 # 事件結束後 60 s 內仍 armed
    assert m.update(62.0, g)
    assert not m.update(62.1, g)
    g.age = 1.2                              # 狀態過期：一律不 armed
    m2 = BlockMonitor(scfg)
    g2 = FakeGuard("stop")
    for t in (0.0, 1.0, 2.5):
        m2.update(t, g2)
    assert m2.armed
    g2.age = 1.01
    assert not m2.update(2.6, g2)
    assert m.events == 1


# --- 狀態機：尋人模式 --------------------------------------------------------------------
def test_armed_lost_keeps_gallery_and_times_out_at_60s(scfg, frame):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(scfg, scorer=scorer)
    t = bind(sm, frame, scfg)
    out = sm.step(empty(t, frame, armed=True))
    assert out.state is State.LOST and sm.search_active
    assert any(e.startswith("SEARCH enter") for e in out.events)
    t += DT
    while t < 0.5 + bind.__defaults__[1] + 59.0:
        out = sm.step(empty(t, frame))
        t += DT
        if out.state is not State.LOST:
            break
    assert out.state is State.LOST and scorer.enrolled > 0 and sm.target_id == 1   # 10 s 後仍保留
    while out.state is State.LOST:
        out = sm.step(empty(t, frame))
        t += DT
    assert out.state is State.IDLE
    assert out.transition.reason is TransitionReason.SEARCH_TIMEOUT
    assert scorer.enrolled == 0 and not sm.search_active


def test_not_armed_keeps_original_10s_timeout(scfg, frame):
    sm = FollowStateMachine(scfg, scorer=FakeScorer(scores={1: 0.95}))
    t = bind(sm, frame, scfg)
    sm.step(empty(t, frame, armed=False))
    assert not sm.search_active
    t0 = t
    out = None
    while t < t0 + 10.05:
        t += DT
        out = sm.step(empty(t, frame))
    assert out.state is State.IDLE and out.transition.reason is TransitionReason.LOST_TIMEOUT


def test_armed_ignored_when_flag_off(config, frame):
    sm = FollowStateMachine(config, scorer=FakeScorer(scores={1: 0.95}))
    t = bind(sm, frame, config)
    sm.step(empty(t, frame, armed=True))
    assert not sm.search_active


def test_release_returns_to_idle_immediately(scfg, frame):
    scorer = FakeScorer(scores={1: 0.95})
    sm = FollowStateMachine(scfg, scorer=scorer)
    t = bind(sm, frame, scfg)
    sm.step(empty(t, frame, armed=True))
    assert sm.search_active
    assert sm.release(t + 0.05, "web release")
    out = sm.step(empty(t + 0.1, frame))
    assert out.state is State.IDLE and not sm.search_active and scorer.enrolled == 0
    assert out.transition.reason is TransitionReason.EXTERNAL_RELEASE


def _search_lost(scfg, frame, scores):
    scorer = FakeScorer(scores=scores)
    sm = FollowStateMachine(scfg, scorer=scorer)
    t = bind(sm, frame, scfg)
    sm.step(empty(t, frame, armed=True))
    assert sm.search_active
    return sm, t + DT


def _repeat(sm, make, t, n):
    out = None
    for _ in range(n):
        out = sm.step(make(t))
        t += DT
    return out, t


def test_search_reacquire_all_criteria_pass_after_three_frames(scfg, frame):
    sm, t = _search_lost(scfg, frame, {1: 0.9, 7: 0.9})
    out = sm.step(seen(t, frame, tid=7, dist=2.0))
    assert out.state is State.LOST                              # d：第 1 幀
    out = sm.step(seen(t + DT, frame, tid=7, dist=2.0))
    assert out.state is State.LOST                              # 第 2 幀
    out = sm.step(seen(t + 2 * DT, frame, tid=7, dist=2.0))
    assert out.state is State.FOLLOWING and out.target_id == 7  # 第 3 幀：a–d 成立
    assert sm.search_found_tick and not sm.search_active
    assert any(e.startswith("SEARCH reacquire track 7") for e in out.events)


@pytest.mark.parametrize("case", ["a_low_score", "c_too_close", "c_too_far", "c_no_depth"])
def test_search_reacquire_single_criterion_fails(scfg, frame, case):
    score = 0.79 if case == "a_low_score" else 0.9
    dist = {"a_low_score": 2.0, "c_too_close": 0.5, "c_too_far": 4.5, "c_no_depth": None}[case]
    sm, t = _search_lost(scfg, frame, {1: 0.9, 7: score})
    out, t = _repeat(sm, lambda tt: seen(tt, frame, tid=7, dist=dist), t, 6)
    assert out.state is State.LOST and sm.search_active
    if case != "a_low_score":
        assert out.reid.reason is ReidReasonCode.SEARCH_CRITERIA
        assert any("dist=fail" in e for e in out.events)


def test_search_reacquire_rejects_close_two_candidates(scfg, frame):
    """b：兩人相似度接近（0.86／0.83，差 0.03 < 0.05）——REACQUIRE_AMBIGUITY 全域旗標關閉也拒絕。"""
    assert scfg.reacquire_ambiguity is False
    sm, t = _search_lost(scfg, frame, {1: 0.9, 7: 0.86, 8: 0.83})

    def two(tt):
        return StepInput(now=tt, persons=[make_person(track_id=7, cx=400.0), make_person(track_id=8, cx=900.0)],
                         depth={7: 2.0, 8: 2.2}, frame=frame)
    out, t = _repeat(sm, two, t, 6)
    assert out.state is State.LOST
    assert any("margin=fail" in e for e in out.events)
    # 差距夠大就找回
    sm.scorer.scores[8] = 0.70
    out, t = _repeat(sm, two, t, 1)
    assert out.state is State.FOLLOWING and out.target_id == 7


def test_search_reacquire_skips_physics_suspicious(scfg, frame):
    sm, t = _search_lost(scfg, frame, {1: 0.9, 7: 0.95})
    out, t = _repeat(sm, lambda tt: seen(tt, frame, tid=7, dist=2.0), t, 2)
    # 第 3 幀深度跳 3 m：物理檢查判可疑，不計分
    out = sm.step(seen(t, frame, tid=7, dist=5.0))
    assert out.state is State.LOST


# --- pipeline：分段原地轉向 ---------------------------------------------------------------
def _pipe_in_search(scfg, frame, *, guard=None, last_cx=640.0):
    guard = guard or FakeGuard("stop")
    odom = FakeOdom()
    pipe = make_pipe(scfg, guard, odom)
    t = bind(pipe, frame, scfg)
    # 跟隨中被擋 2 s 以上（人在 2 m，方位由 cx 決定）
    for _ in range(25):
        run(pipe, odom, seen(t, frame, cx=last_cx))
        t += DT
    assert pipe.search_monitor.armed
    r = run(pipe, odom, empty(t, frame))       # 人消失 → LOST → 尋人
    assert r.state is State.LOST and pipe.state_machine.search_active
    return pipe, odom, guard, t + DT, r


def test_rotation_steps_dwells_and_stops_at_360(scfg, frame):
    pipe, odom, guard, t, r = _pipe_in_search(scfg, frame, last_cx=400.0)   # 人在左邊 → 先往 +（左）
    assert pipe.search.direction == 1
    phases, omegas, turned = [], [], []
    for _ in range(350):                         # 35 s：轉滿 360°（約 25 s）之後、60 s 逾時之前
        r = run(pipe, odom, empty(t, frame))
        phases.append(pipe.search.phase)
        omegas.append(r.command.angular_z)
        turned.append(pipe.search.turned_rad)
        t += DT
    assert all(abs(w) < 1e-9 for w in [r.command.linear_x])
    assert max(omegas) <= scfg.search_omega + 1e-9 and min(omegas) >= 0.0          # 只往左轉、不超過 0.4
    assert "dwell" in phases and phases[-1] == "exhausted"
    # 每段 30°：第一次進 dwell 時累計角度約 30°（里程計累計，不是時間估算）
    first_dwell = phases.index("dwell")
    assert math.degrees(turned[first_dwell]) == pytest.approx(30.0, abs=3.0)
    # dwell 持續 0.8 s（8 拍左右）且這段 ω 指令為 0
    n_dwell = 0
    for p in phases[first_dwell:]:
        if p != "dwell":
            break
        n_dwell += 1
    assert 7 <= n_dwell <= 10
    assert math.degrees(turned[-1]) == pytest.approx(360.0, abs=5.0)
    assert r.state is State.LOST and pipe.state_machine.target_id == 1      # exhausted 仍保留綁定
    assert omegas[-1] == 0.0


def test_rotation_uses_odometry_not_time(scfg, frame):
    """底盤沒有照做（里程計 yaw 不動）：不會因為時間到就當作轉完；stall 2 s 換方向，兩邊都不動 → exhausted。"""
    pipe, odom, guard, t, r = _pipe_in_search(scfg, frame)
    odom.follow = False
    phases = []
    for _ in range(80):
        run(pipe, odom, empty(t, frame))
        phases.append(pipe.search.phase)
        t += DT
    assert "dwell" not in phases
    # 進 LOST 那一拍底盤還照做過一次（< 2°），之後里程計不動就不再累計
    assert phases[-1] == "exhausted" and pipe.search.turned_rad < math.radians(2.0)


def test_rot_block_switches_direction_then_exhausts(scfg, frame):
    pipe, odom, guard, t, r = _pipe_in_search(scfg, frame, last_cx=400.0)
    for _ in range(3):
        r = run(pipe, odom, empty(t, frame))
        t += DT
    assert r.command.angular_z > 0
    guard.status.update(rot_block=True, rot_block_dir=1)          # 左轉被擋
    r = run(pipe, odom, empty(t, frame))
    t += DT
    assert pipe.search.direction == -1
    guard.status.update(rot_block=False, rot_block_dir=None)
    for _ in range(5):
        r = run(pipe, odom, empty(t, frame))
        t += DT
    assert r.command.angular_z < 0                                  # 改往右
    guard.status.update(rot_block=True, rot_block_dir=-1)         # 右轉也被擋
    r = run(pipe, odom, empty(t, frame))
    assert pipe.search.phase == "exhausted" and r.command.angular_z == 0.0
    assert any("both directions blocked" in e for e in r.events)


def test_odom_timeout_stops_rotation(scfg, frame):
    pipe, odom, guard, t, r = _pipe_in_search(scfg, frame)
    for _ in range(3):
        r = run(pipe, odom, empty(t, frame))
        t += DT
    assert r.command.angular_z != 0.0
    odom.age = 0.8
    r = run(pipe, odom, empty(t, frame))
    assert r.command.angular_z == 0.0 and pipe.search.phase == "hold"


def test_guard_stale_never_rotates_or_triggers(scfg, frame):
    pipe, odom, guard, t, r = _pipe_in_search(scfg, frame)
    guard.age = 1.5
    r = run(pipe, odom, empty(t, frame))
    assert r.command.angular_z == 0.0 and pipe.search.phase == "hold"
    # 狀態過期時進 LOST：不觸發尋人
    guard2 = FakeGuard("stop")
    odom2 = FakeOdom()
    pipe2 = make_pipe(scfg, guard2, odom2)
    t2 = bind(pipe2, frame, scfg)
    for _ in range(25):
        run(pipe2, odom2, seen(t2, frame))
        t2 += DT
    guard2.age = 1.2
    r2 = run(pipe2, odom2, empty(t2, frame))
    assert r2.state is State.LOST and not pipe2.state_machine.search_active


def test_target_visible_in_lost_does_not_rotate(scfg, frame):
    """目標仍看得到（例如核對失敗進 LOST）：保留身分、不轉向尋人。"""
    guard, odom = FakeGuard("stop"), FakeOdom()
    scorer = FakeScorer(scores={1: 0.95})
    pipe = make_pipe(scfg, guard, odom, scorer)
    t = bind(pipe, frame, scfg)
    for _ in range(25):
        run(pipe, odom, seen(t, frame))
        t += DT
    scorer.scores[1] = 0.60                         # 週期核對失敗
    r = None
    for _ in range(30):
        r = run(pipe, odom, seen(t, frame))
        t += DT
        if r.state is State.LOST:
            break
    assert r.state is State.LOST and pipe.state_machine.search_active
    for _ in range(20):
        r = run(pipe, odom, seen(t, frame))
        t += DT
        assert r.command.angular_z == 0.0 and r.command.linear_x == 0.0
    assert pipe.search.phase == "hold"


def test_found_stops_rotation_and_resumes_following(scfg, frame):
    pipe, odom, guard, t, r = _pipe_in_search(scfg, frame)
    for _ in range(5):
        r = run(pipe, odom, empty(t, frame))
        t += DT
    assert r.command.angular_z != 0.0
    phases = []
    for _ in range(4):
        r = run(pipe, odom, seen(t, frame, dist=1.8))
        phases.append(pipe.search.phase)
        t += DT
        if r.state is State.FOLLOWING:
            break
    assert r.state is State.FOLLOWING and phases[-1] == "found"
    row = pipe.search_row(t)
    assert row["search_phase"] == "found"
    r = run(pipe, odom, seen(t, frame, dist=1.8))
    assert pipe.search.phase == "none"


def test_search_row_and_snapshot_fields(scfg, frame):
    from follow.search import SEARCH_FIELDS
    pipe, odom, guard, t, r = _pipe_in_search(scfg, frame)
    row = pipe.search_row(t)
    assert set(row) == set(SEARCH_FIELDS)
    assert row["search_armed"] == 1 and row["guard_blocked"] == 1
    snap = pipe.search_snapshot()
    assert snap["active"] is True and snap["remaining_s"] is not None


def test_rotator_unit_direction_from_bearing(scfg):
    r = SearchRotator(scfg)
    r.start(0.0, -0.3)
    assert r.direction == -1 and r.phase == "hold"
    r.start(0.0, None)
    assert r.direction == 1


def test_block_needs_runner_requesting_forward(scfg):
    """車不想前進（LOST／IDLE／WAITING，或人站在保險桿前）時護欄回報 stop，不算障礙事件。"""
    m, g = BlockMonitor(scfg), FakeGuard("stop")
    for k in range(40):
        m.update(k * DT, g, wants_forward=False)
    assert not m.armed and m.events == 0
    for k in range(40, 70):
        m.update(k * DT, g, wants_forward=True)
    assert m.armed and m.events == 1


def test_pipeline_waiting_close_target_does_not_arm(scfg, frame):
    """人在 0.7 m（WAITING，線速度 0）而護欄 stop：不 armed，之後跟丟照原本 10 s 回 IDLE。"""
    guard, odom = FakeGuard("stop"), FakeOdom()
    pipe = make_pipe(scfg, guard, odom)
    t = bind(pipe, frame, scfg, dist=0.7)
    for _ in range(40):
        r = run(pipe, odom, seen(t, frame, dist=0.7))
        t += DT
    assert r.state is State.WAITING and r.command.linear_x == 0.0
    assert not pipe.search_monitor.armed
    r = run(pipe, odom, empty(t, frame))
    assert r.state is State.LOST and not pipe.state_machine.search_active
