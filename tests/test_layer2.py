"""第二層（FOLLOW_AVOID_BLIND）與先置中再判斷（SEARCH_CENTER）。假資料，不碰 ROS。"""
import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from follow import swept_geom as sg
from follow.blind import BLIND_FIELDS, BlindAvoid, PersonTrack
from follow.config import Config
from follow.diagnostics import ReidDecision, TransitionReason
from follow.geometry import RobotPose
from follow.local_planner import PlannerParams, plan
from follow.pipeline import FollowPipeline
from follow.search import SearchRotator
from follow.search_center import CENTER_FIELDS, SearchCenter
from follow.types import State, StepInput

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("avoid_closedloop_sim_l2", REPO / "tools/analysis/avoid_closedloop_sim.py")
SIM = importlib.util.module_from_spec(_spec)
sys.modules["avoid_closedloop_sim_l2"] = SIM
_spec.loader.exec_module(SIM)

CAM = dict(camera_yaw_deg=5.5, camera_lateral_m=-0.11, camera_forward_m=-0.025)
GEOM = sg.Footprint()


def scan(boxes, pose=(0.0, 0.0, 0.0), circles=()):
    segs = np.vstack([SIM.rect_segments(*b) for b in boxes]) if boxes else np.zeros((0, 2, 2))
    return SIM.raycast(pose, segs, circles)


def pts_of(ranges):
    return sg.scan_to_points(ranges, SIM.ANGLE_MIN, SIM.ANGLE_INC, 0.0, 100.0, GEOM)


class Scorer:
    def __init__(self):
        self.scores = {}
        self.resets = 0

    @property
    def sample_count(self):
        return 10

    def reset(self):
        self.resets += 1

    def enroll(self, frame, person, *, source="auto"):
        return True

    def score(self, frame, person):
        return self.scores.get(person.track_id)


class Odom:
    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)

    def get_pose(self, now):
        return RobotPose(*self.pose, now)

    def age_s(self):
        return 0.0


GUARD_OK = ({"obstacle_guard_enabled": True, "scan_age_s": 0.05, "action": "none", "scale": 1.0,
             "rot_block": False, "omega_scale": 1.0, "limit_reason": None}, 0.05)


def make_pipe(boxes, **cfg_kw):
    cfg = Config(follow_avoid=True, follow_avoid_blind=True, search_center=True, follow_search=True,
                 verify_interval_s=1e6, target_dist_m=1.2, max_linear_ms=0.15, max_angular_rads=1.0, **CAM)
    cfg = replace(cfg, **cfg_kw)
    scorer, odo = Scorer(), Odom()
    rng = {"r": scan(boxes)}
    pipe = FollowPipeline(config=cfg, scorer=scorer, odometry=odo, guard_status=lambda: GUARD_OK,
                          avoid_scan_provider=lambda: (SIM.ANGLE_MIN, SIM.ANGLE_INC, rng["r"], 0.0, 100.0, 0.05))
    sm = pipe.state_machine
    sm.state, sm.target_id, sm._last_verify_t = State.FOLLOWING, 1, 0.0
    return pipe, scorer, odo, rng


def inp(now, people, cfg):
    """people: [(track_id, 車體座標 x, y)]，全部當作看得到。"""
    persons, depth, bearings = [], {}, {}
    for tid, x, y in people:
        cx, cy = x - cfg.camera_forward_m, y - cfg.camera_lateral_m
        cam_b = math.atan2(cy, cx) - math.radians(cfg.camera_yaw_deg)
        persons.append(SIM._sim_person(tid, cam_b, math.hypot(cx, cy)))
        depth[tid], bearings[tid] = math.hypot(x, y), math.atan2(y, x)
    return StepInput(now=now, persons=persons, depth=depth, frame=np.zeros((2, 2, 3), np.uint8), bearings=bearings)


BOX_1M = [(1.0, 1.3, -0.2, 0.2)]       # 正中、1.0 m：視野內 no_admissible（test_box_center_at_1m_now_no_admissible）


def start_blind(target=(3.0, 0.0)):
    pipe, scorer, odo, rng = make_pipe(BOX_1M)
    scorer.scores[1] = 0.86
    t = 0.0
    for _ in range(12):                 # 先跟幾拍，讓人的軌跡有點
        r = pipe.step(inp(t, [(1, *target)], pipe.config))
        t += 1 / 15
        if pipe.blind.active:
            break
    return pipe, scorer, odo, rng, r, t


# --- 旗標關 -----------------------------------------------------------------------------------------

def test_flags_default_off_and_nothing_built():
    c = Config()
    assert c.follow_avoid_blind is False and c.search_center is False
    pipe = FollowPipeline(config=Config(follow_avoid=True))
    assert pipe.blind is None and pipe.center is None and pipe.person_track is None
    assert PlannerParams.from_config(Config(follow_avoid=True)).side_inside_ok is False


def test_blind_needs_follow_avoid():
    pipe = FollowPipeline(config=Config(follow_avoid_blind=True))
    assert pipe.blind is None


# --- 盲繞觸發與上限 -------------------------------------------------------------------------------------

def test_blind_triggers_when_fov_blocks_but_nofov_has_arcs():
    pts = pts_of(scan(BOX_1M))
    p = PlannerParams(**CAM)
    assert plan(pts, (3.0, 0.0), 0.15, 0.0, p).reason == "no_admissible"
    assert plan(pts, (3.0, 0.0), 0.15, 0.0, p, use_fov=False).n_admissible > 0
    pipe, scorer, _, _, r, t = start_blind()
    assert pipe.blind.active and any(e.startswith("BLIND start") for e in r.events)
    r2 = pipe.step(inp(t, [(1, 3.0, 0.0)], pipe.config))
    assert r2.state is State.LOST
    assert r2.diagnostics.transition.reason is TransitionReason.BLIND_AVOID
    sm = pipe.state_machine
    assert sm.search_active and sm.target_id == 1 and scorer.resets == 0      # 綁定與 gallery 保留


def test_blind_not_triggered_in_dead_end():
    walls = [(-0.4, 0.9, 0.30, 0.40), (-0.4, 0.9, -0.40, -0.30), (0.9, 1.0, -0.40, 0.40)]
    pipe, scorer, _, _ = make_pipe(walls)
    scorer.scores[1] = 0.86
    for k in range(10):
        r = pipe.step(inp(k / 15, [(1, 3.0, 0.0)], pipe.config))
    assert not pipe.blind.active and r.state is State.FOLLOWING
    assert pipe.avoid_decision.reason == "no_admissible"


def _blind(points_box=BOX_1M):
    cfg = Config(follow_avoid=True, follow_avoid_blind=True, **CAM)
    b = BlindAvoid(cfg, PlannerParams.from_config(cfg))
    b.start(0.0, RobotPose(0, 0, 0, 0.0), (3.0, 0.0), None, [], 0.15, "test")
    return cfg, b, pts_of(scan(points_box))


def test_blind_time_limit_then_turn_back():
    cfg, b, pts = _blind()
    ev = []
    assert b.step(1.0, RobotPose(0, 0, 0, 1.0), pts, False, ev) is not None and b.phase == "drive"
    b.step(cfg.avoid_blind_max_s + 0.01, RobotPose(0, 0, 0, 3.01), pts, False, ev)
    assert b.phase in ("turn_back", "dwell") and any("time" in e for e in ev)


def test_blind_turn_limit_then_turn_back():
    cfg, b, pts = _blind()
    ev = []
    b.step(0.5, RobotPose(0, 0, math.radians(61), 0.5), pts, False, ev)
    assert b.phase in ("turn_back", "dwell") and any("turn 60" in e for e in ev)


def test_turn_back_centers_dwell_then_hands_over():
    cfg, b, pts = _blind()
    ev = []
    b.step(0.1, RobotPose(0, 0, math.radians(61), 0.1), pts, False, ev)
    assert b.phase == "turn_back"
    v, w = b.step(0.2, RobotPose(0, 0, math.radians(61), 0.2), pts, False, ev)
    assert v == 0.0 and w < 0.0                                     # 往人那邊（右）轉回
    # 車頭朝人（yaw 0）：相機方位 = atan(0.11/3.025) − 5.5° ≈ −3.4°，在 ±8° 內
    assert b.step(0.3, RobotPose(0, 0, 0, 0.3), pts, False, ev) == (0.0, 0.0)
    assert b.phase == "dwell"
    assert b.step(0.3 + cfg.avoid_blind_dwell_s + 0.01, RobotPose(0, 0, 0, 1.4), pts, False, ev) is None
    assert not b.active and any("not reacquired" in e for e in ev)


def test_blind_no_arc_stops():
    cfg, b, _ = _blind()
    wall = pts_of(scan([(0.30, 0.40, -1.0, 1.0)]))                 # 正前方 0.2 m 一整面牆、兩側也近
    out = b.step(0.1, RobotPose(0, 0, 0, 0.1), wall, False, [])
    assert out == (0.0, 0.0)


def test_person_track_velocity_capped_and_static():
    tr = PersonTrack(5.0)
    assert tr.velocity(0.0) is None
    for k in range(16):
        tr.add(k / 15, 3.0 * k / 15, 0.0)                           # 3 m/s
    vx, vy = tr.velocity(1.0, 1.0, 1.0)
    assert math.hypot(vx, vy) == pytest.approx(1.0)
    tr2 = PersonTrack(5.0)
    tr2.add(0.0, 1.0, 0.0)
    tr2.add(0.1, 1.0, 0.0)
    assert tr2.velocity(0.1) is None                                # 不可靠 → 當作靜止


# --- 盲繞期間：不回待機、找回條件不變、找回後恢復、找不到交給尋人 ---------------------------------------------

def test_blind_reacquire_resumes_following():
    pipe, scorer, odo, rng, r, t = start_blind()
    cfg = pipe.config
    pipe.step(inp(t, [], cfg))                                      # 人離開畫面一拍 → 允許找回
    t += 1 / 15
    rng["r"] = scan([])                                             # 已繞過：前方淨空（否則找回後會立刻再觸發一次盲繞）
    for _ in range(3):
        r = pipe.step(inp(t, [(1, 2.5, 0.0)], cfg))
        t += 1 / 15
    assert r.state is State.FOLLOWING and pipe.state_machine.target_id == 1
    assert not pipe.blind.active and pipe.blind_log[-1][2] == "reacquired"


def test_blind_drive_holds_reacquire_until_target_left_view():
    pipe, scorer, odo, rng, r, t = start_blind()
    for _ in range(4):                                              # 人一直在畫面裡、分數 0.86：drive 中不找回
        r = pipe.step(inp(t, [(1, 3.0, 0.0)], pipe.config))
        t += 1 / 15
    assert r.state is State.LOST and pipe.blind.phase == "drive"


def test_blind_no_lost_timeout_and_gallery_kept():
    pipe, scorer, odo, rng, r, t = start_blind()
    cfg = pipe.config
    end = t + cfg.lost_timeout_s + 2.0
    while t < end:
        r = pipe.step(inp(t, [], cfg))
        t += 1 / 15
    assert r.state is State.LOST and pipe.state_machine.target_id == 1 and scorer.resets == 0


def test_blind_not_found_hands_to_existing_search():
    pipe, scorer, odo, rng, r, t = start_blind()
    cfg = pipe.config
    rng["r"] = scan([])                                             # 箱子不見了：drive 立刻判已繞過 → 轉回 → 停 → 結束
    for _ in range(int(15 * 6)):
        r = pipe.step(inp(t, [], cfg))
        t += 1 / 15
        if not pipe.blind.active:
            break
    assert not pipe.blind.active and pipe.blind_log[-1][2] == "not found"
    r = pipe.step(inp(t, [], cfg))
    assert pipe.search.active and r.state is State.LOST


@pytest.mark.parametrize("case", ["low_score", "two_frames", "ambiguous", "too_far"])
def test_reacquire_criteria_unchanged_during_blind(case):
    pipe, scorer, odo, rng, r, t = start_blind()
    cfg = pipe.config
    pipe.step(inp(t, [], cfg))
    t += 1 / 15
    people = [(1, 2.5, 0.0)]
    n = 6
    if case == "low_score":
        scorer.scores[1] = 0.799
    elif case == "two_frames":
        n = 2
    elif case == "ambiguous":
        scorer.scores[2] = 0.83
        people.append((2, 2.5, 0.6))
    elif case == "too_far":
        people = [(1, 4.1, 0.0)]
    for _ in range(n):
        r = pipe.step(inp(t, people, cfg))
        t += 1 / 15
    assert r.state is State.LOST
    assert cfg.reid_reacquire_th == 0.80 and cfg.reacquire_ambiguity_margin == 0.05
    assert cfg.search_reacq_min_m == 0.6 and cfg.search_reacq_max_m == 4.0 and cfg.search_reacq_frames == 3


# --- 人剛走過的路徑 ------------------------------------------------------------------------------------

def test_trail_reward_picks_side_person_took():
    p = PlannerParams()                                             # 相機在中線：左右對稱
    pts = pts_of(scan(BOX_1M))
    left = [(1.0 + 0.1 * k, 0.55) for k in range(6)]
    right = [(x, -y) for x, y in left]
    dl = plan(pts, (3.0, 0.0), 0.15, 0.0, p, use_fov=False, trail=left, w_trail=0.5)
    dr = plan(pts, (3.0, 0.0), 0.15, 0.0, p, use_fov=False, trail=right, w_trail=0.5)
    assert dl.side == 1 and dr.side == -1


def test_plan_defaults_unchanged_by_new_args():
    pts = pts_of(scan([(1.2, 1.5, -0.2, 0.2)]))
    p = PlannerParams(**CAM)
    assert plan(pts, (3.0, 0.0), 0.15, 0.0, p) == plan(pts, (3.0, 0.0), 0.15, 0.0, p, use_fov=True, trail=None,
                                                       w_trail=0.0, end_bonus=None)


def test_side_inside_relaxation_only_with_blind():
    pts = pts_of(scan([(-0.3, 0.09, 0.26, 0.40), (1.5, 1.8, -0.3, 0.6)]))   # 左側 0.10 m 在外圈內
    off = plan(pts, (3.0, -0.3), 0.15, 0.0, PlannerParams(**CAM))
    on = plan(pts, (3.0, -0.3), 0.15, 0.0, PlannerParams(side_inside_ok=True, **CAM))
    assert off.reason == "no_admissible" or off.n_admissible <= on.n_admissible
    assert on.reason == "avoid" and on.v > 0.0
    lin, ang, reason = sg.guard_motion(pts, GEOM, sg.GuardParams(), on.v, on.w)
    assert reason in (None, "side") and lin > 0.0                   # 護欄最多只減速，不會停


# --- 先置中再判斷 --------------------------------------------------------------------------------------

def _center(**kw):
    return SearchCenter(replace(Config(search_center=True), **kw))


def test_center_stops_and_turns_toward_candidate():
    c, ev = _center(), []
    w = c.step(0.0, {7: (0.70, math.radians(25))}, ev)
    assert c.phase == "center" and w > 0.0                          # 人在左邊 → 左轉
    w = c.step(0.1, {7: (0.70, math.radians(-25))}, ev)
    assert w < 0.0


def test_center_ignores_low_score():
    c = _center()
    assert c.step(0.0, {7: (0.59, 0.3)}, []) is None and c.phase == "none"


def test_center_dwell_then_skip_and_resume():
    c, ev = _center(), []
    c.step(0.0, {7: (0.70, math.radians(5))}, ev)
    assert c.phase == "dwell"
    assert c.step(1.0, {7: (0.75, 0.0)}, ev) == 0.0
    assert c.step(1.6, {7: (0.75, 0.0)}, ev) is None                # dwell 1.5 s 到 → 記為已檢查、恢復轉動
    assert c.checked == 1 and c.phase == "none"
    assert c.step(3.0, {7: (0.75, 0.0)}, ev) is None                # 5 s 內不再置中同一個 track
    assert c.step(6.7, {7: (0.75, 0.0)}, ev) == 0.0                 # 過了 skip 時間又可以


def test_center_picks_highest_unchecked_and_skips_checked():
    c, ev = _center(), []
    c.skip[7] = 10.0
    c.step(0.0, {7: (0.78, 0.2), 8: (0.65, -0.2)}, ev)
    assert c.track == 8


def test_center_lost_from_view():
    c, ev = _center(), []
    c.step(0.0, {7: (0.70, 0.3)}, ev)
    assert c.step(0.3, {}, ev) == 0.0
    assert c.step(0.7, {}, ev) is None and c.skip.get(7)


def test_rotator_pause_does_not_count_turn():
    cfg = Config(follow_search=True)
    r = SearchRotator(cfg)
    r.start(0.0, 0.3)
    from follow.search import GuardView
    g = GuardView(True, False, False, None, "ok")
    r.step(0.0, target_visible=False, guard=g, yaw=0.0, odom_age_s=0.0, events=[])
    r.step(0.1, target_visible=False, guard=g, yaw=0.04, odom_age_s=0.0, events=[])
    before = r.turned_rad
    r.pause()
    r.resume(0.2)
    r.step(0.3, target_visible=False, guard=g, yaw=0.9, odom_age_s=0.0, events=[])   # 置中期間轉的 0.86 rad 不算
    assert r.turned_rad == pytest.approx(before)


def _search_pipe(center: bool):
    pipe, scorer, odo, rng = make_pipe([], search_center=center, follow_avoid_blind=False, follow_avoid=False)
    sm = pipe.state_machine
    sm.state, sm._search_active, sm._search_since, sm._lost_since = State.LOST, True, 0.0, 0.0
    return pipe, scorer


@pytest.mark.parametrize("score", [0.70, 0.79, 0.799])
def test_center_never_lowers_threshold(score):
    """同一串輸入：開不開置中，狀態機每一拍的找回決策都一樣，分數 < 0.80 一律不找回。"""
    decisions = {}
    for center in (False, True):
        pipe, scorer = _search_pipe(center)
        scorer.scores[1] = score
        seq = []
        for k in range(40):
            r = pipe.step(inp(k / 15, [(1, 2.0, 0.3 + 0.01 * k)], pipe.config))
            reid = r.diagnostics.reid
            seq.append((r.state.value, None if reid is None else reid.decision))
        decisions[center] = seq
        assert all(st == "LOST" for st, _ in seq)
        assert ReidDecision.ACCEPTED not in [d for _, d in seq]
    assert decisions[False] == decisions[True]


def test_center_accepts_at_same_threshold_as_without():
    for center in (False, True):
        pipe, scorer = _search_pipe(center)
        scorer.scores[1] = 0.80
        for k in range(4):
            r = pipe.step(inp(k / 15, [(1, 2.0, 0.0)], pipe.config))
        assert r.state is State.FOLLOWING


def test_center_module_does_not_touch_thresholds():
    src = (REPO / "follow/search_center.py").read_text()
    code = src.split('"""', 2)[2]                                   # 去掉模組說明，只看程式
    for name in ("reid_reacquire_th", "reacquire_ambiguity_margin", "search_reacq_min_m", "search_reacq_max_m",
                 "search_reacq_frames", "state_machine", "scorer"):
        assert name not in code


def test_row_fields():
    pipe, *_ = start_blind()
    assert set(pipe.blind_row()) == set(BLIND_FIELDS)
    assert set(_center().row()) == set(CENTER_FIELDS)
