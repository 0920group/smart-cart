"""綁定手勢規則：r3（預設）與 r0（舊規則）。

r3 的定義與 analysis_g13/_scratch/eval_rules.py 的 R2/R3 相同：
R2 = 任一側手腕高過鼻子（鼻子信心不足時改用信心足夠的兩眼中較高者），且同一隻手
的手肘高過同側肩膀，所有點信心 >= bind_keypoint_conf；R3 = R2 從第一個成立的
tick 起算，連續成立滿 bind_hold_s 秒。任何一個 tick 不成立或 track 不在畫面就
重新計時。手勢只在 IDLE 讀取。
"""
from dataclasses import replace

import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.state_machine import (
    FollowStateMachine,
    wrist_above_nose_elbow_up,
    wrist_above_shoulder,
)
from follow.types import Person, State, StepInput


def r3_person(track_id=1, cx=640.0, cy=360.0, w=180.0, h=420.0, side="L",
              elbow_up=True, nose_conf=0.9, eye_conf=0.9, conf=0.9):
    """手舉直過頭的姿勢；只有 side 那隻手舉起。"""
    top = cy - h / 2
    kp = np.zeros((17, 3), dtype=np.float32)
    nose_y = top + h * 0.08
    shoulder_y = top + h * 0.22
    kp[0] = (cx, nose_y, nose_conf)
    kp[1] = (cx - 10, nose_y - 8, eye_conf)
    kp[2] = (cx + 10, nose_y - 8, eye_conf)
    kp[5] = (cx - w * 0.3, shoulder_y, conf)
    kp[6] = (cx + w * 0.3, shoulder_y, conf)
    # 放下的那隻手
    kp[7] = (cx - w * 0.35, shoulder_y + h * 0.18, conf)
    kp[8] = (cx + w * 0.35, shoulder_y + h * 0.18, conf)
    kp[9] = (cx - w * 0.4, shoulder_y + h * 0.35, conf)
    kp[10] = (cx + w * 0.4, shoulder_y + h * 0.35, conf)
    s = -1 if side == "L" else 1
    el, wr = (7, 9) if side == "L" else (8, 10)
    elbow_y = shoulder_y - h * 0.08 if elbow_up else shoulder_y + h * 0.05
    kp[el] = (cx + s * w * 0.4, elbow_y, conf)
    kp[wr] = (cx + s * w * 0.35, top - h * 0.02, conf)
    kp[11] = (cx - w * 0.25, top + h * 0.55, conf)
    kp[12] = (cx + w * 0.25, top + h * 0.55, conf)
    bbox = (cx - w / 2, top, cx + w / 2, cy + h / 2)
    return Person(track_id=track_id, bbox=bbox, conf=0.9, keypoints=kp)


@pytest.fixture
def r3_config():
    # 這個檔案只驗證綁定手勢本身，綁定後直接進 FOLLOWING；建檔期見 test_enroll_phase.py。
    return Config(enroll_phase=False)


@pytest.fixture
def frame(r3_config):
    return np.zeros((r3_config.frame_height, r3_config.frame_width, 3), dtype=np.uint8)


def step(sm, t, persons, frame, depth=None):
    if depth is None:
        depth = {p.track_id: 2.0 for p in persons}
    return sm.step(StepInput(now=t, persons=persons, depth=depth, frame=frame))


# --- 預設值 ------------------------------------------------------------------
def test_default_rule_is_r3():
    c = Config()
    assert c.bind_rule == "r3"
    assert c.bind_hold_s == 1.0
    # r0 用的參數保留
    assert c.bind_frames == 8
    assert c.bind_keypoint_conf == 0.5


def test_unknown_rule_is_rejected():
    with pytest.raises(ValueError):
        Config(bind_rule="r1")
    with pytest.raises(ValueError):
        Config(bind_hold_s=0.0)


def test_env_selects_rule(monkeypatch):
    monkeypatch.setenv("BIND_RULE", "R0")
    monkeypatch.setenv("BIND_HOLD_S", "1.5")
    c = Config()
    assert c.bind_rule == "r0"
    assert c.bind_hold_s == 1.5


# --- R2 判定 -----------------------------------------------------------------
@pytest.mark.parametrize("side", ["L", "R"])
def test_r2_accepts_either_arm_raised_straight(side):
    assert wrist_above_nose_elbow_up(r3_person(side=side), 0.5)


def test_r2_rejects_wrist_above_nose_with_elbow_below_shoulder():
    """手機舉到臉前／貼耳：手腕可以很高，但手肘在肩膀下面。"""
    p = r3_person(elbow_up=False)
    assert not wrist_above_nose_elbow_up(p, 0.5)


def test_r2_rejects_old_r0_pose():
    """R0 的姿勢（手腕只過肩、沒過鼻）在 R2 不成立。"""
    p = make_person(gesture=True)
    p.keypoints[0] = (640.0, 150.0 - 60.0, 0.9)   # 鼻子遠高於手腕
    assert wrist_above_shoulder(p, 0.5)
    assert not wrist_above_nose_elbow_up(p, 0.5)


def test_r2_falls_back_to_eyes_when_nose_unsure():
    p = r3_person(nose_conf=0.1)
    assert wrist_above_nose_elbow_up(p, 0.5)
    # 眼睛在手腕上方時，改用眼睛就不成立
    kp = p.keypoints
    kp[1][1] = kp[9][1] - 5
    assert not wrist_above_nose_elbow_up(p, 0.5)


def test_r2_fails_without_any_confident_head_point():
    p = r3_person(nose_conf=0.1, eye_conf=0.1)
    assert not wrist_above_nose_elbow_up(p, 0.5)


@pytest.mark.parametrize("idx", [9, 7, 5])   # 左手腕、左手肘、左肩
def test_r2_requires_confident_arm_keypoints(idx):
    p = r3_person(side="L")
    p.keypoints[idx][2] = 0.49
    assert not wrist_above_nose_elbow_up(p, 0.5)


def test_r2_threshold_is_inclusive():
    p = r3_person(side="L", conf=0.5, nose_conf=0.5)
    assert wrist_above_nose_elbow_up(p, 0.5)


def test_r2_without_keypoints_is_false():
    assert not wrist_above_nose_elbow_up(
        Person(track_id=1, bbox=(0, 0, 10, 10), conf=0.9, keypoints=None), 0.5)


# --- R3 計時 -----------------------------------------------------------------
def test_binds_exactly_when_hold_is_reached(r3_config, frame):
    sm = FollowStateMachine(r3_config, scorer=FakeScorer())
    for t in (0.0, 0.3, 0.6, 0.9, 0.99):
        out = step(sm, t, [r3_person()], frame)
        assert out.state is State.IDLE, f"bound at t={t}, before bind_hold_s"
    out = step(sm, 1.0, [r3_person()], frame)
    assert out.state is State.FOLLOWING
    assert out.target_id == 1


def test_hold_is_measured_in_time_not_ticks(r3_config, frame):
    """幀率低時，少數幾個 tick 只要時間夠長也會觸發。"""
    sm = FollowStateMachine(r3_config, scorer=FakeScorer())
    assert step(sm, 10.0, [r3_person()], frame).state is State.IDLE
    assert step(sm, 11.0, [r3_person()], frame).state is State.FOLLOWING


def test_one_broken_tick_restarts_the_hold(r3_config, frame):
    sm = FollowStateMachine(r3_config, scorer=FakeScorer())
    step(sm, 0.0, [r3_person()], frame)
    step(sm, 0.5, [r3_person()], frame)
    step(sm, 0.6, [r3_person(elbow_up=False)], frame)          # 中斷一個 tick
    assert step(sm, 1.2, [r3_person()], frame).state is State.IDLE
    assert step(sm, 2.1, [r3_person()], frame).state is State.IDLE
    assert step(sm, 2.2, [r3_person()], frame).state is State.FOLLOWING   # 1.2 + 1.0


def test_track_leaving_the_frame_restarts_the_hold(r3_config, frame):
    sm = FollowStateMachine(r3_config, scorer=FakeScorer())
    step(sm, 0.0, [r3_person()], frame)
    step(sm, 0.5, [], frame)
    assert step(sm, 1.0, [r3_person()], frame).state is State.IDLE
    assert step(sm, 2.0, [r3_person()], frame).state is State.FOLLOWING


def test_stalled_tick_does_not_touch_the_hold(r3_config, frame):
    """persons is None 是 watchdog 的 stall，不是「沒看到人」，計時不歸零。"""
    sm = FollowStateMachine(r3_config, scorer=FakeScorer())
    step(sm, 0.0, [r3_person()], frame)
    sm.step(StepInput(now=0.5, persons=None, frame=frame))
    assert step(sm, 1.0, [r3_person()], frame).state is State.FOLLOWING


def test_phone_to_face_pose_never_binds(r3_config, frame):
    sm = FollowStateMachine(r3_config, scorer=FakeScorer())
    for k in range(100):
        out = step(sm, k * 0.1, [r3_person(elbow_up=False)], frame)
        assert out.state is State.IDLE


def test_old_r0_pose_never_binds_under_r3(r3_config, frame):
    sm = FollowStateMachine(r3_config, scorer=FakeScorer())
    for k in range(100):
        out = step(sm, k * 0.1, [make_person(gesture=True)], frame)
        assert out.state is State.IDLE


def test_nearest_of_two_ready_people_wins(r3_config, frame):
    sm = FollowStateMachine(r3_config, scorer=FakeScorer())
    for t in (0.0, 0.5, 1.0):
        persons = [r3_person(track_id=1, cx=400), r3_person(track_id=2, cx=900)]
        out = step(sm, t, persons, frame, depth={1: 3.0, 2: 1.5})
    assert out.state is State.FOLLOWING
    assert out.target_id == 2


# --- 只在 IDLE 讀取 -----------------------------------------------------------
def test_gesture_is_ignored_while_following(r3_config, frame):
    scorer = FakeScorer(default=0.95)
    sm = FollowStateMachine(r3_config, scorer=scorer)
    step(sm, 0.0, [r3_person(track_id=1, cx=400)], frame)
    assert step(sm, 1.0, [r3_person(track_id=1, cx=400)], frame).state is State.FOLLOWING
    # 另一個人在跟隨中比了很久的正式手勢
    t = 1.1
    while t < 6.0:
        persons = [make_person(track_id=1, cx=400), r3_person(track_id=2, cx=900)]
        out = step(sm, t, persons, frame, depth={1: 2.0, 2: 1.2})
        assert out.target_id == 1
        t += 0.1


def test_gesture_is_ignored_while_lost_and_hold_clears_on_timeout(frame):
    config = replace(Config(enroll_phase=False), lost_timeout_s=2.0)
    sm = FollowStateMachine(config, scorer=FakeScorer(default=0.1))
    step(sm, 0.0, [r3_person(track_id=1)], frame)
    assert step(sm, 1.0, [r3_person(track_id=1)], frame).state is State.FOLLOWING
    assert step(sm, 1.1, [], frame).state is State.LOST
    # LOST 期間 track 2 一直比手勢：不會被綁定
    t = 1.2
    while t < 3.05:
        out = step(sm, t, [r3_person(track_id=2)], frame)
        assert out.state is State.LOST
        t += 0.1
    # 逾時回到 IDLE 的那一拍清掉所有計時（與 r0 的 streak 相同），
    # 從下一拍開始重新維持 bind_hold_s
    while out.state is not State.IDLE:
        out = step(sm, t, [r3_person(track_id=2)], frame)
        t += 0.1
    assert step(sm, 10.0, [r3_person(track_id=2)], frame).state is State.IDLE
    assert step(sm, 10.95, [r3_person(track_id=2)], frame).state is State.IDLE
    out = step(sm, 11.0, [r3_person(track_id=2)], frame)
    assert out.state is State.FOLLOWING and out.target_id == 2


# --- r0 舊行為 ----------------------------------------------------------------
def test_r0_still_binds_on_wrist_above_shoulder_after_bind_frames(frame):
    config = Config(bind_rule="r0", enroll_phase=False)
    sm = FollowStateMachine(config, scorer=FakeScorer())
    t = 0.0
    for _ in range(config.bind_frames - 1):
        out = step(sm, t, [make_person(gesture=True)], frame)
        assert out.state is State.IDLE
        t += 0.01          # 0.07 s：r0 只看幀數，不看時間
    out = step(sm, t, [make_person(gesture=True)], frame)
    assert out.state is State.FOLLOWING


def test_r0_accepts_phone_to_face_pose(frame):
    """r0 的已知缺陷（analysis_g13 手機段 8.11 s）保留原樣。"""
    config = Config(bind_rule="r0", enroll_phase=False)
    sm = FollowStateMachine(config, scorer=FakeScorer())
    for k in range(config.bind_frames):
        out = step(sm, k * 0.1, [r3_person(elbow_up=False)], frame)
    assert out.state is State.FOLLOWING


def test_r0_does_not_use_hold_timer(frame):
    config = Config(bind_rule="r0", enroll_phase=False)
    sm = FollowStateMachine(config, scorer=FakeScorer())
    step(sm, 0.0, [r3_person()], frame)
    out = step(sm, 5.0, [r3_person()], frame)       # 時間很長但只有 2 幀
    assert out.state is State.IDLE
    assert sm._gesture_since == {}
