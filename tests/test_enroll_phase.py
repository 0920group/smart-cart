"""綁定後建檔期 ENROLLING。

合成的人：朝向由鼻子／雙眼／雙肩的信心決定，定義與 follow.state_machine.enroll_orientation
相同。綁定用 r0（手腕過肩連續 bind_frames 幀），讓測試聚焦在建檔期本身；綁定規則本身
見 tests/test_bind_rule.py。
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeScorer
from follow import runner as R
from follow.config import Config
from follow.pipeline import FollowPipeline
from follow.reid import AnchoredScorer
from follow.state_machine import FollowStateMachine, enroll_orientation
from follow.types import Person, State, StepInput

DT = 0.125   # 二進位可精確表示，時間比較不會有浮點誤差


def person(track_id=1, orient="front", gesture=False, cx=640.0, cy=380.0, w=180.0, h=420.0,
           top_touch=False):
    """orient：
    front   鼻、雙眼 0.9
    side    鼻、左眼 0.9，右眼 0.2（規則 Q 視為 front，可以收）
    back    鼻、雙眼 0.1，雙肩 0.9
    unknown 鼻 0.4、雙眼 0.1（規則 Q 的 orientation_unknown，要跳過）
    """
    top = 0.0 if top_touch else cy - h / 2
    kp = np.zeros((17, 3), dtype=np.float32)
    face = {"front": (0.9, 0.9, 0.9), "side": (0.9, 0.9, 0.2), "back": (0.1, 0.1, 0.1),
            "unknown": (0.4, 0.1, 0.1)}[orient]
    kp[0] = (cx, top + h * 0.08, face[0])
    kp[1] = (cx - 10, top + h * 0.06, face[1])
    kp[2] = (cx + 10, top + h * 0.06, face[2])
    sy = top + h * 0.22
    kp[5] = (cx - w * 0.3, sy, 0.9)
    kp[6] = (cx + w * 0.3, sy, 0.9)
    wy = sy - h * 0.1 if gesture else sy + h * 0.35
    kp[9] = (cx - w * 0.4, wy, 0.9)
    kp[10] = (cx + w * 0.4, wy, 0.9)
    kp[11] = (cx - w * 0.25, top + h * 0.55, 0.9)
    kp[12] = (cx + w * 0.25, top + h * 0.55, 0.9)
    bbox = (cx - w / 2, top, cx + w / 2, top + h)
    return Person(track_id=track_id, bbox=bbox, conf=0.9, keypoints=kp)


class SpyScorer(FakeScorer):
    """記下 score() 被呼叫的時間，用來確認 ENROLLING 期間沒有 verify。"""

    def __init__(self, *a, clock=None, **k):
        super().__init__(*a, **k)
        self.score_calls = 0

    def score(self, frame, person):
        self.score_calls += 1
        return super().score(frame, person)


@pytest.fixture
def cfg():
    return Config(bind_rule="r0")


@pytest.fixture
def frame(cfg):
    return np.zeros((cfg.frame_height, cfg.frame_width, 3), dtype=np.uint8)


def step(sm, t, persons, frame, depth=None):
    if depth is None:
        depth = {p.track_id: 2.0 for p in persons}
    return sm.step(StepInput(now=t, persons=persons, depth=depth, frame=frame))


def bind(sm, frame, config, orient="front", track_id=1):
    """做 r0 手勢直到綁定；回傳綁定那一拍的時間與輸出。"""
    t = 0.0
    for _ in range(config.bind_frames + 5):
        out = step(sm, t, [person(track_id, orient, gesture=True)], frame)
        if out.state is not State.IDLE:
            return t, out
        t = round(t + DT, 6)
    raise AssertionError("沒有綁定")


def run_until(sm, frame, t0, t1, make):
    """從 t0+DT 到 t1（含）每 DT 一拍，make(t) 回傳 persons；回傳 (t, out) 清單。"""
    outs = []
    k = 1
    while True:
        t = round(t0 + k * DT, 6)
        if t > t1 + 1e-9:
            return outs
        outs.append((t, step(sm, t, make(t), frame)))
        k += 1


def alternating(t0):
    """綁定後每秒換一次正面／背面，像原地轉圈。"""
    return lambda t: [person(1, "front" if int((t - t0) // 1.0) % 2 == 0 else "back")]


# --- 設定 --------------------------------------------------------------------
def test_defaults():
    c = Config()
    assert c.enroll_phase is True
    assert (c.enroll_sample_interval_s, c.enroll_min_s, c.enroll_max_s) == (0.5, 6.0, 12.0)
    assert (c.enroll_min_front, c.enroll_min_back) == (2, 2)
    assert (c.enroll_max_gap_s, c.enroll_abort_iou) == (0.5, 0.05)


@pytest.mark.parametrize("kw", [
    {"enroll_sample_interval_s": 0.0}, {"enroll_min_s": 0.0}, {"enroll_max_s": -1.0},
    {"enroll_min_s": 8.0, "enroll_max_s": 7.0}, {"enroll_max_gap_s": 0.0},
    {"enroll_abort_iou": 1.5}, {"enroll_abort_iou": -0.1}, {"enroll_min_back": -1},
])
def test_invalid_enroll_params_are_rejected(kw):
    with pytest.raises(ValueError):
        Config(**kw)


def test_env_can_disable_enroll_phase(monkeypatch):
    monkeypatch.setenv("ENROLL_PHASE", "0")
    monkeypatch.setenv("ENROLL_MIN_S", "4")
    c = Config()
    assert c.enroll_phase is False and c.enroll_min_s == 4.0


def test_orientation_definition(cfg):
    th = cfg.bind_keypoint_conf
    assert enroll_orientation(person(orient="front"), th) == "front"
    assert enroll_orientation(person(orient="back"), th) == "back"
    assert enroll_orientation(person(orient="side"), th) == "side"
    assert enroll_orientation(person(orient="unknown"), th) == "back"   # 三點都 < 0.5、雙肩可見
    p = person(orient="back")
    p.keypoints[5][2] = 0.2                      # 臉看不到、肩膀也不清楚 → 側面
    assert enroll_orientation(p, th) == "side"
    assert enroll_orientation(Person(track_id=1, bbox=(0, 0, 1, 1), keypoints=None), th) == "side"


# --- 進入與期間 -----------------------------------------------------------------
def test_gesture_enters_enrolling_not_following(cfg, frame):
    scorer = FakeScorer()
    sm = FollowStateMachine(cfg, scorer=scorer)
    t, out = bind(sm, frame, cfg)
    assert out.state is State.ENROLLING
    assert out.target_id == 1
    assert out.transition.from_state == "IDLE" and out.transition.to_state == "ENROLLING"
    assert out.transition.reason.value == "BIND_SUCCESS"
    assert scorer.enroll_sources == ["bind"], "綁定那一張照舊"


def test_commands_are_zero_throughout_enrolling(cfg, frame):
    pipe = FollowPipeline(config=cfg, scorer=FakeScorer(default=0.95))
    t = 0.0
    states = []
    while t < 20.0:
        persons = ([person(1, "front", gesture=True)] if t < 1.0
                   else [person(1, "front" if int(t) % 2 else "back", cx=640 + 20 * np.sin(t))])
        r = pipe.step(StepInput(now=t, persons=persons, depth={1: 2.5}, frame=frame))
        states.append(r.state)
        if r.state is State.ENROLLING:
            assert r.command.linear_x == 0.0 and r.command.angular_z == 0.0
        t = round(t + DT, 6)
    assert State.ENROLLING in states and State.FOLLOWING in states


def test_no_verify_or_reacquire_during_enrolling(cfg, frame):
    scorer = SpyScorer(default=0.1)             # 若有 verify，一定會失敗
    sm = FollowStateMachine(cfg, scorer=scorer)
    t0, _ = bind(sm, frame, cfg)
    for t, out in run_until(sm, frame, t0, t0 + 5.0, alternating(t0)):
        assert out.state is State.ENROLLING
        assert out.reid is None
    assert scorer.score_calls == 0


def test_samples_every_half_second(cfg, frame):
    sm = FollowStateMachine(cfg, scorer=FakeScorer())
    t0, _ = bind(sm, frame, cfg)
    sampled = [round(t - t0, 3) for t, out in run_until(sm, frame, t0, t0 + 3.0, alternating(t0))
               if any(e.startswith("ENROLL_SAMPLE") for e in out.events)]
    assert sampled == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def test_low_quality_frames_are_skipped(cfg, frame):
    scorer = FakeScorer()
    sm = FollowStateMachine(cfg, scorer=scorer)
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 1.0,
                     lambda t: [person(1, "unknown")] if t - t0 < 0.75 else [person(1, top_touch=True)])
    events = [e for _, o in outs for e in o.events]
    assert "ENROLL_SKIP orientation_unknown track 1" in events
    assert "ENROLL_SKIP truncated track 1" in events
    assert not any(e.startswith("ENROLL_SAMPLE") for e in events)
    assert scorer.enroll_sources == ["bind"]


def test_gesture_by_someone_else_does_not_change_target(cfg, frame):
    sm = FollowStateMachine(cfg, scorer=FakeScorer())
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 3.0,
                     lambda t: [person(1, "front", cx=640), person(2, "front", gesture=True, cx=1100)])
    assert all(o.state is State.ENROLLING and o.target_id == 1 for _, o in outs)


# --- 完成 ---------------------------------------------------------------------
def test_done_needs_front_back_and_min_time(cfg, frame):
    scorer = FakeScorer()
    sm = FollowStateMachine(cfg, scorer=scorer)
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 7.0, alternating(t0))
    done = [(t, o) for t, o in outs if o.state is State.FOLLOWING]
    t_done, o_done = done[0]
    assert t_done - t0 == pytest.approx(6.0)
    assert o_done.transition.reason.value == "ENROLL_DONE"
    msg = next(e for e in o_done.events if e.startswith("ENROLL_DONE"))
    assert "front=" in msg and "back=" in msg
    assert scorer.enroll_sources.count("enroll") == 12


def test_front_only_extends_then_incomplete_at_max(cfg, frame):
    sm = FollowStateMachine(cfg, scorer=FakeScorer())
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 12.5, lambda t: [person(1, "front")])
    states = {round(t - t0, 3): o.state for t, o in outs}
    assert states[6.0] is State.ENROLLING and states[11.875] is State.ENROLLING
    assert states[12.0] is State.FOLLOWING
    o12 = next(o for t, o in outs if round(t - t0, 3) == 12.0)
    assert o12.transition.reason.value == "ENROLL_INCOMPLETE"
    assert any(e.startswith("ENROLL_INCOMPLETE") and "back=0" in e for e in o12.events)


def test_back_samples_later_complete_after_min_time(cfg, frame):
    sm = FollowStateMachine(cfg, scorer=FakeScorer())
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 9.0,
                     lambda t: [person(1, "front" if t - t0 < 7.9 else "back")])
    first_follow = next(t for t, o in outs if o.state is State.FOLLOWING)
    assert first_follow - t0 == pytest.approx(8.5)   # 背面第 2 張：8.0、8.5


def test_first_verify_is_one_interval_after_completion(cfg, frame):
    scorer = SpyScorer(default=0.95)
    sm = FollowStateMachine(cfg, scorer=scorer)
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 9.0, alternating(t0))
    t_done = next(t for t, o in outs if o.state is State.FOLLOWING)
    verify_ts = [t for t, o in outs if o.reid is not None and o.reid.kind == "verify"
                 and o.reid.decision.value != "SKIPPED"]
    assert verify_ts[0] - t_done == pytest.approx(cfg.verify_interval_s)


# --- 放棄 ---------------------------------------------------------------------
def _assert_aborted(outs, reason, scorer, sm):
    aborted = [o for _, o in outs if o.transition is not None
               and o.transition.reason.value == "ENROLL_ABORT"]
    assert len(aborted) == 1
    o = aborted[0]
    assert o.state is State.IDLE and o.target_id is None
    assert any(e.startswith(f"ENROLL_ABORT {reason}") for e in o.events)
    assert scorer.sample_count == 0, "gallery 要清空"
    assert sm.state is State.IDLE


def test_abort_when_target_missing_too_long(cfg, frame):
    scorer = FakeScorer()
    sm = FollowStateMachine(cfg, scorer=scorer)
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 1.0, lambda t: [person(1)] if t - t0 < 0.25 else [])
    # 最後看到 0.125，0.625 時剛好 0.5 s 還不放棄，0.75 時 > 0.5 s 放棄
    states = {round(t - t0, 3): o.state for t, o in outs}
    assert states[0.625] is State.ENROLLING
    assert states[0.75] is State.IDLE
    _assert_aborted(outs, "target_missing", scorer, sm)


def test_short_gap_does_not_abort(cfg, frame):
    sm = FollowStateMachine(cfg, scorer=FakeScorer())
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 2.0,
                     lambda t: [] if 0.5 < t - t0 < 0.95 else [person(1)])
    assert all(o.state is State.ENROLLING for _, o in outs)


def test_abort_on_overlap(cfg, frame):
    scorer = FakeScorer()
    sm = FollowStateMachine(cfg, scorer=scorer)
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 1.0,
                     lambda t: [person(1, cx=640)] + ([person(2, cx=700)] if t - t0 > 0.45 else
                                                       [person(2, cx=1100)]))
    _assert_aborted(outs, "overlap", scorer, sm)


def test_non_overlapping_bystander_does_not_abort(cfg, frame):
    sm = FollowStateMachine(cfg, scorer=FakeScorer())
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 2.0, lambda t: [person(1, cx=640), person(2, cx=1100)])
    assert all(o.state is State.ENROLLING for _, o in outs)


def test_abort_on_guard(cfg, frame):
    scorer = FakeScorer()
    sm = FollowStateMachine(cfg, scorer=scorer)
    t0, _ = bind(sm, frame, cfg)
    # 0.1 s 內橫移 400 px：超過 max_lateral_frac_per_s
    outs = run_until(sm, frame, t0, t0 + 1.0,
                     lambda t: [person(1, cx=640 if t - t0 < 0.55 else 1040)])
    _assert_aborted(outs, "guard", scorer, sm)


def test_after_abort_a_new_gesture_is_needed(cfg, frame):
    sm = FollowStateMachine(cfg, scorer=FakeScorer())
    t0, _ = bind(sm, frame, cfg)
    outs = run_until(sm, frame, t0, t0 + 3.0, lambda t: [])
    assert outs[-1][1].state is State.IDLE
    outs = run_until(sm, frame, t0 + 3.0, t0 + 4.0, lambda t: [person(1)])
    assert all(o.state is State.IDLE for _, o in outs)


# --- anchored --------------------------------------------------------------------
class FakeEncoder:
    providers = ["Fake"]

    def __init__(self):
        self.rng = np.random.default_rng(0)

    def embed(self, image):
        v = self.rng.normal(size=512).astype(np.float32)
        return v / np.linalg.norm(v)


def test_enroll_samples_go_to_anchor_in_anchored_mode(cfg, frame):
    acfg = replace(cfg, gallery_mode="anchored", anchor_max_samples=40)
    scorer = AnchoredScorer(FakeEncoder(), acfg)
    sm = FollowStateMachine(acfg, scorer=scorer)
    t0, _ = bind(sm, frame, acfg)
    outs = run_until(sm, frame, t0, t0 + 3.0,
                     lambda t: [person(1, "side" if int(t - t0) % 2 else "front")])
    assert any("ENROLL_SAMPLE side" in e for _, o in outs for e in o.events)
    assert scorer.anchor_count == 1 + 6
    assert scorer.rolling_count == 0


# --- 關掉建檔期 --------------------------------------------------------------------
def test_disabled_phase_binds_straight_to_following(frame):
    off = Config(bind_rule="r0", enroll_phase=False)
    sm = FollowStateMachine(off, scorer=FakeScorer())
    t, out = bind(sm, frame, off)
    assert out.state is State.FOLLOWING
    assert out.events == ["-> FOLLOWING (bound to track 1)"]
    assert out.transition.to_state == "FOLLOWING"


def _endless_live(monkeypatch):
    class Src:
        intrinsics = R.Intrinsics(width=1280, height=720, fx=900.0, fy=900.0, ppx=640.0, ppy=360.0)
        depth_scale = 0.001
        timestamp_domain = "fake"
        finished = False

        def __init__(self):
            self.i = 0

        def read(self):
            self.i += 1
            return R.SourceFrame(now=(self.i - 1) / 30.0,
                                 color_bgr=np.zeros((720, 1280, 3), np.uint8),
                                 depth_m=np.full((720, 1280), 2.0, np.float32),
                                 intrinsics=self.intrinsics, frame_number=self.i)

        def close(self):
            pass

    class Scorer(FakeScorer):
        class encoder:
            providers = ["Fake"]

    class Perc:
        def process(self, img):
            return []

    monkeypatch.setattr(R, "resolve_reid_onnx", lambda explicit=None: Path("fake.onnx"))
    monkeypatch.setattr(R, "build_scorer", lambda path, config: Scorer())
    monkeypatch.setattr(R, "build_perception", lambda detector: Perc())
    monkeypatch.setattr(R, "LiveRealSenseSource", Src)


@pytest.mark.parametrize("flag,expected", [([], True), (["--no-enroll-phase"], False)])
def test_runner_flag_and_meta(monkeypatch, tmp_path, flag, expected):
    _endless_live(monkeypatch)
    out = tmp_path / "o"
    assert R.main(["--live", "--out-dir", str(out), "--detector", "x", "--max-seconds", "0.2"] + flag) == 0
    cfg = json.loads((out / "meta.json").read_text())["config"]
    assert cfg["enroll_phase"] is expected
    for k in ("enroll_sample_interval_s", "enroll_min_s", "enroll_max_s", "enroll_min_front",
              "enroll_min_back", "enroll_max_gap_s", "enroll_abort_iou"):
        assert k in cfg
