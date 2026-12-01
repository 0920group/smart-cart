"""anchored gallery（實驗性，預設關閉）。

驗的是兩件事：預設 fifo 的行為與加入這個模式之前相同；anchored 模式下
自動補入的樣本擠不掉錨點，而且要通過門檻與畫面品質閘才收得進來。
"""
from dataclasses import replace

import numpy as np
import pytest

from follow.config import Config
from follow.reid import (
    AnchoredScorer,
    OsnetScorer,
    build_gallery_scorer,
    quality_reject_reason,
)
from follow.types import Person

from conftest import make_person


class StubEncoder:
    """每張 crop 回一個指定的向量；crop 的內容不影響結果。

    嵌入向量由「下一個要回的值」佇列決定，測試因此可以精準安排某一張
    crop 與錨點的相似度。
    """

    def __init__(self, vectors):
        self.vectors = list(vectors)
        self.calls = 0

    def embed(self, crop):
        self.calls += 1
        vec = self.vectors[min(self.calls - 1, len(self.vectors) - 1)]
        return np.asarray(vec, dtype=np.float32)


def unit(angle_deg: float) -> np.ndarray:
    """2D 單位向量；兩個向量的 cosine 相似度等於夾角的 cos。"""
    rad = np.deg2rad(angle_deg)
    return np.array([np.cos(rad), np.sin(rad)], dtype=np.float32)


@pytest.fixture
def anchored_config():
    return replace(Config(bind_rule="r0", enroll_phase=False), gallery_mode="anchored", anchor_max_samples=3,
                   rolling_max_samples=2)


def test_mode_selects_implementation(config, anchored_config):
    enc = StubEncoder([unit(0.0)])
    assert config.gallery_mode == "fifo", "預設必須是 fifo"
    assert isinstance(build_gallery_scorer(enc, config), OsnetScorer)
    assert isinstance(build_gallery_scorer(enc, anchored_config), AnchoredScorer)


def test_fifo_ignores_source_and_keeps_single_gallery(config, frame):
    """fifo 模式行為不變：不管 source 是什麼都照收，共用一個 deque。"""
    small = replace(config, gallery_max_samples=2)
    enc = StubEncoder([unit(0.0), unit(1.0), unit(2.0)])
    scorer = build_gallery_scorer(enc, small)
    person = make_person()
    assert scorer.enroll(frame, person, source="bind") is True
    assert scorer.enroll(frame, person, source="auto") is True
    assert scorer.enroll(frame, person, source="auto") is True
    assert scorer.sample_count == 2, "超過容量時最舊的被擠掉，與既有行為相同"


def test_auto_topup_never_evicts_anchors(anchored_config, frame):
    """錨點區滿了之後，自動補入只會在短期區裡輪替。"""
    enc = StubEncoder([unit(0.0)])  # 所有 crop 都同一個向量：分數恆為 1.0
    scorer = AnchoredScorer(enc, anchored_config)
    person = make_person()
    for _ in range(anchored_config.anchor_max_samples):
        assert scorer.enroll(frame, person, source="bind") is True
    assert scorer.anchor_count == 3

    for _ in range(6):
        assert scorer.enroll(frame, person, source="auto") is True
    assert scorer.anchor_count == 3, "自動補入不得擠掉任何錨點"
    assert scorer.rolling_count == anchored_config.rolling_max_samples
    assert scorer.counters["admitted_anchor"] == 3
    assert scorer.counters["admitted_rolling"] == 6


def test_window_enrolment_goes_to_anchor(anchored_config, frame):
    """runner 的 --enroll-windows 是明確建檔，算錨點。"""
    scorer = AnchoredScorer(StubEncoder([unit(0.0)]), anchored_config)
    assert scorer.enroll(frame, make_person(), source="window") is True
    assert scorer.anchor_count == 1 and scorer.rolling_count == 0


def test_below_anchor_threshold_is_not_admitted(anchored_config, frame):
    """只對錨點區算出的分數低於 reid_reacquire_th 就不收。"""
    th = anchored_config.reid_reacquire_th  # 0.80
    far = float(np.rad2deg(np.arccos(th))) + 5.0  # cos 明顯低於門檻
    enc = StubEncoder([unit(0.0), unit(far)])
    scorer = AnchoredScorer(enc, anchored_config)
    scorer.enroll(frame, make_person(), source="bind")
    assert scorer.enroll(frame, make_person(), source="auto") is False
    assert scorer.rolling_count == 0
    assert scorer.last_reject_reason == "below_anchor_threshold"
    assert scorer.counters["rejected_below_anchor_threshold"] == 1


def test_just_above_threshold_is_admitted(anchored_config, frame):
    near = float(np.rad2deg(np.arccos(anchored_config.reid_reacquire_th))) - 1.0
    enc = StubEncoder([unit(0.0), unit(near)])
    scorer = AnchoredScorer(enc, anchored_config)
    scorer.enroll(frame, make_person(), source="bind")
    assert scorer.enroll(frame, make_person(), source="auto") is True
    assert scorer.rolling_count == 1


def test_truncated_crop_is_not_admitted(anchored_config, frame):
    """bbox 碰到畫面上緣（容差 2 px）就不收，即使分數會過。"""
    scorer = AnchoredScorer(StubEncoder([unit(0.0)]), anchored_config)
    scorer.enroll(frame, make_person(), source="bind")
    touching = make_person(cy=210.0, h=420.0)  # y1 = 0
    assert touching.bbox[1] == pytest.approx(0.0)
    assert scorer.enroll(frame, touching, source="auto") is False
    assert scorer.counters["rejected_bbox_touches_top"] == 1
    assert scorer.rolling_count == 0


def test_head_and_shoulders_hidden_is_not_admitted(anchored_config, frame):
    scorer = AnchoredScorer(StubEncoder([unit(0.0)]), anchored_config)
    scorer.enroll(frame, make_person(), source="bind")
    faceless = make_person()
    faceless.keypoints[[0, 1, 2, 5, 6], 2] = 0.1
    assert scorer.enroll(frame, faceless, source="auto") is False
    assert scorer.counters["rejected_head_and_shoulders_hidden"] == 1


def test_quality_gate_reasons():
    """品質閘的每一條分支，包含「判斷不出來就拒收」。"""
    ok = make_person()
    assert quality_reject_reason(ok) is None
    assert quality_reject_reason(Person(track_id=1, bbox=(0, 100, 50, 400),
                                        keypoints=None)) == "no_keypoints"
    short_kp = Person(track_id=1, bbox=(0, 100, 50, 400),
                      keypoints=np.zeros((3, 3), dtype=np.float32))
    assert quality_reject_reason(short_kp) == "no_keypoints"
    head_only = make_person()
    head_only.keypoints[[5, 6], 2] = 0.1
    head_only.keypoints[0, 2] = 0.9
    assert quality_reject_reason(head_only) is None, "只有頭可見也算通過"


def test_anchor_empty_rejects_auto_topup(anchored_config, frame):
    """還沒有錨點時，自動補入沒有可比對的基準，不收。"""
    scorer = AnchoredScorer(StubEncoder([unit(0.0)]), anchored_config)
    assert scorer.enroll(frame, make_person(), source="auto") is False
    assert scorer.counters["rejected_anchor_empty"] == 1


def test_reset_clears_both_regions(anchored_config, frame):
    scorer = AnchoredScorer(StubEncoder([unit(0.0)]), anchored_config)
    scorer.enroll(frame, make_person(), source="bind")
    scorer.enroll(frame, make_person(), source="auto")
    assert scorer.anchor_count == 1 and scorer.rolling_count == 1
    scorer.reset()
    assert scorer.anchor_count == 0 and scorer.rolling_count == 0
    assert scorer.sample_count == 0
    assert scorer.score(frame, make_person()) is None


def test_score_is_max_over_both_regions(anchored_config, frame):
    """分數取兩區的最大值。"""
    near = float(np.rad2deg(np.arccos(anchored_config.reid_reacquire_th))) - 1.0
    enc = StubEncoder([unit(0.0), unit(near), unit(near)])
    scorer = AnchoredScorer(enc, anchored_config)
    scorer.enroll(frame, make_person(), source="bind")   # 錨點 = 0 度
    scorer.enroll(frame, make_person(), source="auto")   # 短期 = near 度
    probe = scorer.score(frame, make_person())           # probe = near 度
    assert probe == pytest.approx(1.0, abs=1e-6), "短期區裡有一模一樣的樣本"


def test_state_machine_labels_bind_and_topup(config, frame):
    """狀態機的兩種 enrol 要帶不同的 source，anchored 模式才分得出來。"""
    from follow.pipeline import FollowPipeline
    from follow.types import StepInput
    from conftest import FakeScorer

    scorer = FakeScorer(scores={7: 0.95})
    pipe = FollowPipeline(config=config, scorer=scorer)
    person = make_person(track_id=7, gesture=True)
    t = 0.0
    for _ in range(config.bind_frames + 40):
        pipe.step(StepInput(now=t, persons=[person], depth={7: 2.0}, frame=frame))
        t += 0.1
    assert scorer.enroll_sources, "應該至少建檔一次"
    assert scorer.enroll_sources[0] == "bind"
    assert set(scorer.enroll_sources[1:]) <= {"auto"}
