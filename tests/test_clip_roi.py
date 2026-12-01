"""replay 時每段錄影用自己的 ROI：clips.csv 選用的 roi 欄位。

錄影時籃子會被推動，同一組 ROI 套整組錄影，和 ROI 有關的情境
（hover、outside、place_takeback、放置確認）分數會被籃子位置左右。
"""

import numpy as np
import pytest
import yaml

import main
import test_placement_fsm as pf

SHIFTED = {"rim": [[x + 0.05, y] for x, y in pf.ROI.rim],
           "floor": [[x + 0.05, y] for x, y in pf.ROI.floor]}


def roi_file(tmp_path, name, block):
    p = tmp_path / name
    p.write_text(yaml.safe_dump({"basket_roi": block}), encoding="utf-8")
    return str(p)


def test_load_clip_rois_reads_each_file_once(tmp_path):
    a = roi_file(tmp_path, "a.yaml", SHIFTED)
    rois = main.load_clip_rois([{"trial_id": "T1", "roi": a}, {"trial_id": "T2", "roi": a},
                                {"trial_id": "T3", "roi": ""}, {"trial_id": "T4"}])
    assert list(rois) == [a]
    assert rois[a].rim[0] == pytest.approx((pf.ROI.rim[0][0] + 0.05, pf.ROI.rim[0][1]))


def test_bad_roi_file_fails_before_replay_with_trial_id(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("basket_roi: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="T7"):
        main.load_clip_rois([{"trial_id": "T7", "roi": str(bad)}])


def test_use_clip_roi_switches_and_returns_to_default(monkeypatch, tmp_path):
    p = pf.make_pipeline(monkeypatch)
    a = roi_file(tmp_path, "a.yaml", SHIFTED)
    shifted = main.load_clip_rois([{"roi": a}])[a]
    p.use_clip_roi(shifted, a)
    assert p.placement_info["roi_source"] == a
    assert p._geometry((pf.H, pf.W, 3)).rim_px[0][0] == pytest.approx(
        (pf.ROI.rim[0][0] + 0.05) * pf.W)
    p.use_clip_roi(None, None)
    assert p.placement_info["roi_source"] == "config.yaml"
    assert p._geometry((pf.H, pf.W, 3)).rim_px[0][0] == pytest.approx(pf.ROI.rim[0][0] * pf.W)


def test_clip_roi_changes_zone_decision(monkeypatch, tmp_path):
    """同一個位置：預設 ROI 判為籃外的商品，換成往左移的 ROI 就在籃內。"""
    left = {"rim": [[x - 0.22, y] for x, y in pf.ROI.rim],
            "floor": [[x - 0.22, y] for x, y in pf.ROI.floor]}
    a = roi_file(tmp_path, "left.yaml", left)
    box = (200, 440, 320, 560)
    p = pf.make_pipeline(monkeypatch)
    pf.run(p, 3, [(1, "milk", box)])
    assert p._tracks[1].zone is pf.Zone.OUTSIDE
    q = pf.make_pipeline(monkeypatch)
    q.use_clip_roi(main.load_clip_rois([{"roi": a}])[a], a)
    pf.run(q, 3, [(1, "milk", box)])
    assert q._tracks[1].zone is not pf.Zone.OUTSIDE


def test_replay_applies_roi_per_clip_and_records_it(monkeypatch, tmp_path):
    a = roi_file(tmp_path, "a.yaml", SHIFTED)
    clip = tmp_path / "c.avi"
    clip.write_bytes(b"")
    clips = [{"trial_id": "T1", "clip": str(clip), "roi": a},
             {"trial_id": "T2", "clip": str(clip), "roi": ""}]
    p = pf.make_pipeline(monkeypatch)
    seen = []

    class FakeCam:
        is_camera = False

        def __init__(self, *a, **kw):
            seen.append(p.placement_info["roi_source"])

        def read_with_ts(self):
            return False, None, 0.0

        def get(self, prop):
            return 0

        def release(self):
            pass

    class Rec:
        def __init__(self):
            self.manifest = {}
            self.dir = tmp_path

        def update_manifest(self, **kw):
            self.manifest.update(kw)

        def frame_done(self, **kw):
            pass

    rec = Rec()
    monkeypatch.setattr(main, "ThreadedCamera", FakeCam)
    main.run(pipeline=p, show=False, clips=clips, recorder=rec,
             trials=main.TrialBook([{**c, "ground_truth": "", "kind": "", "condition": "",
                                     "angle": "", "note": ""} for c in clips]))
    assert seen == [a, "config.yaml"]
    assert rec.manifest["clip_roi"] == {"T1": a, "T2": "config.yaml"}


def test_recog_config_env_selects_whole_config(monkeypatch, tmp_path):
    """參數掃描每次用一份 config 複本。"""
    from recognition.config import DEFAULT_CONFIG_PATH, Config
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["placement"]["release_frames"] = 8
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("RECOG_CONFIG", str(p))
    cfg = Config.load()
    assert cfg.placement.release_frames == 8
    assert cfg.source_path == p
    monkeypatch.delenv("RECOG_CONFIG")
    assert Config.load().placement.release_frames == 15
