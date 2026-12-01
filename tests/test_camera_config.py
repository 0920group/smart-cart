"""即時相機解析度：實機要和評估用的錄影同樣是 720p@30，否則 replay 的數字不代表實機。"""

import numpy as np
import pytest

import main
from recognition.config import Camera, Config, ConfigError


def _raw():
    import yaml
    return yaml.safe_load(open(Config.load().source_path, encoding="utf-8"))


def test_deployed_camera_matches_calibration_corpus():
    assert Config.load().camera == Camera(width=1280, height=720, fps=30)


def test_config_without_camera_section_uses_defaults():
    """舊設定檔沒有 camera 區塊，要能照常載入。"""
    raw = _raw()
    del raw["camera"]
    assert Config.from_dict(raw).camera == Camera()


@pytest.mark.parametrize("key", ["width", "height", "fps"])
def test_camera_rejects_non_positive(key):
    raw = _raw()
    raw["camera"][key] = 0
    with pytest.raises(ConfigError, match=key):
        Config.from_dict(raw)


def test_run_opens_camera_with_configured_size(monkeypatch):
    """main.run 要照 config 開相機，不能再寫死解析度。"""
    seen = {}

    class FakeCam:
        is_camera = True

        def __init__(self, src, width=None, height=None, fps=None):
            seen.update(width=width, height=height, fps=fps)

        def read_with_ts(self):
            return False, np.zeros((1, 1, 3), dtype=np.uint8), 0.0

        def get(self, prop):
            return 0

        def release(self):
            pass

    class FakePipeline:
        def process_frame(self, frame, capture_ts=None):
            return frame

    import dataclasses
    cfg = dataclasses.replace(main._RECOG_CFG, camera=Camera(width=640, height=480, fps=15))
    monkeypatch.setattr(main, "_RECOG_CFG", cfg)
    monkeypatch.setattr(main, "ThreadedCamera", FakeCam)
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    main.run(source=0, pipeline=FakePipeline(), show=False)
    assert seen == {"width": 640, "height": 480, "fps": 15}
