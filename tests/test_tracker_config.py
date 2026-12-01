"""repo 內的追蹤器設定檔。

把 botsort.yaml 納入版控的用意是：ultralytics 升級或重裝時，套件內建的預設值
可能改變，而 GMC 方法、track_buffer 這些值直接決定追蹤行為。這組測試盯住
follow/ 實際讀到的是 repo 內的複本，而且關鍵值沒有被改掉。
不需要相機、模型，也不需要 import ultralytics。
"""
import yaml

from follow.perception import TRACKER_CONFIG


def test_tracker_config_lives_in_repo_and_is_readable():
    assert TRACKER_CONFIG.exists(), f"找不到追蹤器設定檔：{TRACKER_CONFIG}"
    assert TRACKER_CONFIG.name == "botsort.yaml"
    # 相對於 follow/ 模組，不是套件內建的那一份
    assert TRACKER_CONFIG.parent.name == "trackers"
    assert TRACKER_CONFIG.parent.parent.name == "follow"
    assert "site-packages" not in str(TRACKER_CONFIG)
    cfg = yaml.safe_load(TRACKER_CONFIG.read_text())
    assert isinstance(cfg, dict) and cfg


def test_tracker_config_key_values():
    cfg = yaml.safe_load(TRACKER_CONFIG.read_text())
    assert cfg["tracker_type"] == "botsort"
    assert cfg["gmc_method"] == "sparseOptFlow"
    assert cfg["with_reid"] is False


def test_perception_defaults_to_the_repo_copy():
    """不建構 Perception（那需要模型），只確認預設參數指向 repo 內的複本。"""
    import inspect

    from follow.perception import Perception

    default = inspect.signature(Perception.__init__).parameters["tracker"].default
    assert default == TRACKER_CONFIG
