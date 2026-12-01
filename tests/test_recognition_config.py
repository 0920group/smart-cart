"""config.yaml 的載入、覆寫與指紋比對。

指紋那幾個測試是重點：建庫與查詢的前處理不一致不會有任何執行期錯誤，只會
讓準確率掉幾個百分點。唯一的防線是把設定存進特徵庫、載入時比對，所以比對
本身必須有測試。
"""

import pytest

from recognition.config import Config, ConfigError

BASE = {
    "paths": {"gallery_root": "products", "cart_data_root": "/tmp/cart",
              "features": "artifacts/features/features.pkl",
              "eval_output_root": "artifacts/eval"},
    "backbone": {"name": "dinov2", "size": "base",
                 "onnx": "models/onnx/dinov2_base.onnx", "input_size": 224},
    "embed_head": {"version": "none"},
    "preprocess": {"pad_to_square": True, "pad_color": [255, 255, 255],
                   "alpha_background": "black", "clahe": True,
                   "clahe_clip_limit": 2.0, "clahe_tile_grid": 8,
                   "patch_mean": False, "query_tta": False, "build_tta": []},
    "retrieval": {"top_k": 20, "aggregate": "max", "threshold": 0.70, "margin": 0.0},
    "evaluate": {"recall_at": [1, 5], "map_at": 20,
                 "negative_dirname": "_negative", "batch_size": 32},
    "detect": {"yolo_weights": "best.pt", "min_crop_px": 96, "edge_margin_px": 8,
               "min_det_confidence": 0.5, "min_sharpness": 0.0, "crop_padding": 0.08},
}


def cfg(**overrides):
    raw = {k: dict(v) for k, v in BASE.items()}
    for section, values in overrides.items():
        raw[section].update(values)
    return Config.from_dict(raw)


def test_repo_config_yaml_loads():
    """實際的 config.yaml 必須永遠載得起來——它是程式的唯一設定來源。"""
    c = Config.load()
    assert c.backbone.name in ("dinov2", "dinov3")
    assert c.retrieval.top_k >= 1
    assert c.source_path is not None


def test_eval_root_and_manifest_derive_from_cart_data_root():
    c = cfg()
    assert c.paths.eval_root.name == "eval"
    assert c.paths.manifest.name == "manifest.csv"
    assert str(c.paths.eval_root).startswith("/tmp/cart")


def test_env_overrides_win_over_file(monkeypatch):
    monkeypatch.setenv("RECOG_THRESHOLD", "0.83")
    monkeypatch.setenv("RECOG_CLAHE", "false")
    monkeypatch.setenv("RECOG_TOP_K", "7")
    c = cfg()
    assert c.retrieval.threshold == pytest.approx(0.83)
    assert c.preprocess.clahe is False
    assert c.retrieval.top_k == 7


def test_bad_env_value_fails_loudly(monkeypatch):
    monkeypatch.setenv("RECOG_THRESHOLD", "很高")
    with pytest.raises(ConfigError):
        cfg()
    monkeypatch.setenv("RECOG_THRESHOLD", "0.7")
    monkeypatch.setenv("RECOG_CLAHE", "maybe")
    with pytest.raises(ConfigError):
        cfg()


def test_unknown_choices_are_rejected():
    with pytest.raises(ConfigError):
        cfg(backbone={"name": "clip"})
    with pytest.raises(ConfigError):
        cfg(preprocess={"alpha_background": "transparent"})
    with pytest.raises(ConfigError):
        cfg(preprocess={"build_tta": ["zoom"]})


def test_missing_section_names_the_missing_key():
    raw = {k: v for k, v in BASE.items() if k != "retrieval"}
    with pytest.raises(ConfigError, match="retrieval"):
        Config.from_dict(raw)


def test_fingerprint_covers_preprocessing_but_not_decision_thresholds():
    """門檻換了不必重建特徵庫；前處理換了一定要。"""
    base = cfg().fingerprint()
    assert cfg(retrieval={"threshold": 0.9, "margin": 0.1}).fingerprint() == base
    assert cfg(preprocess={"clahe": False}).fingerprint() != base
    assert cfg(backbone={"size": "large"}).fingerprint() != base
    assert cfg(embed_head={"version": "v1"}).fingerprint() != base


def test_fingerprint_diff_names_every_changed_field():
    saved = cfg().fingerprint()
    changed = cfg(preprocess={"clahe": False}, backbone={"size": "large"})
    diff = changed.fingerprint_diff(saved)
    assert any("clahe" in d for d in diff)
    assert any("backbone_size" in d for d in diff)
    assert changed.fingerprint_diff(changed.fingerprint()) == []


def test_fingerprint_diff_reports_a_library_with_no_metadata_at_all():
    """舊版 features.pkl 沒有指紋欄位，必須被指出來而不是當成相容。"""
    assert cfg().fingerprint_diff({}) != []


def test_with_preprocess_returns_a_new_config_and_leaves_the_original_alone():
    original = cfg()
    changed = original.with_preprocess(clahe=False)
    assert original.preprocess.clahe is True
    assert changed.preprocess.clahe is False
    assert changed.retrieval == original.retrieval


def test_crop_settings_mirror_the_detect_section():
    s = cfg(detect={"min_crop_px": 120, "crop_padding": 0.2}).detect.crop_settings()
    assert s.min_crop_px == 120
    assert s.crop_padding == pytest.approx(0.2)


def test_as_dict_is_json_friendly():
    import json
    json.dumps(cfg().as_dict())          # Path 必須已被轉成字串
