"""main.py 的主幹 ONNX 從 config.yaml 讀，特徵層模型不存在時直接報錯。

原本 main.py 寫死 "dinov2_base.onnx"：只改 config.yaml 的話 evaluate.py 用新模型、
現場還是凍結的 DINOv2。另外 ensure_onnx_model() 找不到檔案時會自己匯出一顆
凍結 DINOv2，有特徵層時那會靜默換掉模型。

不載入 ONNX、不跑 YOLO：只測路徑來源與檢查。
"""

import pytest

import main
from recognition.config import Config as RecognitionConfig


def test_onnx_path_comes_from_config():
    assert main.ONNX_PATH == str(RecognitionConfig.load().backbone.onnx)
    assert main.EMBED_HEAD_VERSION == RecognitionConfig.load().embed_head_version


@pytest.mark.parametrize("version", ["none", "", None])
def test_frozen_missing_file_is_allowed(tmp_path, version):
    # 凍結 DINOv2 找不到檔案時照舊自動匯出，不擋
    main.require_head_onnx(tmp_path / "missing.onnx", embed_head_version=version or "none")


def test_head_missing_file_raises(tmp_path):
    missing = tmp_path / "head.onnx"
    with pytest.raises(FileNotFoundError, match="head.onnx"):
        main.require_head_onnx(missing, embed_head_version="run2_cap025_ep10")


def test_head_existing_file_passes(tmp_path):
    f = tmp_path / "head.onnx"
    f.write_bytes(b"x")
    main.require_head_onnx(f, embed_head_version="run2_cap025_ep10")
    main.require_head_onnx(str(f), embed_head_version="run2_cap025_ep10")


def test_head_bare_filename_looks_in_onnx_dir(tmp_path, monkeypatch):
    # 只給檔名時和 resolve_artifact_path 一樣到 models/onnx/ 找
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "ONNX_DIR", tmp_path / "models" / "onnx")
    with pytest.raises(FileNotFoundError):
        main.require_head_onnx("head.onnx", embed_head_version="v1")
    (tmp_path / "models" / "onnx").mkdir(parents=True)
    (tmp_path / "models" / "onnx" / "head.onnx").write_bytes(b"x")
    main.require_head_onnx("head.onnx", embed_head_version="v1")


def test_default_version_comes_from_config(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "EMBED_HEAD_VERSION", "v1")
    with pytest.raises(FileNotFoundError):
        main.require_head_onnx(tmp_path / "missing.onnx")
    monkeypatch.setattr(main, "EMBED_HEAD_VERSION", "none")
    main.require_head_onnx(tmp_path / "missing.onnx")


def test_library_loading_checks_before_auto_export(tmp_path, monkeypatch):
    # 有特徵層、檔案不在時，不能走到 ensure_onnx_model（它會匯出凍結模型）
    def _no_export(*a, **k):
        raise AssertionError("不應該自動匯出凍結 DINOv2")

    monkeypatch.setattr(main, "ensure_onnx_model", _no_export)
    monkeypatch.setattr(main, "EMBED_HEAD_VERSION", "run2_cap025_ep10")
    with pytest.raises(FileNotFoundError):
        main.SmartCartPipeline._load_or_build_library(
            None, str(tmp_path / "features.pkl"), str(tmp_path / "head.onnx"), str(tmp_path))
