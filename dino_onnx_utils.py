"""
ONNX export and inference utilities for DINOv2 models.

Runtime inference should use ONNX only. PyTorch is kept here only for
one-time ONNX generation when an .onnx file is missing.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

# torch 僅在「匯出 ONNX」時才需要 —— 一律於函式內延遲匯入，
# 執行期（Jetson 容器）可在無 torch 環境下 import 本模組


MODEL_ROOT = Path("models")
PT_DIR = MODEL_ROOT / "pt"
PTH_DIR = MODEL_ROOT / "pth"
ONNX_DIR = MODEL_ROOT / "onnx"
ARTIFACT_ROOT = Path("artifacts")
FEATURES_DIR = ARTIFACT_ROOT / "features"


SUPPORTED_MODELS = {
    "small": "dinov2_vits14",
    "base": "dinov2_vitb14",
    "large": "dinov2_vitl14",
    "giant": "dinov2_vitg14",
}

MODEL_URLS = {
    "small": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
    "base": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    "large": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
    "giant": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_pretrain.pth",
}


def _kind_dir(kind: str) -> Path:
    mapping = {
        "pt": PT_DIR,
        "pth": PTH_DIR,
        "onnx": ONNX_DIR,
        "features": FEATURES_DIR,
    }
    if kind not in mapping:
        raise ValueError(f"Unknown artifact kind: {kind}")
    return mapping[kind]


def resolve_artifact_path(
    path: Union[str, Path],
    kind: str,
) -> Path:
    """
    Resolve a model artifact path into the dedicated storage folder.

    If the caller passes only a filename, it is placed under the folder
    associated with *kind* (models/pt, models/pth, models/onnx).
    If the caller passes an explicit relative or absolute path, that path is
    respected and its parent directory is created.
    """
    path = Path(path)
    if not path.is_absolute() and path.parent == Path("."):
        target = _kind_dir(kind) / path.name
        if target.exists():
            path = target
        elif path.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
            path = target
        else:
            path = target
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def export_to_onnx(
    model: "nn.Module",
    path: Union[str, Path],
    device: str = "cpu",
    opset: int = 18,
) -> Path:
    """
    Export a loaded DINOv2 PyTorch model to an ONNX file.
    （需要 torch，見 requirements-export.txt）
    """
    import torch
    import torch.nn as nn

    class _DINOv2OnnxWrapper(nn.Module):
        """Normalize DINOv2 forward() output to a plain tensor."""

        _CLS_KEYS = ("x_norm_clstoken", "cls_token", "pooler_output")

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, pixel_values):
            out = self.model(pixel_values)
            if isinstance(out, dict):
                for key in self._CLS_KEYS:
                    if key in out:
                        return out[key]
                return next(iter(out.values()))
            if isinstance(out, (list, tuple)):
                return out[0]
            return out

    path = resolve_artifact_path(path, "onnx")
    wrapped = _DINOv2OnnxWrapper(model).eval().to(device)
    dummy = torch.zeros(1, 3, 224, 224, device=device)

    with torch.no_grad():
        test_out = wrapped(dummy)
    if not isinstance(test_out, torch.Tensor):
        raise RuntimeError(
            f"Model output is {type(test_out).__name__}, expected Tensor."
        )

    print(
        f"Exporting DINOv2 to ONNX: {path}\n"
        f"  output shape: {tuple(test_out.shape)}, opset: {opset} ..."
    )

    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            dummy,
            str(path),
            opset_version=opset,
            input_names=["pixel_values"],
            output_names=["embeddings"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "embeddings": {0: "batch_size"},
            },
        )

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  Saved: {path} ({size_mb:.0f} MB)")
    return path


def load_onnx_session(onnx_path: Union[str, Path]):
    """
    Load an ONNX model into an onnxruntime InferenceSession.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for ONNX inference.\n"
            "Install with:  pip install onnxruntime"
        ) from exc

    onnx_path = resolve_artifact_path(onnx_path, "onnx")
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    # pip 安裝的 CUDA/cuDNN 函式庫位於 site-packages/nvidia/*，不在行程的載入路徑上
    # （Windows 上 Python 3.8+ 不再沿用 PATH）。少了這步，CUDA provider 會靜默退回 CPU。
    #
    # 但只在「確實有 pip 版 nvidia 套件」時才做。Jetson 的 onnxruntime-gpu 是配著
    # 系統 CUDA 編譯的，硬去 preload 可能載到不相容的函式庫而蓋掉系統版本。
    import importlib.util
    if importlib.util.find_spec("nvidia") is not None and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as e:
            print(f"  [ORT] preload_dlls 失敗，改依賴系統路徑: {e}")

    # provider 選擇順序
    #   預設 CUDA → CPU（穩定、無冷啟動成本）
    #   TensorRT 為 opt-in：設 ORT_PROVIDERS=TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider
    #   （TRT 首次啟動需數分鐘建 engine，已啟用磁碟快取 ORT_TRT_CACHE 降低後續成本）
    available = ort.get_available_providers()
    env_pref = os.environ.get("ORT_PROVIDERS")
    if env_pref:
        preferred = [p.strip() for p in env_pref.split(",") if p.strip()]
    else:
        preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    providers = []
    for p in preferred:
        if p not in available:
            print(f"  [ORT] provider 不可用，略過: {p}")
            continue
        if p == "TensorrtExecutionProvider":
            cache_dir = os.environ.get("ORT_TRT_CACHE", "artifacts/trt_cache")
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            providers.append((p, {
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": cache_dir,
            }))
        else:
            providers.append(p)
    if not providers:
        providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(str(onnx_path), providers=providers)
    active = session.get_providers()
    print(
        f"ONNX Runtime loaded: {onnx_path}\n"
        f"  active providers: {active}"
    )

    # 要求了 GPU 卻退回 CPU 時 ORT 不會報錯，只會慢十幾倍——必須講出來
    requested = [p[0] if isinstance(p, tuple) else p for p in providers]
    wanted_gpu = [p for p in requested if p != "CPUExecutionProvider"]
    if wanted_gpu and not any(p in active for p in wanted_gpu):
        print(
            f"  [ORT][WARN] 已要求 {wanted_gpu}，實際卻只用 CPU。"
            "常見原因：CUDA/cuDNN 執行期缺漏或版本不符。"
            "推論仍可運作，但沒有 GPU 加速。"
        )
    return session


def ensure_onnx_model(
    onnx_path: Union[str, Path],
    model_size: str = "base",
    device: Optional[str] = None,
    opset: int = 18,
    local_weights: Optional[str] = None,
) -> Path:
    """
    Ensure an ONNX file exists, generating it if needed.
    """
    onnx_path = resolve_artifact_path(onnx_path, "onnx")
    if onnx_path.exists():
        return onnx_path

    model = load_dinov2_model(
        model_size=model_size,
        device=device,
        local_weights=local_weights,
    )
    export_to_onnx(model, onnx_path, device=device or "cpu", opset=opset)
    return onnx_path


def load_dinov2_model(
    model_size: str = "base",
    device: Optional[str] = None,
    local_weights: Optional[str] = None,
):
    import torch
    """
    Load a DINOv2 PyTorch model for ONNX export only.
    """
    if model_size not in SUPPORTED_MODELS:
        raise ValueError(f"model_size must be one of {list(SUPPORTED_MODELS)}, got '{model_size}'")

    model_name = SUPPORTED_MODELS[model_size]
    if local_weights is None:
        local_weights = f"{model_name}_pretrain.pth"
    local_path = resolve_artifact_path(local_weights, "pth")

    if local_path.exists():
        return _build_dinov2_model_from_weights(model_size, local_path, device=device)

    try:
        print("Loading DINOv2 model via torch.hub for export ...")
        model = torch.hub.load("facebookresearch/dinov2", model_name)
        return model.eval().to(device or "cpu")
    except Exception:
        pass

    try:
        import ssl

        old_ctx = ssl._create_default_https_context
        ssl._create_default_https_context = ssl._create_unverified_context
        try:
            model = torch.hub.load("facebookresearch/dinov2", model_name)
            return model.eval().to(device or "cpu")
        finally:
            ssl._create_default_https_context = old_ctx
    except Exception:
        pass

    _download_dinov2_weights(model_size, local_path)
    return _build_dinov2_model_from_weights(model_size, local_path, device=device)


def _download_dinov2_weights(model_size: str, save_path: Path) -> None:
    import torch
    import ssl

    url = MODEL_URLS[model_size]
    print(f"Downloading DINOv2 weights from: {url}")
    old_ctx = ssl._create_default_https_context
    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        torch.hub.download_url_to_file(url, str(save_path))
    finally:
        ssl._create_default_https_context = old_ctx

    if not save_path.exists():
        raise RuntimeError(f"Download failed. Please download manually: {url}")


def _build_dinov2_model_from_weights(
    model_size: str,
    weights_path: Path,
    device: Optional[str] = None,
):
    import torch
    import sys

    hub_dir = torch.hub.get_dir()
    dinov2_dirs = list(Path(hub_dir).glob("facebookresearch_dinov2_*"))
    if dinov2_dirs:
        dinov2_src = str(sorted(dinov2_dirs)[-1])
        if dinov2_src not in sys.path:
            sys.path.insert(0, dinov2_src)
        try:
            from dinov2.models.vision_transformer import vit_base, vit_small, vit_large, vit_giant2

            builders = {
                "small": vit_small,
                "base": vit_base,
                "large": vit_large,
                "giant": vit_giant2,
            }
            model = builders[model_size](patch_size=14, img_size=526, init_values=1.0, block_chunks=0)
            state = torch.load(weights_path, map_location="cpu", weights_only=False)
            model.load_state_dict(state, strict=False)
            return model.eval().to(device or "cpu")
        except ImportError:
            pass

    try:
        import timm

        timm_models = {
            "small": "vit_small_patch14_dinov2.lvd142m",
            "base": "vit_base_patch14_dinov2.lvd142m",
            "large": "vit_large_patch14_dinov2.lvd142m",
        }
        if model_size in timm_models:
            model = timm.create_model(
                timm_models[model_size],
                pretrained=False,
                img_size=518,
                dynamic_img_size=True,
                num_classes=0,
            )
            state = torch.load(weights_path, map_location="cpu", weights_only=False)
            model.load_state_dict(state, strict=False)
            return model.eval().to(device or "cpu")
    except ImportError:
        pass

    raise RuntimeError(
        "Could not build DINOv2 model architecture for ONNX export.\n"
        "Install timm:  pip install timm"
    )
