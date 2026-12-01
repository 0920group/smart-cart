"""
DINOv2 Feature Extraction + FAISS Similarity Search
=====================================================
Uses DINOv2 to extract image embeddings and FAISS to find
the most similar images from a pre-built feature library.

Key features
------------
* pad_to_square  — letterbox images with white fill before DINOv2 transform.
                   Handles irregular/non-rectangular crops (background removed)
                   without distorting the product.  Default: True.
* ONNX support   — export the PyTorch model once via export_to_onnx(), then
                   pass onnx_path= on every subsequent run to skip PyTorch and
                   torch.hub downloads entirely.  Only onnxruntime is needed.
                   ONNX logic lives in dino_onnx_utils.py.
* Product labels — each image is tagged with its parent folder name so search
                   results include the product category.

Requirements
------------
    pip install faiss-cpu pillow pillow-heif numpy onnxruntime
    （起本模組不再依賴 torch；匯出 ONNX 請用 requirements-export.txt）

Usage
-----
    # ── First time: build library & export ONNX model ──────────────────────
    lib = FeatureLibrary(model_size="base")
    lib.embedder.export_to_onnx("dinov2_base.onnx")      # save model once
    lib.build_from_product_root("D:/DINO V2")             # auto-find folders
    lib.save("features.pkl")

    # ── Every other time: load fast (no PyTorch, no download) ───────────────
    lib = FeatureLibrary.load("features.pkl", onnx_path="dinov2_base.onnx")
    results = lib.search("query.png", top_k=5)
    for label, path, score in results:
        print(f"  [{label}]  {path}  (sim: {score:.4f})")
"""

import os
import hashlib
import pickle
from pathlib import Path
from typing import List, Tuple, Optional, Union

import numpy as np
from PIL import Image
from dino_onnx_utils import resolve_artifact_path

# Register HEIC/HEIF support with Pillow so Image.open() works on .heic files
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False
    print(
        "WARNING: pillow-heif not installed — .heic/.heif files will be skipped.\n"
        "         Install with:  pip install pillow-heif"
    )


# 和 recognition/config.py 的 ALPHA_MODES 相同（測試會檢查兩邊一致）
ALPHA_MODES = ("black", "pad_color")
# 特徵庫存檔沒有 alpha_background 欄位時（之前建的），一律是 black
LEGACY_ALPHA_BACKGROUND = "black"


def _has_alpha(image: Image.Image) -> bool:
    return image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info)


def onnx_fingerprint(onnx_path: Union[str, Path, None]) -> Optional[str]:
    """
    ONNX 模型的 SHA-256，連同外置權重 .onnx.data 一起算。

    特徵庫裡的向量只對建庫時那顆模型有意義。換了模型卻沿用舊庫不會報錯，
    只會讓相似度整體漂移、準確率悄悄下降，所以建庫時把指紋存進去、載入時比對。
    只算 .onnx 不夠：權重在 .data 裡，換權重時 .onnx 本體可能一個位元組都不變。
    """
    if onnx_path is None:
        return None
    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        return None
    h = hashlib.sha256()
    for part in (onnx_path, onnx_path.with_name(onnx_path.name + ".data")):
        if not part.exists():
            continue
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# DINOv2 Embedding Extractor
# ---------------------------------------------------------------------------

class DinoV2Embedder:
    """
    ONNX-only DINOv2 embedder.

    Runtime inference uses ONNX Runtime only. If the .onnx file is missing,
    generate it first with dino_onnx_utils.ensure_onnx_model().
    """

    SUPPORTED_MODELS = {
        "small": "dinov2_vits14",
        "base": "dinov2_vitb14",
        "large": "dinov2_vitl14",
        "giant": "dinov2_vitg14",
    }

    def __init__(
        self,
        model_size: str = "base",
        onnx_path: Optional[str] = "dinov2_base.onnx",
        normalize_lighting: bool = True,
        use_tta: bool = False,
        pad_to_square: bool = True,
        alpha_background: str = "black",
        pad_color: Tuple[int, int, int] = (255, 255, 255),
    ):
        if model_size not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"model_size must be one of {list(self.SUPPORTED_MODELS)}, got '{model_size}'"
            )

        self.model_size = model_size
        self.onnx_path = resolve_artifact_path(onnx_path, "onnx") if onnx_path is not None else None
        if self.onnx_path is None or not self.onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX file not found: {self.onnx_path}. "
                "Generate it first with dino_onnx_utils.ensure_onnx_model()."
            )

        self.normalize_lighting = normalize_lighting
        self.use_tta = use_tta
        self.pad_to_square = pad_to_square
        if alpha_background not in ALPHA_MODES:
            raise ValueError(f"alpha_background 必須是 {ALPHA_MODES} 之一，收到 {alpha_background!r}")
        self.alpha_background = alpha_background
        self.pad_color = tuple(int(v) for v in pad_color)
        self.device = "cpu"

        from dino_onnx_utils import load_onnx_session

        self.ort_session = load_onnx_session(self.onnx_path)
        self.embedding_dim = self._resolve_embedding_dim()
        print(f"Embedding dimension: {self.embedding_dim}")

    def _resolve_embedding_dim(self) -> int:
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        out = self.ort_session.run(None, self._build_onnx_feed(dummy))[0]
        return int(out.shape[-1])

    def _build_onnx_feed(self, pixel_values: np.ndarray) -> dict:
        batch = pixel_values.shape[0]
        feed = {"pixel_values": pixel_values.astype(np.float32)}
        for inp in self.ort_session.get_inputs():
            if inp.name == "pixel_values":
                continue
            shape = [d if (isinstance(d, int) and d > 0) else batch for d in inp.shape]
            if shape:
                shape[0] = batch
            type_name = str(inp.type)
            if "float" in type_name:
                dtype = np.float32
            elif "bool" in type_name:
                dtype = np.bool_
            else:
                dtype = np.int64
            feed[inp.name] = np.zeros(shape, dtype=dtype)
        return feed

    def _to_rgb(self, image: Image.Image) -> Image.Image:
        """轉成 RGB。透明像素怎麼處理由 alpha_background 決定。

        - black：直接 convert("RGB")，丟掉 alpha，透明處露出原本存的 RGB
          （rembg 輸出是 0，也就是黑）。這是預設行為
        - pad_color：先合成到 pad_color 上，和查詢端 crop_object 的白色補邊一致
        """
        if self.alpha_background == "pad_color" and _has_alpha(image):
            rgba = image.convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, self.pad_color + (255,))
            return Image.alpha_composite(canvas, rgba).convert("RGB")
        return image.convert("RGB")

    @staticmethod
    def _pad_image_to_square(image: Image.Image) -> Image.Image:
        w, h = image.size
        if w == h:
            return image
        size = max(w, h)
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        canvas.paste(image, ((size - w) // 2, (size - h) // 2))
        return canvas

    @staticmethod
    def _apply_clahe(image: Image.Image) -> Image.Image:
        import cv2

        img_np = np.array(image)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        rgb_eq = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
        return Image.fromarray(rgb_eq)

    @staticmethod
    def _generate_brightness_variants(image: Image.Image) -> List[Image.Image]:
        from PIL import ImageEnhance

        variants = [image]
        for factor in [0.7, 1.3]:
            variants.append(ImageEnhance.Brightness(image).enhance(factor))
        for factor in [0.7, 1.3]:
            variants.append(ImageEnhance.Contrast(image).enhance(factor))
        return variants

    def _preprocess(self, image: Image.Image) -> Image.Image:
        if self.pad_to_square:
            image = self._pad_image_to_square(image)
        if self.normalize_lighting:
            image = self._apply_clahe(image)
        return image

    @staticmethod
    def _image_to_tensor(image: Image.Image) -> np.ndarray:
        image = image.resize((224, 224), Image.BICUBIC)
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        return np.transpose(arr, (2, 0, 1)).astype(np.float32)

    def _run_inference(self, tensor: np.ndarray) -> np.ndarray:
        out = self.ort_session.run(None, self._build_onnx_feed(tensor))[0]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return (out / norms).astype(np.float32)

    def extract(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        if isinstance(image, (str, Path)):
            image = self._to_rgb(Image.open(image))
        elif isinstance(image, Image.Image):
            image = self._to_rgb(image)
        else:
            raise TypeError("image must be a file path or PIL Image")

        image = self._preprocess(image)

        if self.use_tta:
            variants = self._generate_brightness_variants(image)
            batch = np.stack([self._image_to_tensor(v) for v in variants], axis=0)
            embs = self._run_inference(batch)
            embedding = embs.mean(axis=0)
            norm = np.linalg.norm(embedding)
            return (embedding / max(norm, 1e-12)).astype(np.float32)

        tensor = self._image_to_tensor(image)[None, ...]
        return self._run_inference(tensor).squeeze(0)

    def extract_batch(
        self,
        images: List[Union[str, Path, Image.Image]],
        batch_size: int = 32,
    ) -> np.ndarray:
        if self.use_tta:
            return np.stack([self.extract(img) for img in images], axis=0)

        all_embeddings = []
        for start in range(0, len(images), batch_size):
            batch_imgs = images[start : start + batch_size]
            tensors = []
            for img in batch_imgs:
                if isinstance(img, (str, Path)):
                    img = self._to_rgb(Image.open(img))
                elif isinstance(img, Image.Image):
                    img = self._to_rgb(img)
                else:
                    raise TypeError("images must contain file paths or PIL Images")
                img = self._preprocess(img)
                tensors.append(self._image_to_tensor(img))
            batch_tensor = np.stack(tensors, axis=0)
            embs = self._run_inference(batch_tensor)
            all_embeddings.append(embs)
            if (start + batch_size) % 200 == 0 or (start + batch_size) >= len(images):
                print(f"  Embedded {min(start + batch_size, len(images))}/{len(images)} ...")
        return np.concatenate(all_embeddings, axis=0)


# ---------------------------------------------------------------------------
# FAISS Feature Library
# ---------------------------------------------------------------------------

class FeatureLibrary:
    """
    A searchable feature library that stores DINOv2 embeddings in a FAISS
    index for fast nearest-neighbour retrieval.

    Each entry stores:
      - image path  (str)
      - product label  (str, typically the parent folder name)

    Typical workflow
    ----------------
    First run (build + export):
        lib = FeatureLibrary(model_size="base")
        lib.embedder.export_to_onnx("dinov2_base.onnx")
        lib.build_from_product_root("D:/DINO V2")
        lib.save("features.pkl")

    Every subsequent run (fast, no download):
        lib = FeatureLibrary.load("features.pkl", onnx_path="dinov2_base.onnx")
        results = lib.search("query.png", top_k=5)
        for label, path, score in results:
            print(label, score)
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".heic", ".heif"}

    def __init__(
        self,
        model_size: str = "base",
        device: Optional[str] = None,
        use_gpu_faiss: bool = False,
        normalize_lighting: bool = True,
        use_tta: bool = False,
        pad_to_square: bool = True,
        onnx_path: Optional[str] = None,
        alpha_background: str = "black",
        pad_color: Tuple[int, int, int] = (255, 255, 255),
    ):
        """
        Args:
            model_size: DINOv2 backbone size.
            device: Torch device (ignored when onnx_path is used).
            use_gpu_faiss: Move FAISS index to GPU (requires faiss-gpu).
            normalize_lighting: CLAHE lighting normalization.
            use_tta: Test-Time Augmentation.
            pad_to_square: Pad images to square before DINOv2 transform.
                           Use True (default) when backgrounds have been cut
                           and images have irregular aspect ratios.
            local_weights: Path to local .pth weights for offline PyTorch load.
            onnx_path: Path to .onnx model file.  If the file exists, ONNX
                       Runtime is used — torch and model download not needed.
        """
        self.embedder = DinoV2Embedder(
            model_size=model_size,
            normalize_lighting=normalize_lighting,
            use_tta=use_tta,
            pad_to_square=pad_to_square,
            onnx_path=onnx_path or "dinov2_base.onnx",
            alpha_background=alpha_background,
            pad_color=pad_color,
        )
        self.use_gpu_faiss = use_gpu_faiss
        self.index = None
        self.image_paths: List[str] = []
        self.labels: List[str] = []       # product name per image (folder name)

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _collect_images(
        self,
        folder: Path,
        recursive: bool,
    ) -> List[str]:
        """Return sorted list of image paths under folder."""
        pattern = "**/*" if recursive else "*"
        return sorted(
            str(p) for p in folder.glob(pattern)
            if p.suffix.lower() in self.IMAGE_EXTENSIONS
        )

    def _ensure_index(self, dim: int) -> None:
        """Create FAISS index if it doesn't exist yet."""
        if self.index is not None:
            return
        import faiss
        self.index = faiss.IndexFlatIP(dim)
        if self.use_gpu_faiss:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

    def _add_embeddings(
        self,
        paths: List[str],
        embeddings: np.ndarray,
        label: str,
    ) -> None:
        """Add embeddings + paths + labels to the index."""
        self._ensure_index(embeddings.shape[1])
        self.index.add(embeddings.astype(np.float32))
        self.image_paths.extend(paths)
        self.labels.extend([label] * len(paths))

    # ── Build ─────────────────────────────────────────────────────────────────

    def build_from_product_root(
        self,
        root: Union[str, Path],
        batch_size: int = 32,
        skip_folders: Optional[List[str]] = None,
    ) -> None:
        """
        Auto-discover product folders inside *root* and build the index.

        Each immediate sub-folder of *root* is treated as one product category.
        The folder name becomes the product label stored with each image.

        Args:
            root: Root directory that contains one sub-folder per product.
            batch_size: Images per forward pass.
            skip_folders: Folder names to ignore (e.g. temp/output folders).
        """
        root = Path(root)
        skip = set(skip_folders or [])

        product_dirs = sorted(
            d for d in root.iterdir()
            if d.is_dir() and d.name not in skip
        )
        if not product_dirs:
            raise FileNotFoundError(f"No sub-folders found in {root}")

        print(f"Found {len(product_dirs)} product folder(s) in {root}")
        total = 0
        for product_dir in product_dirs:
            paths = self._collect_images(product_dir, recursive=True)
            if not paths:
                print(f"  [skip] {product_dir.name} — no images found")
                continue
            label = product_dir.name
            print(f"  [{label}]  {len(paths)} image(s) ...")
            embeddings = self.embedder.extract_batch(paths, batch_size=batch_size)
            self._add_embeddings(paths, embeddings, label)
            total += len(paths)

        print(f"Done — {total} images indexed across {len(product_dirs)} product(s)")

    def build_from_folder(
        self,
        folder: Union[str, Path],
        batch_size: int = 32,
        recursive: bool = True,
        label: Optional[str] = None,
    ) -> None:
        """
        Index all images in *folder*.  Can be called multiple times —
        new embeddings are appended to the existing index.

        Args:
            folder: Path to image directory.
            batch_size: Batch size for embedding extraction.
            recursive: Search sub-directories.
            label: Product label to assign.  Defaults to the folder name.
        """
        folder = Path(folder)
        paths = self._collect_images(folder, recursive)
        if not paths:
            raise FileNotFoundError(f"No images found in {folder}")

        assigned_label = label if label is not None else folder.name
        print(f"[{assigned_label}]  {len(paths)} image(s) in {folder} ...")
        embeddings = self.embedder.extract_batch(paths, batch_size=batch_size)
        self._add_embeddings(paths, embeddings, assigned_label)
        print(f"FAISS index now has {self.index.ntotal} vectors total")

    def build_from_folders(
        self,
        folders: List[Union[str, Path]],
        batch_size: int = 32,
        recursive: bool = True,
    ) -> None:
        """Index multiple folders.  Each folder's name is used as its label."""
        for folder in folders:
            self.build_from_folder(folder, batch_size=batch_size, recursive=recursive)
        print(f"Done — {self.index.ntotal} total vectors from {len(folders)} folder(s)")

    def add_images(
        self,
        images: List[Union[str, Path]],
        label: str,
        batch_size: int = 32,
    ) -> None:
        """Add individual images to an existing index with a given label."""
        paths = [str(p) for p in images]
        embeddings = self.embedder.extract_batch(paths, batch_size=batch_size)
        self._add_embeddings(paths, embeddings, label)
        print(f"Added {len(paths)} image(s) as [{label}] — total: {self.index.ntotal}")

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query: Union[str, Path, Image.Image],
        top_k: int = 5,
    ) -> List[Tuple[str, str, float]]:
        """
        Find the top-k most similar images in the library.

        Args:
            query: Query image (path or PIL Image).
            top_k: Number of results to return.

        Returns:
            List of (label, image_path, similarity_score) tuples,
            sorted by descending similarity (1.0 = identical).
        """
        if self.index is None or self.index.ntotal == 0:
            raise RuntimeError("Feature library is empty — call build_from_product_root() first.")

        q_emb = self.embedder.extract(query).reshape(1, -1).astype(np.float32)
        distances, indices = self.index.search(q_emb, min(top_k, self.index.ntotal))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append((
                self.labels[idx],
                self.image_paths[idx],
                float(dist),
            ))
        return results

    def search_by_embedding(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[Tuple[str, str, float]]:
        """Search using a pre-computed embedding vector."""
        if self.index is None or self.index.ntotal == 0:
            raise RuntimeError("Feature library is empty.")
        q = embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.index.search(q, min(top_k, self.index.ntotal))
        return [
            (self.labels[idx], self.image_paths[idx], float(dist))
            for dist, idx in zip(distances[0], indices[0])
            if idx >= 0
        ]

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, path: Union[str, Path]) -> None:
        """Persist the FAISS index, image paths, and labels to disk."""
        import faiss

        path = resolve_artifact_path(path, "features")
        index_to_save = self.index
        if self.use_gpu_faiss:
            index_to_save = faiss.index_gpu_to_cpu(self.index)

        data = {
            "index_bytes":   faiss.serialize_index(index_to_save),
            "image_paths":   self.image_paths,
            "labels":        self.labels,
            "embedding_dim": self.embedder.embedding_dim,
            "model_size":    self.embedder.model_size,
            "use_gpu_faiss": self.use_gpu_faiss,
            "onnx_sha256":   onnx_fingerprint(self.embedder.onnx_path),
            "alpha_background": self.embedder.alpha_background,
            "pad_color":     list(self.embedder.pad_color),
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"Feature library saved to {path}  ({self.index.ntotal} vectors)")

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        model_size: str = "base",
        device: Optional[str] = None,
        normalize_lighting: bool = True,
        use_tta: bool = False,
        pad_to_square: bool = True,
        onnx_path: Optional[str] = None,
        use_gpu_faiss: Optional[bool] = None,
        alpha_background: str = "black",
        pad_color: Tuple[int, int, int] = (255, 255, 255),
    ) -> "FeatureLibrary":
        """
        Load a previously saved feature library.

        Pass onnx_path= to use the ONNX model for fast inference without
        downloading or loading PyTorch weights.
        """
        import faiss

        path = resolve_artifact_path(path, "features")
        with open(path, "rb") as f:
            data = pickle.load(f)

        lib = cls(
            model_size=data.get("model_size", model_size),
            device=device,
            normalize_lighting=normalize_lighting,
            use_tta=use_tta,
            pad_to_square=pad_to_square,
            onnx_path=onnx_path or "dinov2_base.onnx",
            use_gpu_faiss=data.get("use_gpu_faiss", False) if use_gpu_faiss is None else use_gpu_faiss,
            alpha_background=alpha_background,
            pad_color=pad_color,
        )
        lib.index = faiss.deserialize_index(data["index_bytes"])
        if lib.use_gpu_faiss:
            res = faiss.StandardGpuResources()
            lib.index = faiss.index_cpu_to_gpu(res, 0, lib.index)
        lib.image_paths = data["image_paths"]
        lib.labels = data.get("labels", ["unknown"] * lib.index.ntotal)
        # 舊版存檔沒有這個欄位，載入端拿到 None 時只能警告、無法驗證
        lib.saved_onnx_sha256 = data.get("onnx_sha256")
        # 建庫時的透明背景處理；和查詢時不同，相似度會整體偏移
        lib.saved_alpha_background = data.get("alpha_background", LEGACY_ALPHA_BACKGROUND)
        lib.saved_pad_color = tuple(data.get("pad_color", (255, 255, 255)))
        if lib.embedder.embedding_dim != data["embedding_dim"]:
            raise ValueError(
                f"Embedding dimension mismatch: saved={data['embedding_dim']}, "
                f"current={lib.embedder.embedding_dim}"
            )
        print(
            f"Loaded feature library: {lib.index.ntotal} vectors, "
            f"dim={data['embedding_dim']}"
        )
        return lib

    # ── Visualize ─────────────────────────────────────────────────────────────

def convert_heic_to_jpg(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    quality: int = 95,
) -> Path:
    if not HEIC_SUPPORTED:
        raise RuntimeError("pillow-heif is required — install with: pip install pillow-heif")
    input_path = Path(input_path)
    output_path = Path(output_path) if output_path else input_path.with_suffix(".jpg")
    Image.open(input_path).convert("RGB").save(output_path, "JPEG", quality=quality)
    return output_path


def batch_convert_heic_to_jpg(
    folder: Union[str, Path],
    output_folder: Optional[Union[str, Path]] = None,
    quality: int = 95,
    recursive: bool = True,
) -> List[Path]:
    folder = Path(folder)
    pattern = "**/*" if recursive else "*"
    heic_files = [p for p in folder.glob(pattern) if p.suffix.lower() in {".heic", ".heif"}]
    if not heic_files:
        print("No HEIC/HEIF files found.")
        return []
    saved = []
    for p in heic_files:
        out = None
        if output_folder:
            out_dir = Path(output_folder)
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / p.with_suffix(".jpg").name
        saved.append(convert_heic_to_jpg(p, out, quality))
        print(f"  Converted: {p.name} → {saved[-1]}")
    print(f"Done — {len(saved)} files converted.")
    return saved


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from dino_onnx_utils import ensure_onnx_model

    parser = argparse.ArgumentParser(description="DINOv2 + FAISS image search")
    sub = parser.add_subparsers(dest="command")

    # build-root: auto-discover product folders
    br = sub.add_parser("build-root", help="Build index from a root folder of product sub-folders")
    br.add_argument("root", help="Root directory containing one sub-folder per product")
    br.add_argument("-o", "--output", default=str(resolve_artifact_path("features.pkl", "features")))
    br.add_argument("-m", "--model", default="base", choices=DinoV2Embedder.SUPPORTED_MODELS)
    br.add_argument("-b", "--batch-size", type=int, default=32)
    br.add_argument("--export-onnx", default=str(resolve_artifact_path("dinov2.onnx", "onnx")),
                    help="Export ONNX model after building (default: dinov2.onnx)")
    br.add_argument("--no-onnx", action="store_true", help="Skip ONNX export")

    # build: single folder
    build_p = sub.add_parser("build", help="Build feature library from a single image folder")
    build_p.add_argument("folder")
    build_p.add_argument("-o", "--output", default=str(resolve_artifact_path("features.pkl", "features")))
    build_p.add_argument("-m", "--model", default="base", choices=DinoV2Embedder.SUPPORTED_MODELS)
    build_p.add_argument("-b", "--batch-size", type=int, default=32)
    build_p.add_argument("--export-onnx", default=str(resolve_artifact_path("dinov2.onnx", "onnx")))
    build_p.add_argument("--no-onnx", action="store_true")

    # search
    search_p = sub.add_parser("search", help="Search for similar images")
    search_p.add_argument("query")
    search_p.add_argument("-l", "--library", default=str(resolve_artifact_path("features.pkl", "features")))
    search_p.add_argument("-k", "--top-k", type=int, default=5)
    search_p.add_argument("-m", "--model", default="base", choices=DinoV2Embedder.SUPPORTED_MODELS)
    search_p.add_argument("--onnx", default=str(resolve_artifact_path("dinov2.onnx", "onnx")),
                          help="ONNX model path (used if file exists)")

    args = parser.parse_args()

    if args.command == "build-root":
        onnx = ensure_onnx_model(args.export_onnx, model_size=args.model)
        lib = FeatureLibrary(model_size=args.model, onnx_path=str(onnx))
        lib.build_from_product_root(args.root, batch_size=args.batch_size)
        lib.save(args.output)

    elif args.command == "build":
        onnx = ensure_onnx_model(args.export_onnx, model_size=args.model)
        lib = FeatureLibrary(model_size=args.model, onnx_path=str(onnx))
        lib.build_from_folder(args.folder, batch_size=args.batch_size)
        lib.save(args.output)

    elif args.command == "search":
        onnx = ensure_onnx_model(args.onnx, model_size=args.model)
        lib = FeatureLibrary.load(args.library, model_size=args.model, onnx_path=str(onnx))
        results = lib.search(args.query, top_k=args.top_k)
        print(f"\nTop {len(results)} results for: {args.query}")
        print("-" * 60)
        for rank, (label, path, score) in enumerate(results, 1):
            print(f"  {rank}. [{label}]  {path}  (sim: {score:.4f})")

    else:
        parser.print_help()
