"""決定載入 YOLO 權重時要傳的 `task`。

`YOLO(path)` 沒給 task 時，ultralytics 對 .pt 會讀 checkpoint 裡的設定，
但對 .engine／.onnx 只看檔名：名稱裡要有 `-seg` 這類字樣，否則一律當成
detect。`basket_seg_s_balanced_best.engine` 是底線，被當成 detect 之後，
32 個 mask 係數被讀成類別分數，第一幀就 `KeyError: 17`。

改成讀匯出時寫進檔案的 metadata，不靠檔名：
- .engine：ultralytics 在檔頭寫 4 bytes little-endian 長度＋JSON
- .onnx：`metadata_props` 的 `task`
- .pt 與其他格式回傳 None，交給 ultralytics 自己讀
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

KNOWN_TASKS = ("detect", "segment", "classify", "pose", "obb")


class YoloTaskError(ValueError):
    """權重檔是需要 metadata 的格式，但讀不到可用的 task。"""


def _engine_task(path: Path) -> str:
    try:
        with path.open("rb") as f:
            n = int.from_bytes(f.read(4), byteorder="little", signed=True)
            if not 0 < n < 1_000_000:
                raise ValueError(f"metadata 長度不合理：{n}")
            meta = json.loads(f.read(n).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise YoloTaskError(
            f"{path.name} 讀不到 ultralytics metadata（{e}）；"
            "這個 engine 不是用 `yolo export` 匯出的，無法判斷 task") from e
    task = meta.get("task") if isinstance(meta, dict) else None
    if task not in KNOWN_TASKS:
        raise YoloTaskError(f"{path.name} 的 metadata 沒有可用的 task：{task!r}")
    return task


def _onnx_task(path: Path) -> str:
    try:
        import onnx
    except ImportError as e:
        raise YoloTaskError(f"讀 {path.name} 的 task 需要 onnx 套件") from e
    model = onnx.load(str(path), load_external_data=False)
    props = {p.key: p.value for p in model.metadata_props}
    task = props.get("task")
    if task not in KNOWN_TASKS:
        raise YoloTaskError(f"{path.name} 的 metadata 沒有可用的 task：{task!r}")
    return task


def yolo_task(weights: Union[str, Path]) -> Optional[str]:
    """回傳要傳給 `YOLO(weights, task=...)` 的 task；None 表示交給 ultralytics。"""
    path = Path(weights)
    suffix = path.suffix.lower()
    if suffix == ".engine":
        return _engine_task(path)
    if suffix == ".onnx":
        return _onnx_task(path)
    return None
