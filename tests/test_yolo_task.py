"""recognition/yolo_task.py：.engine／.onnx 的 task 讀檔內 metadata，不靠檔名。

`basket_seg_s_balanced_best.engine` 檔名是底線 `_seg`，ultralytics
猜成 detect，engine replay 第一幀 `KeyError: 17`。
"""

import json

import pytest

from recognition.yolo_task import YoloTaskError, yolo_task


def _engine(path, meta, body=b"\x00" * 64):
    raw = json.dumps(meta).encode("utf-8") if not isinstance(meta, bytes) else meta
    path.write_bytes(len(raw).to_bytes(4, "little", signed=True) + raw + body)
    return path


def test_engine_with_underscore_seg_name_reads_segment(tmp_path):
    """檔名不含 `-seg` 也要讀成 segment（當天出事的檔名）。"""
    p = _engine(tmp_path / "basket_seg_s_balanced_best.engine",
                {"task": "segment", "names": {"0": "hand", "1": "product"}})
    assert yolo_task(p) == "segment"


def test_engine_task_comes_from_metadata_not_name(tmp_path):
    p = _engine(tmp_path / "model-seg.engine", {"task": "detect"})
    assert yolo_task(p) == "detect"


def test_engine_suffix_case_insensitive(tmp_path):
    p = _engine(tmp_path / "w.ENGINE", {"task": "segment"})
    assert yolo_task(str(p)) == "segment"


def test_engine_without_metadata_raises(tmp_path):
    """沒有 metadata 的 engine 不能退回猜檔名，那正是出事的路徑。"""
    p = tmp_path / "raw.engine"
    p.write_bytes(b"\xff\xff\xff\x7f" + b"\x00" * 32)
    with pytest.raises(YoloTaskError, match="metadata"):
        yolo_task(p)


def test_engine_with_garbage_json_raises(tmp_path):
    p = _engine(tmp_path / "bad.engine", b"not json at all")
    with pytest.raises(YoloTaskError):
        yolo_task(p)


@pytest.mark.parametrize("meta", [{"names": {"0": "a"}}, {"task": "segmentation"}, ["segment"]])
def test_engine_without_usable_task_raises(tmp_path, meta):
    p = _engine(tmp_path / "w.engine", meta)
    with pytest.raises(YoloTaskError, match="task"):
        yolo_task(p)


@pytest.mark.parametrize("name", ["best.pt", "basket_seg_s_balanced_best.pt", "w.torchscript"])
def test_other_formats_left_to_ultralytics(tmp_path, name):
    """.pt 的 task 在 checkpoint 裡，ultralytics 讀得到；不用打開檔案。"""
    assert yolo_task(tmp_path / name) is None


def test_onnx_reads_metadata_props(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
    model = helper.make_model(graph)
    helper.set_model_props(model, {"task": "segment", "names": "{0: 'hand'}"})
    p = tmp_path / "basket_seg_s.onnx"
    onnx.save(model, str(p))
    assert yolo_task(p) == "segment"
