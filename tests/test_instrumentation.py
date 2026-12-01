"""
量測儀表的測試。

這批程式碼明天要扛一整天的資料收集，而它的失敗模式多半是靜默的：欄位漏寫、
ack 對不回去、比率算錯。那些在現場看不出來，回來整理資料時才發現，
但那時候商品、光線與操作者都已經散了，重測等於重來一天。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from instrumentation import (
    Recorder, TrialBook, build_manifest, new_event_id,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


def read(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── Recorder ─────────────────────────────────────────────────────────────────

def test_frame_row_only_written_after_frame_done(tmp_path):
    """frame() 只暫存；沒有 frame_done() 就不該有列，否則 loop_ms 會永遠是空的。"""
    rec = Recorder(str(tmp_path))
    rec.frame(frame_id=1, yolo_ms=10.0)
    assert read(tmp_path / "frames.csv") == []

    rec.frame_done(loop_ms=33.3, fps_instant=30.0)
    rec.close()
    rows = read(tmp_path / "frames.csv")
    assert len(rows) == 1
    assert rows[0]["frame_id"] == "1"
    assert rows[0]["loop_ms"] == "33.3"
    assert rows[0]["fps_instant"] == "30.0"


def test_frame_done_without_pending_is_noop(tmp_path):
    """process_frame 拋例外的那一幀沒有計時可寫，收尾不該補出一列假資料。"""
    rec = Recorder(str(tmp_path))
    rec.frame_done(loop_ms=1.0, fps_instant=1.0)
    rec.close()
    assert read(tmp_path / "frames.csv") == []


def test_ack_computes_end_to_end_from_matching_emit(tmp_path):
    rec = Recorder(str(tmp_path))
    eid = new_event_id()
    rec.emit(event_id=eid, emit_ts=1000.0, label="milk")
    rec.ack(event_id=eid, ack_ts=1000.25, added=1,
            backend_recv_ts=1000.10, backend_db_done_ts=1000.15)
    rec.close()

    ack = read(tmp_path / "acks.csv")[0]
    assert ack["event_id"] == eid
    assert float(ack["end_to_end_ms"]) == pytest.approx(250.0, abs=1e-6)
    assert float(ack["backend_handler_ms"]) == pytest.approx(50.0, abs=1e-6)


def test_ack_for_unknown_event_leaves_end_to_end_blank(tmp_path):
    """對不到送出紀錄時要留空，不能填 0——0 會被當成「延遲極低」算進分位數。"""
    rec = Recorder(str(tmp_path))
    rec.ack(event_id="nope", ack_ts=5.0, added=1)
    rec.close()
    assert read(tmp_path / "acks.csv")[0]["end_to_end_ms"] == ""


def test_suppressed_emit_is_not_counted_as_awaiting_ack(tmp_path):
    """被去重抑制的那筆根本沒送出，不該在收尾時報成訊號遺失。"""
    rec = Recorder(str(tmp_path))
    rec.emit(event_id="a", emit_ts=1.0, expect_ack=False, suppressed=1)
    rec.emit(event_id="b", emit_ts=2.0, suppressed=0)
    assert rec.unacked() == 1
    rec.ack(event_id="b", ack_ts=2.1, added=1)
    assert rec.unacked() == 0
    rec.close()


def test_manifest_hashes_onnx_external_weights(tmp_path):
    """
    ONNX 權重外置時只雜湊主檔等於沒雜湊——換掉 .data 指紋完全不變。
    本專案的 dinov2_base.onnx 正是這種結構。
    """
    model = tmp_path / "m.onnx"
    model.write_bytes(b"graph-only")
    (tmp_path / "m.onnx.data").write_bytes(b"the-actual-weights")

    m = build_manifest(params={}, artifacts={"dinov2": str(model)})
    assert m["artifacts"]["dinov2"]["sha256"]
    ext = m["artifacts"]["dinov2__external_data"]
    assert ext["exists"] and ext["bytes"] == len(b"the-actual-weights")
    assert ext["sha256"] != m["artifacts"]["dinov2"]["sha256"]


def test_manifest_records_missing_artifact_rather_than_failing(tmp_path):
    """缺檔本身就是要記錄的事實，不該讓整場測試起不來。"""
    m = build_manifest(params={}, artifacts={"gone": str(tmp_path / "nope.pt")})
    assert m["artifacts"]["gone"] == {
        "path": str(tmp_path / "nope.pt"), "exists": False,
        "sha256": None, "bytes": None, "mtime": None}


def test_update_manifest_merges_into_existing_file(tmp_path):
    rec = Recorder(str(tmp_path))
    rec.write_manifest({"params": {"threshold": 0.7}})
    rec.update_manifest(camera={"width": 1280})
    data = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert data["params"]["threshold"] == 0.7
    assert data["camera"]["width"] == 1280
    rec.close()


# ── TrialBook ────────────────────────────────────────────────────────────────

def write_plan(path: Path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(TrialBook.FIELDS))
        w.writeheader()
        w.writerows(rows)


def test_trialbook_starts_before_first_trial(tmp_path):
    """
    暖機階段拍到的東西不屬於任何一筆測試。起點若是第 0 筆，
    開機到操作者就緒之間的雜訊會被記到第一筆商品頭上。
    """
    plan = tmp_path / "p.csv"
    write_plan(plan, [{"trial_id": "T0001", "ground_truth": "milk",
                       "kind": "known", "condition": "normal",
                       "angle": "front", "note": ""}])
    book = TrialBook.load(str(plan))
    assert book.current() is None
    assert book.fields_for_row()["trial_id"] == ""

    assert book.advance()["trial_id"] == "T0001"
    assert book.fields_for_row() == {"trial_id": "T0001", "ground_truth": "milk",
                                     "kind": "known", "condition": "normal",
                                     "angle": "front"}
    assert book.advance() is None          # 清單跑完
    assert book.current() is None


def test_trialbook_rejects_plan_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("trial_id,ground_truth\nT1,milk\n", encoding="utf-8")
    with pytest.raises(ValueError, match="缺少欄位"):
        TrialBook.load(str(bad))


# ── 統計 ─────────────────────────────────────────────────────────────────────




# ── 場次判定 ─────────────────────────────────────────────────────────────────

def plan_row(tid, truth, kind="known", cond="normal", angle="front"):
    return {"trial_id": tid, "ground_truth": truth, "kind": kind,
            "condition": cond, "angle": angle, "note": ""}


def emit_row(tid, eid, label, suppressed="0"):
    return {"trial_id": tid, "event_id": eid, "label": label,
            "suppressed": suppressed, "best_similarity": "0.9"}





# ── GPU provider 防呆 ────────────────────────────────────────────────────────

def test_warns_when_only_cpu_provider(monkeypatch, capsys):
    """
    宿主機收資料是最容易犯又最難察覺的錯：管線照跑，只是慢 14 倍，
    終端機上看不出異常，回來才發現整批延遲數字沒有意義。
    """
    import instrumentation as ins
    monkeypatch.setattr(ins, "_ort_providers", lambda: ["CPUExecutionProvider"])
    assert ins.warn_if_cpu_only() is True
    assert "沒有 GPU provider" in capsys.readouterr().out


def test_silent_when_gpu_provider_present(monkeypatch, capsys):
    import instrumentation as ins
    monkeypatch.setattr(ins, "_ort_providers",
                        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert ins.warn_if_cpu_only() is False
    assert capsys.readouterr().out == ""


def test_tensorrt_provider_also_counts_as_gpu(monkeypatch):
    import instrumentation as ins
    monkeypatch.setattr(ins, "_ort_providers",
                        lambda: ["TensorrtExecutionProvider", "CPUExecutionProvider"])
    assert ins.warn_if_cpu_only() is False


def test_unknown_provider_list_does_not_claim_cpu_only(monkeypatch, capsys):
    """查不到就說查不到，不能當成「有 GPU」而靜默放行。"""
    import instrumentation as ins
    monkeypatch.setattr(ins, "_ort_providers", lambda: None)
    assert ins.warn_if_cpu_only() is False
    assert "無法查詢" in capsys.readouterr().out


# ── session 層級的 provider 判定 ─────────────────────────────────────────────

class _FakeSession:
    def __init__(self, providers): self._p = providers
    def get_providers(self): return list(self._p)


def test_describe_session_reports_gpu_when_cuda_is_active():
    from instrumentation import describe_session
    info = describe_session(_FakeSession(
        ["CUDAExecutionProvider", "CPUExecutionProvider"]))
    assert info["active_providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert info["gpu_active"] is True


def test_describe_session_detects_silent_cpu_fallback():
    """
    ORT 在 CUDA 執行期缺漏時不拋錯、只退回 CPU，然後慢十幾倍。
    build 層級的清單仍會列出 CUDA，所以判定必須看 session 拿到什麼。
    """
    from instrumentation import describe_session, warn_if_session_is_cpu
    info = describe_session(_FakeSession(["CPUExecutionProvider"]))
    assert info["gpu_active"] is False
    assert warn_if_session_is_cpu(info) is True


def test_describe_session_survives_missing_session():
    """拿不到 session 時要記下原因，不能假裝是 GPU。"""
    from instrumentation import describe_session, warn_if_session_is_cpu
    info = describe_session(None)
    assert info["gpu_active"] is None
    assert "error" in info
    assert warn_if_session_is_cpu(info) is False   # 不知道就不要誤報成 CPU


def test_tensorrt_session_counts_as_gpu():
    from instrumentation import describe_session
    info = describe_session(_FakeSession(
        ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]))
    assert info["gpu_active"] is True


# ── replay：場次由片段決定 ───────────────────────────────────────────────────

def test_goto_selects_trial_by_index():
    """replay 時場次不是按鍵推進的，是每段片子綁定一筆。"""
    rows = [plan_row(f"T{i}", "milk") for i in range(1, 4)]
    book = TrialBook(rows)
    assert book.goto(1)["trial_id"] == "T2"
    assert book.fields_for_row()["trial_id"] == "T2"
    assert book.goto(0)["trial_id"] == "T1"      # 可以往回跳


def test_goto_out_of_range_clears_current():
    """越界時要變成「沒有目前場次」，不能靜默留在上一筆而把幀記錯人。"""
    book = TrialBook([plan_row("T1", "milk")])
    assert book.goto(5) is None
    assert book.current() is None
    assert book.fields_for_row()["trial_id"] == ""
    assert book.goto(-1) is None


def test_trialbook_accepts_rows_with_extra_columns():
    """clips.csv 比場次清單多了 clip 等欄位，要能直接拿來建 TrialBook。"""
    rows = [{"trial_id": "T1", "ground_truth": "milk", "kind": "known",
             "condition": "normal", "angle": "side", "note": "",
             "clip": "/tmp/a.avi", "frames": "120"}]
    book = TrialBook(rows)
    assert book.goto(0)["clip"] == "/tmp/a.avi"
    assert book.fields_for_row() == {"trial_id": "T1", "ground_truth": "milk",
                                     "kind": "known", "condition": "normal",
                                     "angle": "side"}


# ── 角度 ─────────────────────────────────────────────────────────────────────

def test_angle_flows_into_every_recorded_row(tmp_path):
    """
    角度要一路帶到 samples/emits，否則事後拆不出「正面 95%／背面 60%」。
    那個拆解正是「同一商品要換五個角度拍」的理由。
    """
    from instrumentation import Recorder
    book = TrialBook([plan_row("T1", "milk", angle="back")])
    book.goto(0)
    fields = book.fields_for_row()
    assert fields["angle"] == "back"

    rec = Recorder(str(tmp_path))
    rec.sample(ts=1.0, frame_id=1, track_id=7, similarity=0.9, **fields)
    rec.emit(event_id="e1", emit_ts=2.0, track_id=7, label="milk", **fields)
    rec.close()

    assert read(tmp_path / "samples.csv")[0]["angle"] == "back"
    assert read(tmp_path / "emits.csv")[0]["angle"] == "back"


def test_overlay_shows_angle_so_operator_knows_which_face_to_present():
    book = TrialBook([plan_row("T1", "milk", angle="tilted")])
    book.goto(0)
    assert "tilted" in book.overlay()
    assert "milk" in book.overlay()
