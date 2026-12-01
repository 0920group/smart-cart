"""tools/analysis/final_review.py 的純函式：CDR 解析、對齊、區段、建檔嘗試、卡住原因分類。"""
import json
import math
import struct

from tools.analysis import final_review as fr


def _twist(lx, az):
    return b"\x00\x01\x00\x00" + struct.pack("<6d", lx, 0, 0, 0, 0, az)


def _odom(x, y, yaw, v, w):
    hdr = b"\x00\x01\x00\x00" + struct.pack("<iI", 1, 2) + struct.pack("<I", 5) + b"odom\0"
    hdr += b"\0" * ((4 - (len(hdr) - 4) % 4) % 4)
    hdr += struct.pack("<I", 3) + b"bf\0"
    hdr += b"\0" * ((8 - (len(hdr) - 4) % 8) % 8)
    pose = struct.pack("<7d", x, y, 0, 0, 0, math.sin(yaw / 2), math.cos(yaw / 2)) + struct.pack("<36d", *([0.0] * 36))
    return hdr + pose + struct.pack("<6d", v, 0, 0, 0, 0, w)


def test_odom_from_cdr_round_trip():
    x, y, yaw, v, w = fr.odom_from_cdr(_odom(1.5, -2.0, 0.7, 0.12, -0.3))
    assert (round(x, 6), round(y, 6), round(yaw, 6), round(v, 6), round(w, 6)) == (1.5, -2.0, 0.7, 0.12, -0.3)


def test_status_from_cdr():
    txt = json.dumps({"action": "slow", "nearest_front_m": 0.4}).encode() + b"\0"
    blob = b"\x00\x01\x00\x00" + struct.pack("<I", len(txt)) + txt
    assert fr.status_from_cdr(blob)["action"] == "slow"


def test_align_offset_uses_unique_values():
    rows = [{"sent_linear": f"{0.1 + i / 100:.6f}", "sent_angular": "0.1", "t_mono": str(10 + i)} for i in range(5)]
    twists = [(1000.0 + 10 + i, _twist(0.1 + i / 100, 0.1)) for i in range(5)]
    al = fr.align_offset(rows, twists)
    assert al["matched"] == 5 and abs(al["offset"] - 1000.0) < 1e-6


def test_footprint_gap():
    assert fr.footprint_gap(0.0, 0.0) == 0.0                     # 車內
    assert abs(fr.footprint_gap(0.39, 0.0) - 0.30) < 1e-9        # 前緣 0.09
    assert abs(fr.footprint_gap(0.0, 0.26) - 0.10) < 1e-9        # 半寬 0.16
    assert abs(fr.footprint_gap(-0.375, 0.0) - 0.10) < 1e-9      # 後緣 0.275


def test_segments():
    segs = fr.segments([(0, "a"), (1, "a"), (2, "b"), (3, "a")], 4)
    assert [(g["label"], g["t0"], g["t1"]) for g in segs] == [("a", 0, 1), ("b", 2, 2), ("a", 3, 4)]


def _row(t, state="FOLLOWING", tr="", ev="", d="1.5", ids="1", req="0", ov="0"):
    return {"t_rel_s": str(t), "state": state, "transition": tr, "events": ev, "distance_m": d, "bearing_follow_deg": "1.0",
            "track_ids": ids, "target_id": "1", "c_req_linear": req, "c_odom_linear": ov}


def test_enroll_attempts_abort_and_done():
    rows = [_row(1, "ENROLLING", "IDLE->ENROLLING:BIND_SUCCESS"),
            _row(2, "ENROLLING", ev="ENROLL_SKIP truncated track 1", ids="1 2"),
            _row(3, "IDLE", "ENROLLING->IDLE:ENROLL_ABORT", "ENROLL_ABORT overlap (front=1 side=0 back=0 skipped=1)"),
            _row(5, "ENROLLING", "IDLE->ENROLLING:BIND_SUCCESS"),
            _row(11, "FOLLOWING", "ENROLLING->FOLLOWING:ENROLL_DONE", "ENROLL_DONE front=4 side=0 back=2 skipped=0")]
    a = fr.enroll_attempts(rows)
    assert [x["result"] for x in a] == ["ENROLL_ABORT", "ENROLL_DONE"]
    assert a[0]["ids"] == ["1", "2"] and a[0]["skips"] == {"truncated": 1} and a[0]["dur_s"] == 2
    assert a[1]["idle_before_s"] == 2


def test_stall_causes_classifies_guard_vs_close():
    rows = [_row(0, req="0.15", ov="0.0"), _row(1, req="0.15", ov="0.0"), _row(2, req="0.0", ov="0.0"),
            _row(3, "LOST", req="0.0", ov="0.0"), _row(4, req="0.1", ov="0.1")]
    c = fr.stall_causes(rows, 0, 10)
    assert c["要求前進但車不動（守門壓速）"] == 1 and c["人太近，跟隨程式沒要前進"] == 1
    assert c["非跟隨狀態（LOST 等）"] == 1 and c["車在動"] == 1
