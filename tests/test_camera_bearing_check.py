"""tools/analysis/camera_bearing_check.py：合成 per_frame.csv 由專案的換算函式產生。"""
import csv
import json
import math
import random
from pathlib import Path

import pytest

from follow.geometry import CameraExtrinsics, camera_point_to_body
from follow.runner import CSV_FIELDS
from tools.analysis import camera_bearing_check as B
from tools.analysis.camera_mount_check import D435_COLOR as I, body_point_to_pixel

EXPECT = "2.0,1.2,1.5L,1.5R,0.9"
HIP = 0.9


def measure(x, y, true: CameraExtrinsics, cfg: CameraExtrinsics, rng, noise=0.0):
    """真實位置 → 管線的 (距離, 方位角°)：相機照真實外參看到，管線用設定值換算。"""
    u, v, z = body_point_to_pixel(x, y, HIP, true)
    z += rng.gauss(0.0, noise) if noise else 0.0
    bx, by = camera_point_to_body(u, v, z, I.fx, I.fy, I.ppx, I.ppy, cfg)
    return math.hypot(bx, by), math.degrees(math.atan2(by, bx))


def make_row(t, frame, state, d=None, b=None, score=None, reason=""):
    row = {k: "" for k in CSV_FIELDS}
    row.update(t_rel_s=f"{t:.4f}", frame_number=frame, state=state, target_id="1" if state != "IDLE" else "",
               reid_reason=reason)
    if d is not None:
        row.update(distance_m=f"{d:.4f}", bearing_follow_deg=f"{b:.4f}")
    if score is not None:
        row["reid_score"] = f"{score:.4f}"
    return row


def build_run(tmp_path, true, cfg, *, noise=0.01, stations=None, enroll=True, seed=7, walk_s=2.0, dt=1 / 15,
              meta_extra=None, between_state="FOLLOWING", boxes=None):
    """stations：[(前方 x, 橫向 y, 站幾秒, 狀態)]；站點之間走動，距離與方位角明顯變化。"""
    rng = random.Random(seed)
    if stations is None:
        stations = [(2.0, 0.0, 6.0, "FOLLOWING"), (1.2, 0.0, 6.0, "FOLLOWING"), (1.5, 0.5, 6.0, "FOLLOWING"),
                    (1.5, -0.5, 6.0, "FOLLOWING"), (0.9, 0.0, 6.0, "FOLLOWING")]
    rows, t, frame = [], 0.0, 0
    box_rows = []

    def add(x, y, state, score=None, reason=""):
        nonlocal t, frame
        d, b = measure(x, y, true, cfg, rng, noise) if state != "IDLE" else (None, None)
        rows.append(make_row(t, frame, state, d, b, score, reason))
        if boxes is not None and state != "IDLE":
            box_rows.append((frame, boxes(x, y)))
        t += dt
        frame += 2

    for _ in range(30):
        add(0, 0, "IDLE")
    prev = (3.0, 0.0)
    if enroll:
        for _ in range(int(8.0 / dt)):
            add(3.0, 0.0, "ENROLLING")
    for x, y, secs, state in stations:
        for k in range(int(walk_s / dt)):                   # 走到下一個站點
            a = (k + 1) / (walk_s / dt)
            add(prev[0] + (x - prev[0]) * a, prev[1] + (y - prev[1]) * a, between_state)
        for _ in range(int(secs / dt)):
            add(x, y, state, score=0.9)
        prev = (x, y)
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    with open(run / "per_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    meta = {"config": {"camera_pitch_deg": cfg.pitch_deg, "camera_height_m": cfg.height_m,
                       "camera_forward_m": cfg.forward_m, "camera_lateral_m": cfg.lateral_m,
                       "camera_yaw_deg": cfg.yaw_deg}, "dry_cmd": True}
    meta.update(meta_extra or {})
    (run / "meta.json").write_text(json.dumps(meta))
    if boxes is not None:
        with open(run / "camera_frames.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "frame_number", "t_rel_s", "persons"])
            for i, (fn, top) in enumerate(box_rows):
                w.writerow([i, fn, 0.0, f"1:100.0:{top}:300.0:700.0"])
    return run


def mounts(yaw_err=3.0, lat_err=0.08, cfg_yaw=0.0, cfg_lat=0.07):
    """真實外參 = 設定值 + 誤差。"""
    cfg = CameraExtrinsics(pitch_deg=30.0, height_m=0.18, forward_m=-0.064, lateral_m=cfg_lat, yaw_deg=cfg_yaw)
    true = CameraExtrinsics(pitch_deg=30.0, height_m=0.18, forward_m=-0.064, lateral_m=cfg_lat + lat_err,
                            yaw_deg=cfg_yaw + yaw_err)
    return true, cfg


@pytest.mark.parametrize("yaw_err,lat_err", [(3.0, 0.08), (-3.0, 0.08), (3.0, -0.08), (-3.0, -0.08), (0.0, 0.0)])
def test_recovers_yaw_and_lateral_errors(tmp_path, yaw_err, lat_err):
    true, cfg = mounts(yaw_err, lat_err)
    r = B.analyze_run(build_run(tmp_path, true, cfg), EXPECT)
    assert r["matches"] is not None, r["warnings"]
    s = r["suggestion"]
    assert s["yaw_new_deg"] == pytest.approx(true.yaw_deg, abs=0.5)
    assert s["lateral_new_m"] == pytest.approx(true.lateral_m, abs=0.02)


def test_applying_suggestion_removes_error(tmp_path):
    """照建議改完再跑一次，中線方位角要回到 ±1° 內：這條驗證的是正負號。"""
    true, cfg = mounts(3.0, 0.08, cfg_yaw=1.0, cfg_lat=-0.02)
    s = B.analyze_run(build_run(tmp_path, true, cfg), EXPECT)["suggestion"]
    fixed = CameraExtrinsics(pitch_deg=30.0, height_m=0.18, forward_m=-0.064, lateral_m=s["lateral_new_m"],
                             yaw_deg=s["yaw_new_deg"])
    r = B.analyze_run(build_run(tmp_path, true, fixed), EXPECT)
    for m in r["matches"]:
        if m["expect"].is_center:
            assert abs(m["segment"].bearing_deg) < 1.0


def test_camera_turned_left_reads_as_target_right_and_suggests_positive_yaw(tmp_path):
    true, cfg = mounts(3.0, 0.0, cfg_lat=0.0)
    r = B.analyze_run(build_run(tmp_path, true, cfg), EXPECT)
    center = [m for m in r["matches"] if m["expect"].is_center]
    assert all(m["segment"].bearing_deg < 0 for m in center)
    assert r["suggestion"]["yaw_fix_deg"] > 0


def test_verdicts_pass_when_calibrated(tmp_path):
    true, cfg = mounts(0.0, 0.0)
    r = B.analyze_run(build_run(tmp_path, true, cfg, noise=0.005), EXPECT)
    assert r["verdicts"] and all(ok for _, ok, _ in r["verdicts"]), r["verdicts"]
    text = B.render(r)
    assert "【判定】" in text and "不過" not in text


def test_verdicts_fail_on_big_yaw_error(tmp_path):
    true, cfg = mounts(6.0, 0.0)
    r = B.analyze_run(build_run(tmp_path, true, cfg), EXPECT)
    failed = [name for name, ok, _ in r["verdicts"] if not ok]
    assert any("中線方位角" in n for n in failed) and any("1.5L" in n or "1.5R" in n for n in failed)


def test_enroll_segment_not_matched_but_listed(tmp_path):
    true, cfg = mounts(0.0, 0.0)
    r = B.analyze_run(build_run(tmp_path, true, cfg), EXPECT)
    assert len(r["segments"]) == 6 and r["segments"][0].label.startswith("建檔段")
    assert r["matches"][0]["segment"] is r["segments"][1]
    assert "建檔段" in B.render(r)


def test_far_segment_after_enrolling_also_dropped(tmp_path):
    """建檔完還在 3.0 m 站一下（狀態已經是 FOLLOWING）也要標成建檔段。"""
    true, cfg = mounts(0.0, 0.0)
    stations = [(3.0, 0.0, 5.0, "FOLLOWING"), (2.0, 0.0, 6.0, "FOLLOWING"), (1.2, 0.0, 6.0, "FOLLOWING"),
                (1.5, 0.5, 6.0, "FOLLOWING"), (1.5, -0.5, 6.0, "FOLLOWING"), (0.9, 0.0, 6.0, "FOLLOWING")]
    r = B.analyze_run(build_run(tmp_path, true, cfg, stations=stations, enroll=False), EXPECT)
    assert r["matches"] is not None and r["segments"][0].label.startswith("建檔段")


def test_missing_stations_marked_not_forced(tmp_path):
    """站定段比站點少：照距離與方位角配，配不到的標成沒切到。"""
    true, cfg = mounts(3.0, 0.08)
    stations = [(2.0, 0.0, 6.0, "FOLLOWING"), (1.2, 0.0, 6.0, "FOLLOWING"), (1.5, 0.5, 6.0, "FOLLOWING")]
    r = B.analyze_run(build_run(tmp_path, true, cfg, stations=stations), EXPECT)
    assert [m["expect"].text for m in r["matches"]] == ["2.0", "1.2", "1.5L"]
    assert [e.text for e in r["unmatched"]] == ["1.5R", "0.9"]
    assert r["suggestion"] is not None
    text = B.render(r)
    assert "1.5R、0.9 沒切到" in text and "| 0.9 | 沒切到 |" in text
    assert ("1.5R 有切到站定段", False, "沒切到") in r["verdicts"]


def test_extra_segment_in_middle_is_unmatched_not_shifting_others(tmp_path):
    """多出來的段在中間：標成未配對，後面的站點不錯位。"""
    true, cfg = mounts(0.0, 0.0)
    stations = [(2.0, 0.0, 6.0, "FOLLOWING"), (1.0, 0.8, 6.0, "FOLLOWING"), (1.2, 0.0, 6.0, "FOLLOWING"),
                (1.5, 0.5, 6.0, "FOLLOWING"), (1.5, -0.5, 6.0, "FOLLOWING"), (0.9, 0.0, 6.0, "FOLLOWING")]
    r = B.analyze_run(build_run(tmp_path, true, cfg, stations=stations, enroll=False), EXPECT)
    assert [m["expect"].text for m in r["matches"]] == ["2.0", "1.2", "1.5L", "1.5R", "0.9"]
    assert r["unmatched"] == [] and r["segments"][1].label == "未配對"


def test_164538_shape_enroll_counted_and_side_points_missing(tmp_path):
    """站定段數量剛好等於站點數（建檔段＋路過 1.5 m 中線），舊版會整體錯位。"""
    true, cfg = mounts(0.0, 0.0)
    stations = [(2.0, 0.0, 6.0, "FOLLOWING"), (1.2, 0.0, 6.0, "FOLLOWING"), (1.5, 0.0, 6.0, "FOLLOWING"),
                (0.9, 0.0, 6.0, "FOLLOWING")]
    r = B.analyze_run(build_run(tmp_path, true, cfg, stations=stations), EXPECT)
    assert len(r["segments"]) == len(B.parse_expect(EXPECT))
    assert r["segments"][0].label.startswith("建檔段")
    assert [m["expect"].text for m in r["matches"]] == ["2.0", "1.2", "0.9"]
    assert [e.text for e in r["unmatched"]] == ["1.5L", "1.5R"]
    assert r["segments"][3].label == "未配對"


def test_match_keeps_time_order(tmp_path):
    """站的順序和 --expect 相反時，不能為了多配而打亂時間順序。"""
    true, cfg = mounts(0.0, 0.0)
    stations = [(0.9, 0.0, 6.0, "FOLLOWING"), (2.0, 0.0, 6.0, "FOLLOWING")]
    r = B.analyze_run(build_run(tmp_path, true, cfg, stations=stations), "2.0,0.9")
    assert len(r["matches"]) == 1
    assert len(r["unmatched"]) == 1


def test_match_gate_rejects_far_segments():
    seg = B.Segment(0, 1, 0.0, 1.0, 10, 3.0, 0.0, 0.0, {}, None, 0, None, "")
    assert B._match_cost(seg, B.Expect("2.0", 2.0, "C"), 0.5) is None
    near = B.Segment(0, 1, 0.0, 1.0, 10, 2.1, 1.0, 0.0, {}, None, 0, None, "")
    assert B._match_cost(near, B.Expect("2.0", 2.0, "C"), 0.5) == pytest.approx(0.1 / 0.5 + 1.0 / 12.0)
    side = B.Segment(0, 1, 0.0, 1.0, 10, 1.55, -0.7, 0.0, {}, None, 0, None, "")
    assert B._match_cost(side, B.Expect("1.5L", 1.5, "L"), 0.5) is None
    assert B._match_cost(side, B.Expect("1.5R", 1.5, "R"), 0.5) is None


def test_no_segments_all_unmatched(tmp_path):
    true, cfg = mounts(0.0, 0.0)
    r = B.analyze_run(build_run(tmp_path, true, cfg, stations=[]), EXPECT)
    assert r["matches"] == [] and len(r["unmatched"]) == 5 and r["suggestion"] is None
    assert "沒切到" in B.render(r)


def test_csv_with_trailing_nul_is_read_with_warning(tmp_path, capsys):
    true, cfg = mounts(0.0, 0.0)
    run = build_run(tmp_path, true, cfg)
    clean = B.analyze_run(run, EXPECT)
    capsys.readouterr()
    p = run / "per_frame.csv"
    p.write_bytes(p.read_bytes() + b"\0" * 1500)
    r = B.analyze_run(run, EXPECT)
    assert "NUL" in capsys.readouterr().err
    assert len(r["frames"]) == len(clean["frames"])
    assert [m["expect"].text for m in r["matches"]] == [m["expect"].text for m in clean["matches"]]


def test_single_center_segment_estimates_yaw_only(tmp_path):
    true, cfg = mounts(3.0, 0.0, cfg_lat=0.0)
    stations = [(2.0, 0.0, 6.0, "FOLLOWING"), (1.5, 0.5, 6.0, "FOLLOWING"), (1.5, -0.5, 6.0, "FOLLOWING")]
    r = B.analyze_run(build_run(tmp_path, true, cfg, stations=stations), "2.0,1.5L,1.5R")
    assert r["fit"]["lateral_estimated"] is False and r["suggestion"]["lateral_new_m"] is None
    assert r["suggestion"]["yaw_fix_deg"] == pytest.approx(3.0, abs=0.5)
    text = B.render(r)
    assert "只估偏航" in text and "CAMERA_LATERAL_M=" not in text.split("【外參修正】")[1]


def test_two_center_points_too_close_is_not_fitted():
    fit = B.fit_center_line([(1.5, 0.1), (1.7, 0.12)])
    assert fit["lateral_estimated"] is False


def test_fit_center_line_exact():
    fit = B.fit_center_line([(d, 0.08 + 0.05 * d) for d in (0.9, 1.2, 2.0)])
    assert fit["lateral_err_m"] == pytest.approx(0.08) and fit["yaw_err_rad"] == pytest.approx(0.05)
    s = B.suggest(fit, 1.0, 0.07)
    assert s["yaw_new_deg"] == pytest.approx(1.0 - math.degrees(0.05))
    assert s["lateral_new_m"] == pytest.approx(0.07 - 0.08)


def test_side_marks_use_slant_distance_and_theory():
    assert B.theoretical_bearing_deg(B.Expect("1.5L", 1.5, "L"), 0.5) == pytest.approx(18.43, abs=0.01)
    assert B.theoretical_bearing_deg(B.Expect("1.5R", 1.5, "R"), 0.5) == pytest.approx(-18.43, abs=0.01)


def test_side_distance_error_uses_slant(tmp_path):
    true, cfg = mounts(0.0, 0.0)
    r = B.analyze_run(build_run(tmp_path, true, cfg, noise=0.0), EXPECT)
    left = next(m for m in r["matches"] if m["expect"].text == "1.5L")
    assert left["tape_m"] == pytest.approx(math.hypot(1.5, 0.5))
    assert abs(left["distance_err_m"]) < 0.01


def test_parse_expect():
    got = B.parse_expect("2.0, 1.5l,1.5R")
    assert [(e.distance_m, e.side) for e in got] == [(2.0, "C"), (1.5, "L"), (1.5, "R")]
    with pytest.raises(ValueError, match="看不懂"):
        B.parse_expect("abc")


def test_merges_flicker_inside_one_station(tmp_path):
    """同一站中間跳一下（標準差破門檻）只算一段。"""
    rows = []
    for i in range(150):
        t = i / 15
        d = 1.5 + (0.6 if i == 70 else 0.0)
        rows.append(B.Frame(t, i, "FOLLOWING", "1", d, 0.0, None, ""))
    segs = B.find_segments(rows, 3.0)
    assert len(segs) == 1 and segs[0].frames >= 140


def test_gap_splits_segments():
    frames = [B.Frame(i / 15, i, "FOLLOWING", "1", 1.5, 0.0, None, "") for i in range(60)]
    frames += [B.Frame(4 + i / 15, 60 + i, "LOST", "1", None, None, None, "") for i in range(60)]
    frames += [B.Frame(8 + i / 15, 120 + i, "FOLLOWING", "1", 1.5, 0.0, None, "") for i in range(60)]
    assert len(B.find_still_runs(frames, 3.0)) == 2


def test_lost_between_stations_counts_against_near_mark(tmp_path):
    """站定段切不進 LOST 幀（沒有距離）：0.9 m 站到一半跟丟要算進「沒有跟丟」這一項。"""
    true, cfg = mounts(0.0, 0.0)
    r0 = build_run(tmp_path, true, cfg)
    with open(r0 / "per_frame.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    t_last = float(rows[-1]["t_rel_s"])
    for k in range(30):
        rows.append(make_row(t_last + (k + 1) / 15, 100000 + k, "LOST"))
    with open(r0 / "per_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    r = B.analyze_run(r0, EXPECT)
    near = next(v for v in r["verdicts"] if v[0].startswith("0.9 m 沒有跟丟"))
    assert near[1] is False and "30" in near[2]


def test_head_cut_from_bbox(tmp_path):
    true, cfg = mounts(0.0, 0.0)
    run = build_run(tmp_path, true, cfg, boxes=lambda x, y: 0.0 if x < 1.0 else 50.0)
    r = B.analyze_run(run, EXPECT)
    seg = {m["expect"].text: m["segment"] for m in r["matches"]}
    assert seg["0.9"].head_cut is True and seg["2.0"].head_cut is False
    assert "貼齊" in B.render(r)


def test_head_cut_without_boxes_is_reported_as_unknown(tmp_path):
    true, cfg = mounts(0.0, 0.0)
    r = B.analyze_run(build_run(tmp_path, true, cfg), EXPECT)
    assert r["segments"][1].head_cut is None
    assert "--save-video" in B.render(r)


def test_identity_extrinsics_warns(tmp_path):
    true, cfg = mounts(0.0, 0.0, cfg_lat=0.0)
    run = build_run(tmp_path, true, cfg, meta_extra={"config": {"camera_pitch_deg": 0.0, "camera_yaw_deg": 0.0,
                                                                "camera_lateral_m": 0.0, "camera_forward_m": 0.0}})
    assert any("全是 0" in w for w in B.analyze_run(run, EXPECT)["warnings"])


def test_missing_files(tmp_path, capsys):
    assert B.main([str(tmp_path)]) == 2
    assert "per_frame.csv" in capsys.readouterr().err
    (tmp_path / "per_frame.csv").write_text("a,b\n1,2\n")
    assert B.main([str(tmp_path)]) == 2
    assert "缺少欄位" in capsys.readouterr().err


def test_no_expect_lists_segments_only(tmp_path, capsys):
    true, cfg = mounts(3.0, 0.08)
    assert B.main([str(build_run(tmp_path, true, cfg))]) == 0
    out = capsys.readouterr().out
    assert "【站定段】" in out and "【外參修正】" not in out and "【判定】" not in out


def test_implausible_distance_withholds_suggestion(tmp_path):
    """站定段數量剛好對上、但其實不是照流程站的（例如車子在動的舊場次）：不能給修正建議。"""
    true, cfg = mounts(3.0, 0.08)
    stations = [(3.2, 0.0, 6.0, "FOLLOWING"), (3.5, 0.0, 6.0, "FOLLOWING"), (1.8, 0.0, 6.0, "FOLLOWING"),
                (1.8, -0.4, 6.0, "FOLLOWING"), (1.2, 0.0, 6.0, "FOLLOWING")]
    r = B.analyze_run(build_run(tmp_path, true, cfg, stations=stations, enroll=False), EXPECT)
    assert r["matches"] is not None and r["suggestion"] is None
    text = B.render(r)
    assert "配錯" in text and "【外參修正】" not in text


def test_not_dry_run_is_noted(tmp_path):
    true, cfg = mounts(0.0, 0.0)
    run = build_run(tmp_path, true, cfg, meta_extra={"dry_cmd": False})
    assert any("不是 --dry-cmd" in w for w in B.analyze_run(run, EXPECT)["warnings"])


def test_state_text_includes_verify_deferred():
    frames = [B.Frame(i / 15, i, "FOLLOWING", "1", 1.5, 0.0, 0.9, "QUALITY_DEFERRED" if i % 2 else "NOT_DUE")
              for i in range(60)]
    seg = B.find_segments(frames, 3.0)[0]
    assert seg.verify_deferred == 30
    assert "FOLLOWING 100%" in B._state_text(seg) and "驗證延後 50%" in B._state_text(seg)
