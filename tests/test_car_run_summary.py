"""tools/analysis/car_run_summary.py：合成的 per_frame.csv／meta.json，含正確與錯誤的轉向正負號。"""
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from follow.runner import CSV_FIELDS
from tools.analysis import car_run_summary as S

REPO = Path(__file__).resolve().parents[1]
W, FX, PPX = 1280, 900.0, 627.0
META = {"color_intrinsics": {"width": W, "height": 720, "fx": FX, "fy": FX, "ppx": PPX, "ppy": 360.0},
        "ros2": {"enabled": True, "max_linear": 0.10, "max_angular": 0.5},
        "config": {"max_linear_ms": 0.22, "max_angular_rads": 1.2},
        "stop_signal": "SIGINT", "interrupted": True, "shutdown_errors": []}


def row(t, state, lin=0.0, ang=0.0, cx=None, events="", dist=None, target_id=None, fn=None):
    r = {k: "" for k in CSV_FIELDS}
    r.update(t_rel_s=f"{t:.4f}", frame_number=fn if fn is not None else int(round(t * 30)), state=state,
             linear_x=f"{lin:.5f}", angular_z=f"{ang:.5f}", events=events)
    if cx is not None:
        # 與 follow/runner.py 的 run() 同一個算式
        r["bearing_atan_deg"] = f"{-math.degrees(math.atan((cx - PPX) / FX)):.4f}"
        r["target_id"] = 1 if target_id is None else target_id
    if dist is not None:
        r["distance_m"] = f"{dist:.4f}"
    return r


def good_rows(n_side=12, wrong_left=0, wrong_right=0):
    rows = [row(0.0, "IDLE"), row(0.5, "IDLE"),
            row(1.0, "ENROLLING", events="BIND track 1"), row(5.0, "ENROLLING"),
            row(9.0, "FOLLOWING", events="ENROLL_DONE front=3 side=1 back=2 skipped=0", cx=640, dist=1.8)]
    t = 9.1
    for k in range(n_side):                       # 目標在左（x 小）：應該左轉，angular_z > 0
        rows.append(row(t, "FOLLOWING", lin=0.08, ang=-0.3 if k < wrong_left else 0.3, cx=300, dist=2.0))
        t += 0.05
    for k in range(n_side):                       # 目標在右：angular_z < 0
        rows.append(row(t, "FOLLOWING", lin=0.08, ang=0.3 if k < wrong_right else -0.3, cx=1000, dist=2.2))
        t += 0.05
    rows.append(row(t, "FOLLOWING", lin=0.1, ang=0.0, cx=650, dist=1.5))   # 偏移 < 10%：不計
    rows.append(row(t + 0.05, "WAITING", lin=0.0, ang=0.2, cx=500, dist=0.6))
    rows.append(row(t + 0.10, "LOST"))
    return rows


def items(summary):
    return {i["no"]: i for i in summary["items"]}


def test_all_pass_with_correct_signs():
    s = S.summarize(good_rows(), META)
    it = items(s)
    assert s["overall"] == "PASS"
    assert it[1]["sequence"] == ["IDLE", "ENROLLING", "FOLLOWING", "WAITING", "LOST"]
    assert it[3]["ENROLL_DONE"] == 1 and it[3]["status"] == "PASS"
    assert it[4]["following_rows"] == 26 and it[4]["linear_x_range"] == [0.0, 0.1]
    assert it[4]["max_linear"] == 0.10 and it[4]["max_linear_source"] == "meta.json ros2.max_linear"
    g = it[8]["groups"]
    assert g["left"] == {"rows": 12, "agree": 12, "rate": 1.0, "status": "PASS"}
    assert g["right"] == {"rows": 12, "agree": 12, "rate": 1.0, "status": "PASS"}
    assert it[9]["all_range_m"] == [0.6, 2.2]


@pytest.mark.parametrize("wrong_left,wrong_right,bad", [(12, 0, "left"), (0, 12, "right"), (2, 0, "left")])
def test_wrong_sign_fails(wrong_left, wrong_right, bad):
    """整組反號（控制器正負號寫反）與零星反號（2/12 = 83% < 95%）都要 FAIL。"""
    s = S.summarize(good_rows(wrong_left=wrong_left, wrong_right=wrong_right), META)
    it8 = items(s)[8]
    assert it8["status"] == "FAIL" and it8["groups"][bad]["status"] == "FAIL"
    assert s["overall"] == "FAIL"


def test_too_few_rows_is_insufficient_not_pass():
    s = S.summarize(good_rows(n_side=9), META)
    it8 = items(s)[8]
    assert it8["status"] == "樣本不足" and it8["rate"] == 1.0
    assert s["overall"] == "樣本不足"


def test_missing_sequence_and_enroll_fail():
    rows = [row(0.0, "IDLE"), row(1.0, "FOLLOWING", lin=0.05, cx=640)]
    it = items(S.summarize(rows, META))
    assert it[1]["status"] == "FAIL" and it[3]["status"] == "FAIL"


def test_safety_checks_fail():
    rows = good_rows()
    rows.append(row(20.0, "FOLLOWING", lin=0.15, ang=0.1, cx=640))      # 超過 0.10
    rows.append(row(20.1, "FOLLOWING", lin=0.05, ang=-0.7, cx=640))     # 超過 0.5
    rows.append(row(20.2, "FOLLOWING", lin=-0.02, cx=640))              # 倒退
    rows.append(row(20.3, "IDLE", ang=0.1))                             # 非 FOLLOWING 卻在轉
    rows.append(row(20.4, "ENROLLING", lin=0.01))                       # 建檔期卻在走
    rows.append(row(20.5, "WAITING", lin=0.03, cx=640))                 # WAITING 前進
    it = items(S.summarize(rows, META))
    assert it[4]["over_max_linear_rows"] == 1 and it[4]["over_max_angular_rows"] == 1
    assert it[4]["status"] == "FAIL"
    assert it[5]["rows"] == 1 and it[5]["status"] == "FAIL"
    assert it[6]["rows"] == 2 and it[6]["status"] == "FAIL"
    assert it[7]["rows"] == 1 and it[7]["status"] == "FAIL"


def test_limit_source_precedence():
    assert S.resolve_limits(META, 0.07, None) == {
        "max_linear": 0.07, "max_linear_source": "命令列",
        "max_angular": 0.5, "max_angular_source": "meta.json ros2.max_angular"}
    no_ros = {"config": {"max_linear_ms": 0.22, "max_angular_rads": 1.2}, "ros2": {"enabled": False}}
    lim = S.resolve_limits(no_ros, None, None)
    assert lim["max_linear"] == 0.22 and lim["max_linear_source"] == "meta.json config.max_linear_ms"


def test_target_cx_inverts_runner_formula():
    for cx in (0.0, 300.0, 627.0, 1279.0):
        assert S.target_cx(row(0, "FOLLOWING", cx=cx), FX, PPX) == pytest.approx(cx, abs=0.05)


def _write_run(tmp_path, rows, meta=META, saved=None):
    with open(tmp_path / "per_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    if saved is not None:
        with open(tmp_path / "camera_frames.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "frame_number", "t_rel_s", "persons"])
            w.writerows(saved)


def test_cli_text_json_and_exit_codes(tmp_path):
    rows = good_rows()
    saved = [[0, rows[6]["frame_number"], rows[6]["t_rel_s"], "1:250.0:10.0:350.0:700.0;4:900:0:1000:500"]]
    _write_run(tmp_path, rows, saved=saved)
    script = REPO / "tools/analysis/car_run_summary.py"
    p = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "[PASS] 8. 轉向正負號" in p.stdout and "總結：PASS" in p.stdout
    p = subprocess.run([sys.executable, str(script), str(tmp_path), "--json", "--max-linear", "0.05"],
                       capture_output=True, text=True)
    assert p.returncode == 1
    js = json.loads(p.stdout)
    it = items(js)
    assert js["overall"] == "FAIL" and it[4]["max_linear_source"] == "命令列"
    assert it[8]["crosscheck_rows"] == 1 and it[8]["crosscheck_max_abs_px"] < 0.1

    _write_run(tmp_path, good_rows(wrong_right=12))
    assert subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True).returncode == 1
    _write_run(tmp_path, good_rows(n_side=3))
    assert subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True).returncode == 3
    assert subprocess.run([sys.executable, str(script), str(tmp_path / "nope")],
                          capture_output=True).returncode == 2


# --- yaw：第 8 項以機器人座標判斷左右；--center-window；--timeline -----------------------
def yaw_meta(yaw):
    m = json.loads(json.dumps(META))
    m["config"]["camera_yaw_deg"] = yaw
    return m


def test_sign_check_uses_robot_frame_when_yaw_nonzero():
    """yaw=+10°：車體中線在影像 640 + 900·tan10° ≈ 799 px。目標在 cx=650（影像中心右邊、中線左邊
    149 px > 128 px 門檻）→ 機器人座標在左、控制器左轉（angular_z > 0），不能被判成反號。"""
    head = good_rows()[:4]
    left = [row(9.0 + k * 0.05, "FOLLOWING", lin=0.05, ang=0.2, cx=650, dist=2.0) for k in range(12)]
    right = [row(10.0 + k * 0.05, "FOLLOWING", lin=0.05, ang=-0.2, cx=1000, dist=2.0) for k in range(12)]
    it8 = items(S.summarize(head + left + right, yaw_meta(10.0)))[8]
    assert it8["reference_x"] == pytest.approx(640 + FX * math.tan(math.radians(10.0)), abs=0.01)
    assert it8["groups"]["left"] == {"rows": 12, "agree": 12, "rate": 1.0, "status": "PASS"}
    assert it8["groups"]["right"]["status"] == "PASS" and it8["status"] == "PASS"
    # 同一組資料若用影像中心當參考線（yaw=0）：cx=650 落在門檻內不計，左邊一組樣本不足
    assert items(S.summarize(head + left + right, META))[8]["groups"]["left"]["rows"] == 0
    # 鏡頭往右偏（yaw=-10）：中線在 481 px，cx=650 是右邊；左轉就是反號
    assert items(S.summarize(head + left + right, yaw_meta(-10.0)))[8]["groups"]["right"]["status"] == "FAIL"


def test_sign_check_yaw_zero_unchanged():
    assert items(S.summarize(good_rows(), yaw_meta(0.0)))[8] == items(S.summarize(good_rows(), META))[8]


def body_rows(n, bearing, ang, dist=2.0, t0=9.0, cx=640.0):
    out = []
    for k in range(n):
        r = row(t0 + k * 0.05, "FOLLOWING", lin=0.05, ang=ang, cx=cx, dist=dist)
        r["bearing_follow_deg"] = f"{bearing:.4f}"
        out.append(r)
    return out


def test_sign_check_uses_body_bearing_when_camera_off_centerline():
    """相機在右邊 0.11 m，0.8 m 處中線偏左一點的人：畫面上偏左很多，車體座標其實偏右或接近 0。
    用像素算會誤判；用 bearing_follow_deg 不會。"""
    head = good_rows()[:4]
    # 畫面左邊（cx=450，超過 128 px 門檻），但車體座標在右邊 9°，控制器右轉
    misleading = body_rows(12, -9.0, -0.25, dist=0.85, cx=450.0)
    left = body_rows(12, 15.0, 0.4, t0=10.0, cx=400.0)
    it8 = items(S.summarize(head + misleading + left, META))[8]
    assert it8["groups"]["right"] == {"rows": 12, "agree": 12, "rate": 1.0, "status": "PASS"}
    assert it8["groups"]["left"]["status"] == "PASS" and it8["status"] == "PASS"
    assert it8["body_bearing_rows"] == 24 and it8["pixel_rows"] == 0


def test_sign_check_body_bearing_still_catches_wrong_sign():
    head = good_rows()[:4]
    rows = head + body_rows(12, 15.0, -0.4) + body_rows(12, -15.0, -0.4, t0=10.0)
    it8 = items(S.summarize(rows, META))[8]
    assert it8["groups"]["left"]["status"] == "FAIL" and it8["status"] == "FAIL"
    assert it8["groups"]["right"]["status"] == "PASS"


def test_sign_check_skips_rows_without_distance():
    """有方位角、深度被拒，控制器沒有觀測值，angular_z=0 不是轉錯。"""
    head = good_rows()[:4]
    no_depth = body_rows(77, 31.0, 0.0)
    for r in no_depth:
        r["distance_m"] = ""
    ok = body_rows(12, 20.0, 0.5, t0=20.0) + body_rows(12, -20.0, -0.5, t0=30.0)
    it8 = items(S.summarize(head + no_depth + ok, META))[8]
    assert it8["skipped_no_distance_rows"] == 77 and it8["status"] == "PASS"
    assert it8["groups"]["left"]["rows"] == 12


def test_sign_check_body_threshold_comes_from_image_fraction():
    head = good_rows()[:4]
    threshold = math.degrees(math.atan(0.1 * 1280 / FX))
    inside = body_rows(12, threshold - 0.1, 0.0)
    outside = body_rows(12, threshold + 0.1, 0.3, t0=10.0)
    it8 = items(S.summarize(head + inside + outside, META))[8]
    assert it8["offset_threshold_deg"] == pytest.approx(threshold, abs=0.01)
    assert it8["groups"]["left"]["rows"] == 12


def test_cli_reads_csv_with_nul_and_warns(tmp_path, capsys):
    _write_run(tmp_path, good_rows())
    run = tmp_path
    clean = S.main([str(run), "--json"])
    capsys.readouterr()
    p = run / "per_frame.csv"
    p.write_bytes(p.read_bytes() + b"\0" * 1500)
    assert S.main([str(run), "--json"]) == clean
    cap = capsys.readouterr()
    assert "NUL" in cap.err
    json.loads(cap.out)                # 警告不能混進 stdout 的 JSON


def test_nul_drops_partial_last_row(tmp_path, capsys):
    from tools.analysis.csv_nul import open_csv_text
    p = tmp_path / "x.csv"
    p.write_bytes(b"a,b\n1,2\n3,")
    assert open_csv_text(p).read() == "a,b\n1,2\n3,"      # 沒有 NUL：內容不動
    assert capsys.readouterr().err == ""
    p.write_bytes(b"a,b\n1,2\n3," + b"\0" * 10)
    assert open_csv_text(p).read() == "a,b\n1,2\n"
    assert "不完整" in capsys.readouterr().err


def cw_rows(bearings, t0=10.0, state="FOLLOWING"):
    out = []
    for k, b in enumerate(bearings):
        r = row(t0 + k * 0.1, state, cx=640, dist=2.0)
        r["bearing_follow_deg"] = f"{b:.4f}"
        out.append(r)
    return out


@pytest.mark.parametrize("yaw_used,bearings,suggested", [
    (0.0, [3.0] * 10, -3.0),      # 中線上的人看起來偏左 3° → 鏡頭其實往右偏 3°
    (0.0, [-4.0] * 10, 4.0),
    (5.0, [2.0] * 10, 3.0),       # 本次 yaw=5 仍偏左 2° → 真值 3
    (-6.0, [-1.5] * 10, -4.5),
    (2.0, [2.0] * 10, 0.0),
])
def test_center_window_formula(yaw_used, bearings, suggested):
    cw = S.center_window(cw_rows(bearings), yaw_meta(yaw_used), 9.0, 20.0)
    assert cw["rows"] == 10 and cw["camera_yaw_deg_used"] == yaw_used
    assert cw["suggested_camera_yaw_deg"] == pytest.approx(suggested)
    assert cw["delta_deg"] == pytest.approx(suggested - yaw_used)


def test_center_window_round_trip_with_runner_convention():
    """runner：機器人方位角 = 相機方位角 + yaw。鏡頭真的往左偏 4°、本次設 yaw=1：
    中線上的人相機方位角 −4°，CSV 記 −4 + 1 = −3 → 建議 1 − (−3) = 4。"""
    true_yaw, used = 4.0, 1.0
    cw = S.center_window(cw_rows([-true_yaw + used] * 8), yaw_meta(used), 0.0, 100.0)
    assert cw["suggested_camera_yaw_deg"] == pytest.approx(true_yaw)
    assert cw["keep_current"] is False


def test_center_window_filters_and_stats():
    rows = (cw_rows([1.0, 2.0, 3.0, 4.0, 100.0], t0=10.0)
            + cw_rows([50.0] * 3, t0=30.0)                 # 時段外
            + cw_rows([50.0] * 3, t0=11.0, state="LOST"))  # 狀態不對
    no_target = cw_rows([50.0], t0=12.0)
    no_target[0]["target_id"] = ""
    cw = S.center_window(rows + no_target, META, 10.0, 12.5)
    assert cw["rows"] == 5 and cw["theta_median_deg"] == 3.0
    assert cw["theta_iqr_deg"] == pytest.approx(2.0)          # inclusive 四分位：2.0 與 4.0
    assert cw["camera_yaw_deg_used"] == 0.0                   # META 沒有 camera_yaw_deg → 0
    assert cw["suggested_camera_yaw_deg"] == -3.0 and cw["keep_current"] is False
    small = S.center_window(cw_rows([1.5] * 4), META, 0.0, 100.0)
    assert small["keep_current"] is True
    assert S.center_window(rows, META, 200.0, 201.0)["rows"] == 0


def test_timeline_bins_and_events():
    rows = [row(0.1, "IDLE"), row(0.6, "IDLE", events="-> ENROLLING (bound to track 1; front=1)"),
            row(1.2, "ENROLLING", events="ENROLL_SAMPLE front track 1"),
            row(1.5, "ENROLLING", events="ENROLL_SAMPLE side track 1 | verify 0.900 ok"),
            row(1.8, "FOLLOWING", lin=0.1, ang=0.2, cx=500, dist=2.0, events="verify 0.600 < 0.75")]
    rows[-1]["bearing_follow_deg"] = "8.5000"
    tl = S.timeline(rows)
    assert [b["t"] for b in tl] == [0, 1]
    assert tl[0]["state"] == "IDLE" and tl[0]["events"] == ["->ENROLLING(bound to track 1)"]
    assert tl[1]["state"] == "ENROLLING" and tl[1]["frames"] == 3
    assert tl[1]["events"] == ["ENROLL_SAMPLEx2", "verify ok", "verify FAIL 0.600"]
    assert tl[1]["distance_m"] == 2.0 and tl[1]["bearing_deg"] == 8.5 and tl[1]["angular_z"] == 0.0
    lines = S.format_timeline(tl)
    assert len(lines) == 3 and lines[2].startswith("   1 ENROLLING")


def test_cli_timeline_and_center_window(tmp_path):
    rows = good_rows() + cw_rows([2.0] * 10, t0=30.0)
    with open(tmp_path / "per_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "meta.json").write_text(json.dumps(yaw_meta(1.0)))
    p = subprocess.run([sys.executable, str(REPO / "tools/analysis/car_run_summary.py"), str(tmp_path),
                        "--timeline", "--center-window", "30", "31"],
                       capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "   t state" in p.stdout and "建議 CAMERA_YAW_DEG = 1 − (+2.00) = -1.0" in p.stdout
    p = subprocess.run([sys.executable, str(REPO / "tools/analysis/car_run_summary.py"), str(tmp_path),
                        "--center-window", "500", "501"], capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 2 and "沒有可用的列" in p.stdout


# --- 項目 D：隱藏問題檢查 ---------------------------------------------------------------------
def _cmd(t, source="main", gated="0", req="0.15", od="0.1", act="none"):
    return {"source": source, "t_mono": str(t), "odom_gated": gated, "req_linear": req, "odom_linear": od, "guard_action": act}


def test_hidden_odom_gate_warns_on_long_gap():
    from tools.analysis.car_run_summary import hidden_checks
    cmd = [_cmd(i * 0.5, gated="1" if 4 <= i < 34 else "0") for i in range(40)]
    h = hidden_checks([], cmd)
    assert h["odom_gate"]["longest_s"] == 15.0 and h["odom_gate"]["total_s"] == 15.0
    assert any("odom" in w for w in h["warnings"])


def test_hidden_short_gap_no_warn():
    from tools.analysis.car_run_summary import hidden_checks
    cmd = [_cmd(i * 0.5, gated="1" if i == 3 else "0") for i in range(10)]
    h = hidden_checks([], cmd)
    assert h["odom_gate"]["longest_s"] == 0.5 and h["warnings"] == []


def test_hidden_slow_near_zero_and_watchdog():
    from tools.analysis.car_run_summary import hidden_checks
    cmd = [_cmd(i * 0.5, act="slow", od="0.0") for i in range(10)]
    cmd += [_cmd(1.0, source="watchdog") for _ in range(25)]
    h = hidden_checks([], cmd)
    assert h["slow_near_zero_s"] == 4.5 and h["watchdog"] == {"count": 25, "during_run": 25}
    assert len(h["warnings"]) == 2
    # 要求 0 的 slow 不算（是人太近，不是被守門壓住）
    assert hidden_checks([], [_cmd(i, act="slow", od="0.0", req="0.0") for i in range(10)])["slow_near_zero_s"] == 0


def test_hidden_enroll_and_lost_reasons_and_no_cmd_log():
    from tools.analysis.car_run_summary import hidden_checks
    rows = [{"events": "ENROLL_ABORT guard (front=1)", "transition": "ENROLLING->IDLE:ENROLL_ABORT"},
            {"events": "ENROLL_ABORT overlap (front=1)", "transition": ""},
            {"events": "ENROLL_INCOMPLETE front=1", "transition": ""},
            {"events": "", "transition": "FOLLOWING->LOST:VERIFY_FAILED"},
            {"events": "", "transition": "FOLLOWING->LOST:TARGET_LOST"}]
    h = hidden_checks(rows, None)
    assert h["enroll_abort"] == {"count": 2, "reasons": {"guard": 1, "overlap": 1}, "incomplete": 1}
    assert h["lost"]["reasons"] == {"VERIFY_FAILED": 1, "TARGET_LOST": 1} and h["cmd_log"] is False


# --- 項目 4：第 8 項對 breadcrumb、最小間距 ---------------------------------------------------
def _row8(t, w, heading, bearing):
    return {"t_rel_s": str(t), "frame_number": str(int(t * 10)), "state": "FOLLOWING", "target_id": "1", "linear_x": "0.1",
            "angular_z": str(w), "bearing_atan_deg": str(bearing), "bearing_follow_deg": str(bearing), "distance_m": "1.5",
            "heading_error_rad": str(heading), "events": "", "transition": "", "wait_mode": "0"}


def _item8(rows, mode):
    from tools.analysis.car_run_summary import summarize
    meta = {"color_intrinsics": {"width": 1280, "fx": 908.0, "ppx": 627.0}, "config": {"control_mode": mode}, "ros2": {"max_linear": 0.22, "max_angular": 1.0}}
    return next(i for i in summarize(rows, meta)["items"] if i["no"] == 8)


def test_item8_breadcrumb_compares_with_tracked_heading():
    # 追路徑點（左 0.3 rad）、人在右 −20°：對路徑點是一致，對人是相反
    rows = [_row8(i * 0.1, 0.4, 0.3, -20.0) for i in range(12)] + [_row8(2 + i * 0.1, -0.4, -0.3, 20.0) for i in range(12)]
    it = _item8(rows, "breadcrumb")
    assert it["status"] == "PASS" and it["rate"] == 1 and "正在追" in it["name"]
    bad = [_row8(i * 0.1, -0.4, 0.3, 20.0) for i in range(12)] + [_row8(2 + i * 0.1, 0.4, -0.3, -20.0) for i in range(12)]
    assert _item8(bad, "breadcrumb")["status"] == "FAIL"


def test_item8_direct_unchanged():
    rows = [_row8(i * 0.1, 0.4, 0.3, -20.0) for i in range(12)] + [_row8(2 + i * 0.1, -0.4, -0.3, 20.0) for i in range(12)]
    it = _item8(rows, "direct")
    assert it["status"] == "FAIL" and it["name"] == "轉向正負號"


def test_min_gap_warns_below_threshold(tmp_path, monkeypatch):
    from tools.analysis import car_run_summary as crs
    monkeypatch.setattr(crs, "bag_min_gap", lambda run, bag: {"status": "OK", "min_gap_m": 0.058, "t": 60.2, "body_xy": [0.04, 0.22], "scans": 10, "scans_below_0.10": 3})
    (tmp_path / "per_frame.csv").write_text("t_rel_s,frame_number,state,target_id,linear_x,angular_z,events,transition\n0.0,1,IDLE,,0,0,,\n")
    (tmp_path / "meta.json").write_text("{}")
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        crs.main([str(tmp_path), "--bag", "x"])
    assert "WARN 車體到光達點最小間距 0.058" in buf.getvalue()
