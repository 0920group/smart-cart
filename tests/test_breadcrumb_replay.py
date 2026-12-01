"""tools/analysis/breadcrumb_replay.py、breadcrumb_run_review.py：合成資料，不需要影像或 ROS。"""
import csv
import json
import math
import sqlite3
import struct

import pytest

from follow.runner import CSV_FIELDS
from tools.analysis import breadcrumb_replay as Re
from tools.analysis import breadcrumb_run_review as Rv

META = {"config": {"control_mode": "breadcrumb", "breadcrumb_strict": True, "lookahead_m": 0.6,
                   "max_linear_ms": 0.15, "max_angular_rads": 1.0}}
CMD_FIELDS = ["source", "t_mono", "frame_number", "req_linear", "req_angular", "sent_linear", "sent_angular",
              "odom_gated", "zero_reason", "odom_age_s", "odom_x", "odom_y", "odom_yaw", "odom_linear",
              "odom_angular", "guard_nearest_front_m", "guard_action"]


def write_run(tmp_path, samples, meta=META):
    """samples：(t, state, d, bearing_deg, odom(x, y, yaw), logged_w, logged_v)。"""
    with open(tmp_path / "per_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for i, (t, state, d, b, _o, lw, lv) in enumerate(samples):
            row = {k: "" for k in CSV_FIELDS}
            row.update(t_rel_s=f"{t:.4f}", frame_number=i, state=state, target_id=7, watchdog=0,
                       distance_m="" if d is None else f"{d:.4f}",
                       bearing_follow_deg="" if b is None else f"{b:.4f}",
                       linear_x=f"{lv:.5f}", angular_z=f"{lw:.5f}", events="")
            w.writerow(row)
    with open(tmp_path / "cmd_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CMD_FIELDS)
        w.writeheader()
        for i, (t, _s, _d, _b, o, lw, lv) in enumerate(samples):
            w.writerow({"source": "main", "t_mono": f"{100 + t:.4f}", "frame_number": i, "req_linear": lv,
                        "req_angular": lw, "sent_linear": lv, "sent_angular": lw, "odom_gated": 0, "zero_reason": "",
                        "odom_age_s": 0.01, "odom_x": o[0], "odom_y": o[1], "odom_yaw": o[2], "odom_linear": 0.1,
                        "odom_angular": 0.0, "guard_nearest_front_m": "", "guard_action": "none"})
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path


def hook_samples(n=150, dt=0.1):
    """車往 +x 直走；人先往左、再往右，車的左前方留下路徑點。"""
    out = []
    for i in range(n):
        t = i * dt
        cx = 0.1 * t
        hx = cx + 1.5
        hy = 0.5 * math.sin(t / n / dt * 2 * math.pi)     # 先左後右
        b = math.degrees(math.atan2(hy, hx - cx))
        out.append((t, "FOLLOWING", math.hypot(hx - cx, hy), b, (cx, 0.0, 0.0), 0.0, 0.0))
    return out


def test_replay_matches_its_own_log(tmp_path):
    """同樣輸入跑兩次，誤差應只剩 csv 的四捨五入。"""
    run = Re.load_run(write_run(tmp_path, hook_samples()))
    cfg = Re.config_from_meta(run["meta"], 1.2)
    first = Re.replay(run, cfg)
    samples = [(f.t, "FOLLOWING", f.distance_m, f.bearing_deg, (f.pose.x, f.pose.y, f.pose.yaw), f.angular, f.linear)
               for f in first]
    sub = tmp_path / "second"
    sub.mkdir()
    run2 = Re.load_run(write_run(sub, samples))
    cmp = Re.compare_to_log(Re.replay(run2, cfg))
    assert cmp["angular_max_err"] < 1e-3
    assert cmp["linear_max_err"] < 1e-4


def test_hook_path_turns_opposite_by_design(tmp_path):
    """記錄目前的設計行為：人折返時，breadcrumb 還在追舊路徑點，角速度與人的方位相反；direct 不會。"""
    run = Re.load_run(write_run(tmp_path, hook_samples()))
    crumb = Re.replay(run, Re.config_from_meta(run["meta"], 1.2))
    assert Re.opposite_segments(crumb, use_logged=False)
    direct = Re.replay(run, Re.config_from_meta(run["meta"], 1.2, {"control_mode": "direct"}))
    assert not Re.opposite_segments(direct, use_logged=False)


def test_active_crumb_is_reported_when_chasing_a_crumb(tmp_path):
    run = Re.load_run(write_run(tmp_path, hook_samples()))
    frames = Re.replay(run, Re.config_from_meta(run["meta"], 1.2))
    chasing = [f for f in frames if f.active_crumb is not None]
    assert chasing
    for f in chasing:
        gx, gy = Re.world_to_body(f.pose, *f.active_crumb)
        assert math.atan2(gy, gx) == pytest.approx(f.heading_err, abs=1e-6)


@pytest.mark.parametrize("seconds,expected", [(0.3, 0), (0.8, 1)])
def test_opposite_segments_minimum_duration(seconds, expected):
    pose = Re.RobotPose(0, 0, 0, 0)
    frames = [Re.ReplayFrame(t=i * 0.1, frame_number=i, state="FOLLOWING", pose=pose, distance_m=1.5, bearing_deg=-20.0,
                             person_world=None, trail=[], active_crumb=None, heading_err=None, linear=0.0, angular=0.3,
                             logged_linear=0.0, logged_angular=0.3 if i * 0.1 <= seconds else -0.3,
                             logged_heading_err=None) for i in range(20)]
    assert len(Re.opposite_segments(frames)) == expected


def test_parse_persons_multiple_people_are_semicolon_separated():
    assert Rv.parse_persons("27:1.0:2.0:3.0:4.0;39:5.0:6.0:7.0:8.0") == [(27, 1.0, 2.0, 3.0, 4.0), (39, 5.0, 6.0, 7.0, 8.0)]
    assert Rv.parse_persons("") == []


def test_parse_times():
    assert Rv.parse_times("1-2:0.5,5") == [1.0, 1.5, 2.0, 5.0]


@pytest.mark.parametrize("near,scale", [("", 1.0), (0.9, 1.0), (0.55, 0.5), (0.2, 0.0)])
def test_speed_layers_guard_formula(near, scale):
    rows = [{"state": "FOLLOWING", "distance_m": "2.0", "linear_x": "0.15", "c_sent_linear": "0.15", "c_odom_linear": "0.1",
             "c_guard_nearest_front_m": near, "c_odom_gated": "0"}]
    assert Rv.speed_layers(rows, 1.2, 0.15)["mean_guard_est"] == pytest.approx(0.15 * scale)


def test_speed_layers_reports_binding_layer():
    def row(d):
        return {"state": "FOLLOWING", "distance_m": str(d), "linear_x": "0.1", "c_sent_linear": "0.1",
                "c_odom_linear": "0.1", "c_guard_nearest_front_m": "", "c_odom_gated": "0"}
    out = Rv.speed_layers([row(3.0), row(1.2)], 1.2, 0.15)["binding_layer_pct"]
    assert out["--max-linear 上限"] == 50.0
    assert out["人已在目標距離內（raw≤0.01）"] == 50.0


def _cdr_twist(lx, az):
    return b"\x00\x01\x00\x00" + struct.pack("<6d", lx, 0, 0, 0, 0, az)


def _make_bag(path):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, type TEXT, serialization_format TEXT, "
                "offered_qos_profiles TEXT)")
    con.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
    con.execute("INSERT INTO topics VALUES(1, '/cmd_vel', 'geometry_msgs/msg/Twist', 'cdr', '')")
    for i in range(50):
        con.execute("INSERT INTO messages VALUES(?, 1, ?, ?)", (i + 1, 1_000_000_000 + i, _cdr_twist(0.1, -0.2)))
    con.commit()
    con.close()


def test_salvage_bag_reads_healthy_file(tmp_path):
    p = tmp_path / "ok.db3"
    _make_bag(p)
    bag = Rv.salvage_bag(p)
    assert bag["topics"] == {1: "/cmd_vel"}
    assert len(bag["messages"]) == 50
    assert Rv.twist_from_cdr(bag["messages"][0][2]) == pytest.approx((0.1, -0.2))


def test_salvage_bag_survives_a_truncated_file_and_leaves_it_alone(tmp_path):
    """斷電的 bag：檔尾少了幾頁、表頭的頁數對不上。能讀多少算多少，原檔不動。"""
    p = tmp_path / "cut.db3"
    _make_bag(p)
    raw = p.read_bytes()
    bad = bytearray(raw)
    bad[28:32] = struct.pack(">I", 9999)
    p.write_bytes(bytes(bad))
    before = p.read_bytes()
    bag = Rv.salvage_bag(p)
    assert bag["topics"] == {1: "/cmd_vel"} and bag["messages"]
    assert p.read_bytes() == before


def test_scan_from_cdr_round_trip():
    frame = b"lidar\x00"
    payload = struct.pack("<iI", 1, 2) + struct.pack("<I", len(frame)) + frame
    payload += b"\x00" * (-len(payload) % 4)
    payload += struct.pack("<7f", 0.0, 6.28, 0.5, 0.0, 0.1, 0.1, 8.0)
    payload += struct.pack("<I", 3) + struct.pack("<3f", 1.0, 2.0, float("inf")) + struct.pack("<I", 0)
    blob = b"\x00\x01\x00\x00" + payload
    a_min, a_inc, ranges = Rv.scan_from_cdr(blob)
    assert (a_min, a_inc) == (0.0, 0.5)
    assert ranges[:2] == [1.0, 2.0]
    pts = Rv.scan_body_points(blob, lidar_x=0.0)
    assert len(pts) == 2 and pts[0] == pytest.approx((1.0, 0.0))


def test_odom_sign_report_detects_left_and_right():
    series = []
    yaw = x = 0.0
    for i in range(200):
        w = 0.5 if i < 100 else -0.5
        yaw += w * 0.05
        x += 0.1 * 0.05 * math.cos(yaw)
        series.append({"t_mono": i * 0.05, "sent_angular": w, "odom_x": x, "odom_y": 0.0, "odom_yaw": yaw,
                       "odom_angular": w, "sent_linear": 0.1, "req_angular": w, "odom_linear": 0.1})
    rep = Rv.odom_sign_report(series)
    assert rep["left_cmd"]["same_sign"] >= 90 and rep["right_cmd"]["same_sign"] >= 90
    # 左右切換的那一拍平均角速度剛好是 0，不算同號
    assert rep["yaw_vs_twist"]["same_sign"] >= rep["yaw_vs_twist"]["abs_turn_samples"] - 1
