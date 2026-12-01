#!/usr/bin/env python3
"""產生 cmd_vel_guard --scan-mask 用的自身遮擋遮罩（obstacle_r1 項目 B）。

車上加裝的 AGX、置物籃、支架可能擋到光達。把車停在**周圍至少 1 m 內沒有任何東西**的
空曠處，讀一段 /scan，列出「持續在近距離有讀值」的角度區間：空曠環境下會一直在近處
看到東西的角度，就是車子自己。

    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID=30
    python3 scan_mask_tool.py [--seconds 10] [--near-m 0.6] [--min-frac 0.8] [--pad-deg 2]

輸出最後一行就是可以直接貼給 cmd_vel_guard.py 的參數，例如
    --scan-mask '140.0:220.0,88.0:96.0'

只依賴 rclpy 與 sensor_msgs；判斷邏輯在 persistent_intervals()（不 import rclpy），
tests/test_cmd_vel_guard.py 用假資料測它。角度是光達自己的座標（度，0 = 光達正前方，
逆時針為正），與 cmd_vel_guard 的 --scan-mask 相同。

另外列出「持續無效區間」：錄製期間 80% 以上是無效讀值（0、inf、nan、小於 range_min）的角度。
支架離光達比最短量測距離還近時，那個方向讀到的是無效，不是「很近」，近距離遮罩抓不到它。
cmd_vel_guard 本來就把無效讀值丟掉（等於那個方向淨空），所以這些區間**不併入** --scan-mask：
併進去不會讓車子更安全，反而會連偶爾量到的真實障礙物也一起丟掉。只列出並警告。

近距離遮罩或持續無效區間和前方（--front-warn-deg，預設 ±35°）重疊就印警告。
結束碼與最後一行 --scan-mask 不受警告影響。
"""
from __future__ import annotations

import argparse
import math
import sys
import time


def persistent_beams(scans, near_m, min_frac):
    """每個光束索引在多少比例的 scan 裡有 0 < r <= near_m 的讀值；回傳達到 min_frac 的索引集合。"""
    if not scans:
        return set()
    n = max(len(s) for s in scans)
    hits = [0] * n
    for s in scans:
        for i, r in enumerate(s):
            r = float(r)
            if math.isfinite(r) and 0.0 < r <= near_m:
                hits[i] += 1
    return {i for i in range(n) if hits[i] / len(scans) >= min_frac}


INVALID_MIN_FRAC = 0.8


def is_invalid_reading(r, range_min=None):
    """0、inf、nan、小於 range_min（光達量不到，不是「很近」）。"""
    r = float(r)
    if not math.isfinite(r) or r <= 0.0:
        return True
    return range_min is not None and math.isfinite(range_min) and r < range_min


def persistent_invalid_beams(scans, range_min=None, min_frac=0.8):
    """每個光束索引有多少比例的 scan 是無效讀值；回傳達到 min_frac 的索引集合。"""
    if not scans:
        return set()
    n = max(len(s) for s in scans)
    hits = [0] * n
    for s in scans:
        for i, r in enumerate(s):
            if is_invalid_reading(r, range_min):
                hits[i] += 1
    return {i for i in range(n) if hits[i] / len(scans) >= min_frac}


def persistent_invalid_intervals(scans, angle_min, angle_increment, range_min=None, min_frac=0.8):
    """持續無效的角度區間 → [(起, 迄), ...]（度，[0, 360)），不加寬。相鄰合併，跨 ±180° 也合併。"""
    return _merge_beams(persistent_invalid_beams(scans, range_min, min_frac), scans,
                        angle_min, angle_increment, 0.0)


def persistent_intervals(scans, angle_min, angle_increment, near_m=0.6, min_frac=0.8, pad_deg=2.0):
    """→ [(起, 迄), ...]（度，[0, 360)）。相鄰索引合併，首尾相接（跨 0°）也合併，兩端各加 pad_deg。"""
    return _merge_beams(persistent_beams(scans, near_m, min_frac), scans, angle_min, angle_increment, pad_deg)


def _merge_beams(beams, scans, angle_min, angle_increment, pad_deg):
    if not beams:
        return []
    n = max(len(s) for s in scans)
    runs = []
    for i in sorted(beams):
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    full_circle = abs(n * angle_increment - 2 * math.pi) < 1.5 * abs(angle_increment)
    if full_circle and len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == n - 1:
        first = runs.pop(0)
        runs[-1][1] = first[1] + n
    out = []
    for a, b in runs:
        da = math.degrees(angle_min + a * angle_increment) - pad_deg
        db = math.degrees(angle_min + b * angle_increment) + pad_deg
        out.append((round(da % 360.0, 1), round(db % 360.0, 1)))
    return out


def format_mask(intervals):
    return ",".join(f"{a}:{b}" for a, b in intervals)


def front_overlap(interval, front_deg=35.0):
    """區間 (起, 迄)（度，[0, 360)，起 > 迄代表跨 0°）和前方 ±front_deg 的重疊。

    → [(X, Y), ...]（度，−front_deg ≤ X ≤ Y ≤ +front_deg，負數是右邊）；沒有重疊回傳 []。
    一個區間可能從後方繞過來，同時蓋到前方的兩側，所以回傳清單。
    """
    a, b = interval
    length = (b - a) % 360.0
    width = 2.0 * front_deg
    if width >= 360.0:
        return [(-180.0, 180.0)]
    start = (a + front_deg) % 360.0          # 以前方窗口的右端為 0 的座標
    end = start + length
    out = []
    if start <= width:
        out.append((start, min(end, width)))
    if end >= 360.0:
        out.insert(0, (0.0, min(end - 360.0, width)))
    return [(round(x - front_deg, 1), round(y - front_deg, 1)) for x, y in out]


def _signed(x):
    return f"{x:+g}"


def front_warnings(near_intervals, invalid_intervals, front_deg=35.0):
    """重疊就回傳警告文字。近距離與無效的成因和處理不同，分開講。"""
    lines = []
    for iv in near_intervals:
        for x, y in front_overlap(iv, front_deg):
            lines.append(f"警告：遮罩落在前方 {_signed(x)}°～{_signed(y)}°，前方會變成盲區，"
                         "請先排除遮擋原因（相機或支架擋到光達、或前方沒清空）")
    for iv in invalid_intervals:
        for x, y in front_overlap(iv, front_deg):
            lines.append(f"警告：前方一直量不到 {_signed(x)}°～{_signed(y)}°，前方會變成盲區"
                         "（支架可能離光達太近，請移到光達正側面或後方）")
    if any(front_overlap(iv, front_deg) for iv in invalid_intervals):
        lines.append("  注意：前方真的空曠、最近的東西比光達最遠量程還遠時也會量不到；"
                     "在前方 1–2 m 放一面牆或箱子再跑一次，還是量不到才是支架的問題。")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--seconds", type=float, default=10.0, help="讀多久（預設 10）")
    ap.add_argument("--near-m", type=float, default=0.6, help="多近算「打到自己」（預設 0.6）")
    ap.add_argument("--min-frac", type=float, default=0.8, help="多少比例的 scan 有近距離讀值才算（預設 0.8）")
    ap.add_argument("--pad-deg", type=float, default=2.0, help="區間兩端各加寬幾度（預設 2）")
    ap.add_argument("--front-warn-deg", type=float, default=35.0,
                    help="遮罩或無效區間和前方 ± 幾度重疊就警告（預設 35）")
    a = ap.parse_args(argv)
    if a.seconds <= 0 or a.near_m <= 0 or not 0 < a.min_frac <= 1 or a.pad_deg < 0 or a.front_warn_deg <= 0:
        ap.error("--seconds、--near-m、--front-warn-deg 必須 > 0，--min-frac 在 (0, 1]，--pad-deg 不可為負")

    import rclpy  # noqa: PLC0415 - 只在真的執行時才需要
    from rclpy.qos import qos_profile_sensor_data  # noqa: PLC0415
    from sensor_msgs.msg import LaserScan  # noqa: PLC0415

    rclpy.init()
    node = rclpy.create_node("scan_mask_tool")
    scans = []
    meta = {}

    def on_scan(msg):
        scans.append(list(msg.ranges))
        meta.update(angle_min=msg.angle_min, angle_increment=msg.angle_increment,
                    range_min=msg.range_min, range_max=msg.range_max)

    node.create_subscription(LaserScan, a.scan_topic, on_scan, qos_profile_sensor_data)
    end = time.monotonic() + a.seconds
    try:
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if not scans:
        print(f"錯誤：{a.seconds} s 內沒有收到 {a.scan_topic}", file=sys.stderr)
        return 1
    iv = persistent_intervals(scans, meta["angle_min"], meta["angle_increment"],
                              a.near_m, a.min_frac, a.pad_deg)
    print(f"收到 {len(scans)} 個 scan，每個 {len(scans[-1])} 束；angle_min={meta['angle_min']:.4f} "
          f"increment={meta['angle_increment']:.5f} range_min={meta['range_min']} range_max={meta['range_max']}")
    print(f"≤ {a.near_m} m、≥ {a.min_frac:.0%} 的 scan 都有讀值的區間（度，已各加寬 {a.pad_deg}°）：")
    for lo, hi in iv:
        print(f"  {lo} ~ {hi}")
    if not iv:
        print("  （沒有）：不需要遮罩，或 --near-m 太小")
    invalid = persistent_invalid_intervals(scans, meta["angle_min"], meta["angle_increment"],
                                           meta["range_min"], INVALID_MIN_FRAC)
    print(f"持續無效區間（≥ {INVALID_MIN_FRAC:.0%} 的 scan 是 0、inf、nan 或小於 range_min；"
          "光達量不到，可能是支架離光達太近；不併入 --scan-mask）：")
    for lo, hi in invalid:
        print(f"  {lo} ~ {hi}")
    if not invalid:
        print("  （沒有）")
    for line in front_warnings(iv, invalid, a.front_warn_deg):
        print(line)
    print(f"--scan-mask '{format_mask(iv)}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
