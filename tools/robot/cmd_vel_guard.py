#!/usr/bin/env python3
"""樹莓派上的 cmd_vel 安全中繼。

    AGX：runner --ros2 ──/follow/cmd_vel──▶ 樹莓派：cmd_vel_guard ──/cmd_vel──▶ turtlebot3_node

為什麼需要它：turtlebot3_node 自己沒有 cmd_vel 逾時，AGX 當機、runner 被 kill -9、
WiFi 斷線時，車子會一直維持最後一道指令。這支程式跑在車上，和馬達在同一台機器，
不受 WiFi 影響：

  - 訂閱 /follow/cmd_vel，以 20 Hz 轉發到 /cmd_vel，轉發前夾限（線速度 0.22 m/s、
    角速度 1.2 rad/s）
  - 超過 0.5 s 沒收到新指令：連續送 1 s 的零速度，之後**停止發布**，讓鍵盤遙控
    （teleop 直接發布 /cmd_vel）仍然可以用
  - 從來沒收到過指令時不發布任何東西
  - SIGINT／SIGTERM：先送零再結束。rclpy.init 不安裝 rclpy 自己的訊號 handler
    （SignalHandlerOptions.NO，同 follow/ros2/runner_link.py）：預設 handler 收到 Ctrl+C
    會先 shutdown context，之後的零速度全部丟「publisher's context is invalid」。
    收尾的零速度有總時限（SHUTDOWN_DEADLINE_S），收尾期間再收到訊號只記錄、不打斷

只依賴 rclpy 與 geometry_msgs（--obstacle-guard 另需 sensor_msgs、std_msgs）；判斷邏輯在
GuardLogic、ObstacleGuard（不 import rclpy），
tests/test_cmd_vel_guard.py 用假時鐘測它。

    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID=30
    python3 cmd_vel_guard.py [--in-topic /follow/cmd_vel] [--out-topic /cmd_vel]
        [--max-linear 0.22] [--max-angular 1.2] [--timeout-s 0.5] [--log-file guard.log]

光達近距離安全層（--obstacle-guard，預設關閉，obstacle_r1 項目 B）：訂閱 /scan（sensor data QoS），
車體前緣往前的矩形走廊內有至少 --obstacle-min-points 個點時，依最近距離把**前進**線速度線性縮減
（--obstacle-slow-m）或歸零（--obstacle-stop-m）；角速度不限制；/scan 超過 --scan-timeout-s 沒更新
就把線速度夾為 0。以 5 Hz 發布 /cmd_vel_guard/status（std_msgs/String，JSON：
obstacle_guard_enabled、scan_age_s、nearest_front_m、action = none／slow／stop／scan_stale；
以及實際轉發時的 scale、sent_linear、applied_action、applied_nearest_m，前方走廊方向的無效讀值比例
front_invalid_ratio）。--stop-below-mps、--front-invalid-slow-ratio 預設關閉。
--swept-path（預設關閉）：改用「要求的 v、ω 走出來的路徑」判斷，車體矩形沿路徑移動，第一個碰到光達點的位置換算成
沿路徑距離，套用同一組 slow／stop 距離（車體外加 --obstacle-margin-m）；原地轉時依車體角落掃到點前還能轉多少壓低 ω。
--swept-margin-m：路徑上不准進入的外圈（車體外這個距離）。只在快要進入時才減速停止，不套 0.30 m 的停車距離，
否則安全距離和停車距離疊加，路徑走得過的地方也會提早卡住。預設不開外圈。
--side-margin-m（預設 0＝關閉）：車身兩側有點時依側向距離壓低線速度，太近就停止前進並禁止往那一側轉。
--scan-memory-s（預設 0＝關閉）：多訂閱 /odom，把靜態光達點存起來，車身後段與後方看不到時仍用於側邊與原地轉檢查。
這兩個開關的盲區：光達實測只有約 −102°～+96° 有讀值，車身 x < 約 −0.05 m 的部分（後段約六成）看不到。
限制：原地轉彎本身不受限制，車尾外擺掃到的東西不在判斷範圍內（走廊只往轉向側加寬）。
--rotate-check（預設關閉）：|v| < 0.02 m/s 且 |ω| > 0 時，把車體矩形繞旋轉中心（base_footprint 原點）
轉 |ω| × --rotate-horizon-s（預設 0.5 s）的角度，路上任一點距車體 ≤ --rotate-margin-m（預設 0.05 m）就把 ω 歸零，
status 加 rot_block（true/false）、rot_block_dir（被擋的方向 +1 左／-1 右）與 omega_scale。檢查用當下的掃描，
--scan-memory-s 開啟時再加上車尾盲區記憶點。光達後方約 107°–254° 被車體遮蔽，那個方向只能靠記憶點；
記憶沒開、或東西是車停下之後才出現在盲區，就看不到（設計限制）。與 --swept-path 的原地轉限制可以同時開，取較嚴者。
車體尺寸與光達位置的預設值是原廠 Waffle Pi 加餘裕，加裝 AGX 與籃子後**必須現場量測更新**。

不帶新參數時行為與加入參數之前完全相同。--log-file（預設不寫）：
  - 每次狀態轉換寫一列：  T <monotonic> <wall> <舊狀態> -> <新狀態> gap=<距上一筆指令秒數>
  - 每 1 s 寫一列統計：    S <monotonic> <wall> rx=<收到> fwd=<轉發> clamped=<被夾限> zeros=<送零>
  - 結束時寫一列：        E <monotonic> <wall> shutdown zeros=<收尾送出的零> errors=<失敗次數>
  - --obstacle-guard 開啟時另寫 O（action 轉換）與 OS（每秒統計）兩種列，格式見 ObstacleRecorder
  計數是這 1 s 內的增量。檔案以附加方式開啟，每列寫完就 flush。
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time

MAX_LINEAR = 0.22
MAX_ANGULAR = 1.2
RATE_HZ = 20.0
TIMEOUT_S = 0.5
ZERO_HOLD_S = 1.0
SHUTDOWN_ZERO_COUNT = 5
SHUTDOWN_ZERO_INTERVAL_S = 0.02
SHUTDOWN_DEADLINE_S = 1.0


def clamp(value, limit):
    return max(-limit, min(limit, float(value)))


class GuardLogic:
    """純邏輯。on_command() 收到指令時呼叫，tick() 以 RATE_HZ 呼叫。

    tick() 回傳要發布的 (linear, angular)，或 None 表示這一拍不發布。
    """

    def __init__(self, max_linear=MAX_LINEAR, max_angular=MAX_ANGULAR,
                 timeout_s=TIMEOUT_S, zero_hold_s=ZERO_HOLD_S):
        self.max_linear = max_linear
        self.max_angular = max_angular
        self.timeout_s = timeout_s
        self.zero_hold_s = zero_hold_s
        self._last_rx = None
        self._cmd = (0.0, 0.0)
        self.forwarded = 0
        self.zeros = 0
        self.received = 0
        self.clamped = 0

    def on_command(self, linear_x, angular_z, now):
        self._cmd = (clamp(linear_x, self.max_linear), clamp(angular_z, self.max_angular))
        self._last_rx = now
        self.received += 1
        if self._cmd != (float(linear_x), float(angular_z)):
            self.clamped += 1

    def since_last_rx(self, now):
        """距上一筆指令的秒數；從未收到時是 None。"""
        return None if self._last_rx is None else now - self._last_rx

    def state(self, now):
        """'idle'（從未收到或已放手）、'forward'、'zeroing'。"""
        if self._last_rx is None:
            return "idle"
        age = now - self._last_rx
        if age <= self.timeout_s:
            return "forward"
        if age <= self.timeout_s + self.zero_hold_s:
            return "zeroing"
        return "idle"

    def tick(self, now):
        s = self.state(now)
        if s == "forward":
            self.forwarded += 1
            return self._cmd
        if s == "zeroing":
            self.zeros += 1
            return (0.0, 0.0)
        return None


def send_shutdown_zeros(send, count=SHUTDOWN_ZERO_COUNT, interval_s=SHUTDOWN_ZERO_INTERVAL_S,
                        deadline_s=SHUTDOWN_DEADLINE_S, clock=time.monotonic, sleep=time.sleep):
    """收尾：連送 count 次零速度。單次失敗只記錄、不中斷；超過 deadline_s 就不再送。

    回傳 (成功次數, 錯誤訊息清單)。
    """
    t0 = clock()
    sent = 0
    errors = []
    for i in range(count):
        if clock() - t0 > deadline_s:
            errors.append(f"deadline {deadline_s}s reached after {i} attempts")
            break
        try:
            send(0.0, 0.0)
            sent += 1
        except Exception as exc:  # noqa: BLE001 - 收尾不能因為發布失敗而中斷
            errors.append(f"zero[{i}]: {exc!r}")
        if i + 1 < count:
            sleep(interval_s)
    return sent, errors


class GuardRecorder:
    """--log-file 的內容。純邏輯：回傳要寫的列（字串），不碰檔案，測試可以直接驗證。

    tick() 每拍呼叫一次：狀態改變時回傳一列 T；距上一列統計滿 stats_period_s 時回傳一列 S。
    """

    def __init__(self, logic, stats_period_s=1.0):
        self.logic = logic
        self.stats_period_s = stats_period_s
        self._state = "idle"
        self._last_stats_t = None
        self._last_counts = (0, 0, 0, 0)

    def _counts(self):
        lg = self.logic
        return (lg.received, lg.forwarded, lg.clamped, lg.zeros)

    def tick(self, now, wall=None):
        lines = []
        wall_s = "" if wall is None else f"{wall:.3f}"
        s = self.logic.state(now)
        if s != self._state:
            gap = self.logic.since_last_rx(now)
            gap_s = "none" if gap is None else f"{gap:.3f}"
            lines.append(f"T {now:.3f} {wall_s} {self._state} -> {s} gap={gap_s}")
            self._state = s
        if self._last_stats_t is None:
            self._last_stats_t = now
            self._last_counts = self._counts()
        elif now - self._last_stats_t >= self.stats_period_s - 1e-9:
            c = self._counts()
            d = [a - b for a, b in zip(c, self._last_counts)]
            lines.append(f"S {now:.3f} {wall_s} rx={d[0]} fwd={d[1]} clamped={d[2]} zeros={d[3]}")
            self._last_stats_t = now
            self._last_counts = c
        return lines


# ---------------------------------------------------------------------------
# 光達近距離安全層（--obstacle-guard，預設關閉；obstacle_r1 項目 B）
#
# 座標：base_footprint（兩輪軸中心在地面的投影），x 往前、y 往左，REP-103。
# 判斷區域是車體前緣往前的矩形走廊：x > footprint_front_m、
# |y| <= footprint_half_width_m + obstacle_margin_m，轉向時往轉向側加寬。
# 距離一律從車體前緣量（x - footprint_front_m）。
# 預設值是 TurtleBot3 Waffle Pi 原廠尺寸（URDF：碰撞盒 0.266 m 見方、中心在 base_link 後方
# 0.064 m，前緣 +0.069、後緣 -0.197；輪子外緣 y=±0.153；base_scan 在 x=-0.064、y=0、朝前）
# 加一點餘裕。車上加裝了 AGX 與置物籃，**一定要現場量測後更新**。
# ---------------------------------------------------------------------------
FOOTPRINT_FRONT_M = 0.10
FOOTPRINT_REAR_M = 0.22
FOOTPRINT_HALF_WIDTH_M = 0.17
LIDAR_OFFSET_X_M = -0.064
LIDAR_OFFSET_Y_M = 0.0
LIDAR_YAW_DEG = 0.0
OBSTACLE_MARGIN_M = 0.05
OBSTACLE_STOP_M = 0.30
OBSTACLE_SLOW_M = 0.80
OBSTACLE_MIN_POINTS = 2
SCAN_TIMEOUT_S = 0.5
TURN_HORIZON_S = 0.5
TURN_WIDEN_MAX_M = 0.15
STATUS_RATE_HZ = 5.0
SWEPT_HORIZON_S = 1.0
SWEPT_DT_S = 0.1
SWEPT_KEEP_SLOW_M = 0.15        # --swept-margin-m 的外圈：沿路徑這個距離內會進入外圈就開始減速
SWEPT_KEEP_STOP_M = 0.03        # 再走這個距離就進入外圈：停止前進
SWEPT_MIN_LINEAR = 0.02         # 低於這個線速度視為原地轉
SWEPT_EXT_STEP_M = 0.1
SWEPT_TURN_STOP_RAD = 0.10      # 再轉這個角度就會碰到：ω 歸零
SWEPT_TURN_SLOW_RAD = 0.50      # 超過這個角度才不限制 ω
SWEPT_TURN_STEP_RAD = 0.05
ROTATE_MIN_LINEAR = 0.02        # --rotate-check：轉發的 |v| 低於這個值視為原地轉
ROTATE_HORIZON_S = 0.5
ROTATE_MARGIN_M = 0.05
ROTATE_STEP_RAD = 0.05
SIDE_STOP_M = 0.05
GAP_DECREASE_EPS_M = 0.005
MEMORY_STATIC_S = 2.0           # 同一位置連續被掃到這麼久才算靜態：實測 0.3 s 鬼影 62 次、1.0～1.5 s 1 次、2.0 s 0 次
MEMORY_MOVE_M = 0.05            # 世界座標移動小於這個值算同一點
MEMORY_MAX_GAP_S = 0.5          # 超過這麼久沒再掃到就重新計時（靜態判斷中斷）
MEMORY_CONTRADICT_M = 0.10      # 記憶點的方向上，即時讀值比它遠這麼多＝已經看穿，刪掉
MEMORY_MAX_POINTS = 400
MEMORY_ODOM_MAX_AGE_S = 0.5
MEMORY_VISIBLE_MIN_DEG = -95.0  # 光達可靠的角度範圍（實測約 −102°～+96°，邊緣有效率低）；範圍外才用記憶點
MEMORY_VISIBLE_MAX_DEG = 90.0


def parse_scan_mask(spec):
    """'a:b,c:d'（度，光達座標，逆時針為正）→ [(a, b), ...]，正規化到 [0, 360)。

    a > b（正規化後）表示跨過 0°，例如 '350:10'。空字串回傳 []。
    'a:b@r'（車身附屬物遮罩）：只忽略這個角度區間內距離 ≤ r（m）的讀值，回傳 (a, b, r)；
    同方向更遠的點照樣當障礙物。沒有 @ 的舊語法行為不變（整個角度區間全部忽略）。
    """
    out = []
    if spec is None or not str(spec).strip():
        return out
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        ang, at, rng = part.partition("@")
        try:
            a, b = (float(x) for x in ang.split(":"))
            r = float(rng) if at else None
        except ValueError:
            raise ValueError(f"--scan-mask 格式是 起:迄[@距離上限][,起:迄...]（度、m），看不懂 {part!r}") from None
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError(f"--scan-mask 角度必須是有限值：{part!r}")
        if r is None:
            out.append((a % 360.0, b % 360.0))
        else:
            if not (math.isfinite(r) and r > 0.0):
                raise ValueError(f"--scan-mask 距離上限必須是正的有限值：{part!r}")
            out.append((a % 360.0, b % 360.0, r))
    return out


def _in_interval(d, a, b):
    return (a <= d <= b) if a <= b else (d >= a or d <= b)


def angle_masked(angle_rad, mask):
    """angle_rad（光達座標）是否落在任一「整個角度忽略」的遮罩區間內（含端點）。帶距離上限的區間不算。"""
    if not mask:
        return False
    d = math.degrees(angle_rad) % 360.0
    for m in mask:
        if len(m) == 2 and _in_interval(d, m[0], m[1]):
            return True
    return False


def point_masked(angle_rad, r, mask):
    """這筆有效讀值（角度 rad、距離 m）是否被遮罩忽略：整個角度忽略的區間，或帶距離上限且 r ≤ 上限的區間。"""
    if not mask:
        return False
    d = math.degrees(angle_rad) % 360.0
    for m in mask:
        if _in_interval(d, m[0], m[1]) and (len(m) == 2 or r <= m[2]):
            return True
    return False


class ObstacleGeometry:
    """車體尺寸與光達安裝位置。"""

    def __init__(self, front=FOOTPRINT_FRONT_M, rear=FOOTPRINT_REAR_M, half_width=FOOTPRINT_HALF_WIDTH_M,
                 lidar_x=LIDAR_OFFSET_X_M, lidar_y=LIDAR_OFFSET_Y_M, lidar_yaw_deg=LIDAR_YAW_DEG,
                 margin=OBSTACLE_MARGIN_M):
        if front <= 0 or rear < 0 or half_width <= 0 or margin < 0:
            raise ValueError("footprint 前緣與半寬必須 > 0，後緣與餘裕不可為負")
        self.front = front
        self.rear = rear
        self.half_width = half_width
        self.lidar_x = lidar_x
        self.lidar_y = lidar_y
        self.lidar_yaw = math.radians(lidar_yaw_deg)
        self.margin = margin


def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max, geom, mask=()):
    """LaserScan → base_footprint 座標的點。

    丟掉 0、inf、NaN、小於 range_min（或 range_min 未給時 ≤ 0）、大於 range_max 的讀值，
    以及遮罩內的點（整個角度忽略的區間；帶距離上限的區間只丟上限以內的讀值）。也丟掉落在車體 footprint 內的點（打到自己）。
    """
    pts = []
    c, s = math.cos(geom.lidar_yaw), math.sin(geom.lidar_yaw)
    rmin = range_min if (range_min is not None and math.isfinite(range_min)) else 0.0
    rmax = range_max if (range_max is not None and math.isfinite(range_max) and range_max > 0) else math.inf
    for i, r in enumerate(ranges):
        r = float(r)
        if not math.isfinite(r) or r <= 0.0 or r < rmin or r > rmax:
            continue
        a = angle_min + i * angle_increment
        if point_masked(a, r, mask):
            continue
        lx, ly = r * math.cos(a), r * math.sin(a)
        x = geom.lidar_x + c * lx - s * ly
        y = geom.lidar_y + s * lx + c * ly
        if -geom.rear <= x <= geom.front and abs(y) <= geom.half_width:
            continue
        pts.append((x, y))
    return pts


def front_invalid_ratio(ranges, angle_min, angle_increment, range_min, range_max, geom, slow_m=OBSTACLE_SLOW_M, mask=()):
    """前方走廊方向（看得到減速距離處的走廊寬度的角度範圍）的射線中，無效讀值的比例；沒有射線時是 None。

    無效：0、inf、NaN、小於 range_min、大於 range_max（與 scan_to_points 丟掉的條件相同）。遮罩內的射線不算
    （帶距離上限的遮罩區間不排除射線：無效讀值不知道距離，照樣計入）。
    """
    half = math.atan2(geom.half_width + geom.margin, geom.front - geom.lidar_x + slow_m)
    rmin = range_min if (range_min is not None and math.isfinite(range_min)) else 0.0
    rmax = range_max if (range_max is not None and math.isfinite(range_max) and range_max > 0) else math.inf
    total = invalid = 0
    for i, r in enumerate(ranges):
        a = angle_min + i * angle_increment
        d = math.atan2(math.sin(a + geom.lidar_yaw), math.cos(a + geom.lidar_yaw))
        if abs(d) > half or angle_masked(a, mask):
            continue
        total += 1
        r = float(r)
        if not math.isfinite(r) or r <= 0.0 or r < rmin or r > rmax:
            invalid += 1
    return None if total == 0 else invalid / total


def turn_widening(angular_z, geom, horizon_s=TURN_HORIZON_S, max_m=TURN_WIDEN_MAX_M):
    """轉向側要加寬多少（m）：前角在 horizon_s 內以 |ω| 轉過的弧長，上限 max_m。"""
    corner_r = math.hypot(geom.front, geom.half_width + geom.margin)
    return min(max_m, abs(float(angular_z)) * horizon_s * corner_r)


def nearest_front(points, geom, angular_z=0.0, min_points=OBSTACLE_MIN_POINTS,
                  horizon_s=TURN_HORIZON_S, widen_max_m=TURN_WIDEN_MAX_M):
    """走廊內第 min_points 近的點離車體前緣多遠（m）；不足 min_points 個點時回傳 None。

    走廊：x > 前緣，y 在 [-(半寬+餘裕+右加寬), 半寬+餘裕+左加寬]；ω > 0（左轉）加寬左側。
    """
    widen = turn_widening(angular_z, geom, horizon_s, widen_max_m)
    left = geom.half_width + geom.margin + (widen if angular_z > 0 else 0.0)
    right = geom.half_width + geom.margin + (widen if angular_z < 0 else 0.0)
    ds = sorted(x - geom.front for x, y in points if x > geom.front and -right <= y <= left)
    n = max(1, int(min_points))
    return ds[n - 1] if len(ds) >= n else None


def rect_gap(x, y, front, rear, half):
    """車體座標的點到車體矩形的距離（m），矩形內為 0。"""
    dx = max(-rear - x, 0.0, x - front)
    dy = max(abs(y) - half, 0.0)
    return math.hypot(dx, dy) if dx > 0.0 and dy > 0.0 else dx + dy


def arc_pose(v, w, t):
    """以固定 v、ω 走 t 秒後的 (x, y, θ)。"""
    th = w * t
    if abs(w) < 1e-6:
        return v * t, 0.0, 0.0
    r = v / w
    return r * math.sin(th), r * (1.0 - math.cos(th)), th


def _points_hit(points, gaps0, pose, geom, margin):
    """車體放在 pose 時有沒有點碰到（距矩形 ≤ margin）。已經在 margin 內的點，要真的變近才算：不然車身旁邊貼著東西
    就永遠動不了，而沿著它走開並不會更近。"""
    px, py, th = pose
    c, sn = math.cos(th), math.sin(th)
    front, rear, half = geom.front, geom.rear, geom.half_width
    for (x, y), g0 in zip(points, gaps0):
        dx, dy = x - px, y - py
        g = rect_gap(c * dx + sn * dy, -sn * dx + c * dy, front, rear, half)
        if g <= margin and (g0 > margin or g < g0 - GAP_DECREASE_EPS_M):
            return True
    return False


def _swept_candidates(points, geom, reach):
    """先濾掉碰不到的點，省計算。"""
    limit = reach + math.hypot(max(geom.front, geom.rear), geom.half_width)
    pts = [(x, y) for x, y in points if x * x + y * y <= limit * limit]
    return pts, [rect_gap(x, y, geom.front, geom.rear, geom.half_width) for x, y in pts]


def swept_distance(points, geom, v, w, margin, horizon_s=SWEPT_HORIZON_S, dt=SWEPT_DT_S, reach_m=OBSTACLE_SLOW_M):
    """沿路徑到碰撞的距離（m）；reach_m 內碰不到回傳 None。

    horizon_s 內沿 v、ω 的圓弧，每 dt 取一個姿態；之後沿當時朝向直線延伸到路徑長 reach_m。
    延伸的原因：0.15 m/s 走 1 s 只有 0.15 m，比停車距離 0.30 m 還短，只看圓弧套不上 slow／stop 規則。
    """
    v = abs(float(v))
    if v <= 0.0:
        return None
    arc_len = v * horizon_s
    pts, gaps0 = _swept_candidates(points, geom, max(reach_m, arc_len) + margin)
    if not pts:
        return None

    def pose_at(path_s):
        if path_s <= arc_len:
            return arc_pose(v, w, path_s / v)
        x, y, th = arc_pose(v, w, horizon_s)
        rest = path_s - arc_len
        return x + rest * math.cos(th), y + rest * math.sin(th), th

    stations = [0.0]
    n_arc = max(1, int(round(horizon_s / dt)))
    stations += [arc_len * (i + 1) / n_arc for i in range(n_arc)]
    st = arc_len + SWEPT_EXT_STEP_M
    while st < reach_m:
        stations.append(st)
        st += SWEPT_EXT_STEP_M
    if stations[-1] < reach_m:
        stations.append(reach_m)
    prev = 0.0
    for st in stations:
        if _points_hit(pts, gaps0, pose_at(st), geom, margin):
            lo, hi = prev, st
            for _ in range(4):
                mid = 0.5 * (lo + hi)
                if _points_hit(pts, gaps0, pose_at(mid), geom, margin):
                    hi = mid
                else:
                    lo = mid
            return hi
        prev = st
    return None


def rotation_clearance(points, geom, w, margin, max_rad=SWEPT_TURN_SLOW_RAD, step_rad=SWEPT_TURN_STEP_RAD):
    """原地往 ω 的方向轉，車體矩形（含角落）還能轉多少 rad 才碰到點；max_rad 內碰不到回傳 None。"""
    if w == 0.0:
        return None
    pts, gaps0 = _swept_candidates(points, geom, margin)
    if not pts:
        return None
    sign = 1.0 if w > 0.0 else -1.0
    a = step_rad
    while a <= max_rad + 1e-9:
        if _points_hit(pts, gaps0, (0.0, 0.0, sign * a), geom, margin):
            return a
        a += step_rad
    return None


def rotate_sweep_hit(points, geom, w, margin, horizon_s=ROTATE_HORIZON_S, step_rad=ROTATE_STEP_RAD):
    """--rotate-check：原地以 ω 轉 horizon_s 秒（角度 |ω|·horizon_s），車體矩形掃過的範圍內有沒有點（距矩形 ≤ margin）。
    已經在 margin 內的點要真的變近才算（同 _points_hit），否則貼著東西時連轉開都不行。"""
    if w == 0.0:
        return False
    total = abs(float(w)) * horizon_s
    pts, gaps0 = _swept_candidates(points, geom, margin)
    if not pts or total <= 0.0:
        return False
    sign = 1.0 if w > 0.0 else -1.0
    n = max(1, int(math.ceil(total / step_rad)))
    for i in range(1, n + 1):
        if _points_hit(pts, gaps0, (0.0, 0.0, sign * total * i / n), geom, margin):
            return True
    return False


def side_nearest(points, geom, side_margin):
    """(左側最近側向距離, 右側最近側向距離)；x 在車身範圍內、|y| 在半寬～半寬＋side_margin。沒有點是 None。"""
    left = right = None
    for x, y in points:
        if -geom.rear <= x <= geom.front:
            g = abs(y) - geom.half_width
            if 0.0 <= g <= side_margin:
                if y > 0.0:
                    left = g if left is None else min(left, g)
                else:
                    right = g if right is None else min(right, g)
    return left, right


class ScanMemory:
    """車尾盲區記憶。純邏輯：世界座標的靜態光達點，用 odom 換回目前車體座標。

    只有連續 static_s 秒落在同一位置（MEMORY_MOVE_M 內）的點才算靜態；走路的人腳步會換位置，進不來。
    記憶點回到可視範圍後，如果那個方向的即時讀值比它遠（已看穿），立刻刪除。超過 memory_s 沒再掃到、或 odom 過期就清掉。
    """

    CELL = 0.1

    def __init__(self, memory_s, static_s=MEMORY_STATIC_S, visible_min_deg=MEMORY_VISIBLE_MIN_DEG,
                 visible_max_deg=MEMORY_VISIBLE_MAX_DEG, lidar_x=LIDAR_OFFSET_X_M, lidar_y=LIDAR_OFFSET_Y_M):
        self.memory_s = memory_s
        self.static_s = static_s
        self.visible_min = math.radians(visible_min_deg)
        self.visible_max = math.radians(visible_max_deg)
        self.lidar_x, self.lidar_y = lidar_x, lidar_y
        self._cand = {}                 # 格子 → [wx, wy, 第一次, 最後一次]
        self.points = []                # [wx, wy, 最後一次掃到]
        self._pose = None               # (x, y, yaw, t)
        self.cleared_odom = 0
        self.contradicted = 0
        self.expired = 0

    def on_odom(self, x, y, yaw, now):
        self._pose = (float(x), float(y), float(yaw), now)

    def odom_ok(self, now):
        return self._pose is not None and now - self._pose[3] <= MEMORY_ODOM_MAX_AGE_S

    def clear(self):
        self._cand.clear()
        self.points = []

    def _visible(self, bx, by):
        a = math.atan2(by - self.lidar_y, bx - self.lidar_x)
        return self.visible_min <= a <= self.visible_max

    def on_scan(self, body_points, ranges, angle_min, angle_increment, now):
        """body_points：這筆 scan_to_points 的結果。"""
        if not self.odom_ok(now):
            if self.points or self._cand:
                self.cleared_odom += 1
            self.clear()
            return
        px, py, yaw, _ = self._pose
        c, s = math.cos(yaw), math.sin(yaw)
        cand, cell = self._cand, self.CELL
        for bx, by in body_points:
            wx, wy = px + c * bx - s * by, py + s * bx + c * by
            key = (int(math.floor(wx / cell)), int(math.floor(wy / cell)))
            old = cand.get(key)
            if (old is None or math.hypot(wx - old[0], wy - old[1]) > MEMORY_MOVE_M
                    or now - old[3] > MEMORY_MAX_GAP_S):
                cand[key] = [wx, wy, now, now]
            else:
                old[3] = now
        stale = [k for k, v in cand.items() if now - v[3] > MEMORY_MAX_GAP_S]
        for k in stale:
            del cand[k]
        kept = {}
        for p in self.points:
            if now - p[2] > self.memory_s:
                self.expired += 1
                continue
            kept[(int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))] = p
        for k, v in cand.items():
            if v[3] - v[2] >= self.static_s:
                kept[k] = [v[0], v[1], v[3]]
        n = len(ranges)
        out = []
        for p in kept.values():
            dx, dy = p[0] - px, p[1] - py
            bx, by = c * dx + s * dy, -s * dx + c * dy
            lx, ly = bx - self.lidar_x, by - self.lidar_y
            if self._visible(bx, by) and n and angle_increment:
                # 回到看得到的地方：那個方向的讀值比它遠就是看穿了（人走開）
                i = int(round((math.atan2(ly, lx) - angle_min) / angle_increment)) % n
                r = float(ranges[i])
                if math.isfinite(r) and r > math.hypot(lx, ly) + MEMORY_CONTRADICT_M:
                    self.contradicted += 1
                    continue
            out.append(p)
        if len(out) > MEMORY_MAX_POINTS:
            out.sort(key=lambda q: -q[2])
            out = out[:MEMORY_MAX_POINTS]
        self.points = out

    def blind_points(self, now):
        """目前在盲區的記憶點（車體座標）。odom 過期回傳空的。"""
        if not self.odom_ok(now) or not self.points:
            return []
        px, py, yaw, _ = self._pose
        c, s = math.cos(yaw), math.sin(yaw)
        out = []
        for wx, wy, _t in self.points:
            dx, dy = wx - px, wy - py
            bx, by = c * dx + s * dy, -s * dx + c * dy
            if not self._visible(bx, by):
                out.append((bx, by))
        return out

    def stats(self, now):
        blind = self.blind_points(now)
        ages = [now - p[2] for p in self.points] if self.odom_ok(now) else []
        return len(blind), (round(max(ages), 3) if ages else None)


def obstacle_scale(nearest_m, stop_m=OBSTACLE_STOP_M, slow_m=OBSTACLE_SLOW_M):
    """(線速度倍率, action)。nearest_m 是 None（前方沒有障礙）→ (1.0, 'none')。"""
    if nearest_m is None or nearest_m >= slow_m:
        return 1.0, "none"
    if nearest_m <= stop_m:
        return 0.0, "stop"
    return (nearest_m - stop_m) / (slow_m - stop_m), "slow"


class ObstacleGuard:
    """純邏輯：on_scan() 收到 /scan 時呼叫，apply() 在要轉發指令時呼叫。

    只改線速度：前進速度依距離縮減或歸零（倒車不動，車子本來就不倒車）；角速度不限制。
    /scan 超過 scan_timeout_s 沒更新（包含從未收到）→ 線速度一律 0，action='scan_stale'。
    """

    def __init__(self, geom=None, stop_m=OBSTACLE_STOP_M, slow_m=OBSTACLE_SLOW_M,
                 min_points=OBSTACLE_MIN_POINTS, scan_timeout_s=SCAN_TIMEOUT_S, mask=(),
                 horizon_s=TURN_HORIZON_S, widen_max_m=TURN_WIDEN_MAX_M, stop_below_mps=0.0,
                 front_invalid_slow_ratio=None, front_invalid_scale=0.5, swept_path=False,
                 swept_horizon_s=SWEPT_HORIZON_S, swept_margin_m=None, side_margin_m=0.0, side_stop_m=SIDE_STOP_M,
                 scan_memory_s=0.0, memory_static_s=MEMORY_STATIC_S, memory_visible_min_deg=MEMORY_VISIBLE_MIN_DEG,
                 memory_visible_max_deg=MEMORY_VISIBLE_MAX_DEG, rotate_check=False,
                 rotate_margin_m=ROTATE_MARGIN_M, rotate_horizon_s=ROTATE_HORIZON_S):
        if rotate_margin_m < 0 or rotate_horizon_s <= 0:
            raise ValueError("--rotate-margin-m 不可為負，--rotate-horizon-s 必須 > 0")
        if scan_memory_s < 0 or memory_static_s <= 0:
            raise ValueError("--scan-memory-s 不可為負，--memory-static-s 必須 > 0")
        if swept_horizon_s <= 0 or side_margin_m < 0 or side_stop_m < 0:
            raise ValueError("--swept-horizon-s 必須 > 0，--side-margin-m、--side-stop-m 不可為負")
        if side_margin_m > 0 and side_stop_m >= side_margin_m:
            raise ValueError("--side-stop-m 必須小於 --side-margin-m")
        if stop_below_mps < 0:
            raise ValueError("--stop-below-mps 不可為負")
        if front_invalid_slow_ratio is not None and not (0.0 < front_invalid_slow_ratio <= 1.0
                                                         and 0.0 <= front_invalid_scale <= 1.0):
            raise ValueError("--front-invalid-slow-ratio 必須在 (0, 1]，--front-invalid-scale 必須在 [0, 1]")
        if not 0 <= stop_m < slow_m:
            raise ValueError("必須 0 <= --obstacle-stop-m < --obstacle-slow-m")
        if scan_timeout_s <= 0 or min_points < 1:
            raise ValueError("--scan-timeout-s 必須 > 0，--obstacle-min-points 至少 1")
        self.geom = geom or ObstacleGeometry()
        self.stop_m = stop_m
        self.slow_m = slow_m
        self.min_points = int(min_points)
        self.scan_timeout_s = scan_timeout_s
        self.mask = list(mask)
        self.horizon_s = horizon_s
        self.widen_max_m = widen_max_m
        self._points = []
        self._scan_t = None
        self.scans = 0
        self.last_action = "scan_stale"
        self.last_nearest = None
        self.counts = {"none": 0, "slow": 0, "stop": 0, "scan_stale": 0}
        self.stop_below_mps = stop_below_mps
        self.front_invalid_slow_ratio = front_invalid_slow_ratio
        self.front_invalid_scale = front_invalid_scale
        self.front_invalid = None
        self.stop_below_count = 0
        self.invalid_limited_count = 0
        # 最近一次轉發實際用的值（status 回報）；還沒轉發過是 None
        self.last_scale = None
        self.last_sent_linear = None
        self.last_applied_t = None
        self._last_stop_below = False
        self.swept_path = bool(swept_path)
        self.swept_horizon_s = swept_horizon_s
        self.swept_margin_m = swept_margin_m
        self.side_margin_m = side_margin_m
        self.side_stop_m = side_stop_m
        self.last_swept_m = None
        self.last_keep_m = None
        self.last_omega_scale = None
        self.last_sent_angular = None
        self.last_side = (None, None)
        self.last_reason = None         # 這一拍是誰壓低的：corridor／swept／keep／side／turn／memory（只有新開關打開時才有）
        self.memory = None
        if scan_memory_s > 0.0:
            g = self.geom
            self.memory = ScanMemory(scan_memory_s, memory_static_s, memory_visible_min_deg, memory_visible_max_deg,
                                     g.lidar_x, g.lidar_y)
        self.last_memory_limited = False
        # --rotate-check（預設關閉）：關閉時下面這些欄位永遠是初始值，apply／status 的輸出與加入前相同
        self.rotate_check = bool(rotate_check)
        self.rotate_margin_m = rotate_margin_m
        self.rotate_horizon_s = rotate_horizon_s
        self.last_rot_block = False
        self.last_rot_block_dir = None
        self.rot_block_count = 0
        self.last_rotate_check_s = None

    def _rotate_check(self, lin, ang, now):
        """回傳限制後的 ω。只有 rotate_check 開啟時才呼叫。"""
        self.last_rot_block, self.last_rot_block_dir = False, None
        if ang == 0.0 or abs(lin) >= ROTATE_MIN_LINEAR:
            self.last_rotate_check_s = None
            return ang
        t0 = time.perf_counter()
        pts = self._points + (self.memory.blind_points(now) if self.memory is not None else [])
        hit = rotate_sweep_hit(pts, self.geom, ang, self.rotate_margin_m, self.rotate_horizon_s)
        self.last_rotate_check_s = time.perf_counter() - t0
        if not hit:
            return ang
        self.last_rot_block, self.last_rot_block_dir = True, (1 if ang > 0.0 else -1)
        self.rot_block_count += 1
        self.last_omega_scale = 0.0
        self.last_reason = "rot_block"
        return 0.0

    def on_scan(self, ranges, angle_min, angle_increment, range_min, range_max, now):
        self._points = scan_to_points(ranges, angle_min, angle_increment, range_min, range_max,
                                      self.geom, self.mask)
        if self.memory is not None:
            self.memory.on_scan(self._points, ranges, angle_min, angle_increment, now)
        self.front_invalid = front_invalid_ratio(ranges, angle_min, angle_increment, range_min, range_max,
                                                 self.geom, self.slow_m, self.mask)
        self._scan_t = now
        self.scans += 1

    def on_odom(self, x, y, yaw, now):
        """--scan-memory-s 才需要；關閉時什麼都不做。"""
        if self.memory is not None:
            self.memory.on_odom(x, y, yaw, now)

    def scan_age(self, now):
        return None if self._scan_t is None else now - self._scan_t

    def scan_stale(self, now):
        age = self.scan_age(now)
        return age is None or age > self.scan_timeout_s

    def evaluate(self, angular_z, now):
        """(倍率, action, nearest_m)；不改計數。"""
        if self.scan_stale(now):
            return 0.0, "scan_stale", None
        nearest = nearest_front(self._points, self.geom, angular_z, self.min_points,
                                self.horizon_s, self.widen_max_m)
        scale, action = obstacle_scale(nearest, self.stop_m, self.slow_m)
        return scale, action, nearest

    @property
    def _motion_flags(self):
        return self.swept_path or self.side_margin_m > 0.0 or self.memory is not None

    def _evaluate_motion(self, linear_x, angular_z, now):
        """--swept-path／--side-margin-m 打開時的 (倍率, action, nearest, 限制後的 ω)。其餘情況不會呼叫。"""
        scale, action, nearest = self.evaluate(angular_z, now)
        ang = float(angular_z)
        self.last_swept_m, self.last_omega_scale, self.last_reason = None, 1.0, None
        self.last_keep_m = None
        self.last_side = (None, None)
        if action == "scan_stale":
            return scale, action, nearest, ang
        lin = float(linear_x)
        reason = "corridor" if action != "none" else None
        if self.swept_path:
            # 走廊判斷由路徑判斷取代：朝旁邊走得開的情況不該被正前方的點卡住
            if lin >= SWEPT_MIN_LINEAR:
                dist = swept_distance(self._points, self.geom, lin, ang, self.geom.margin, self.swept_horizon_s,
                                      reach_m=self.slow_m)
                self.last_swept_m = dist
                scale, action = obstacle_scale(dist, self.stop_m, self.slow_m)
                reason = "swept" if action != "none" else None
                if self.swept_margin_m is not None and self.swept_margin_m > self.geom.margin:
                    keep = swept_distance(self._points, self.geom, lin, ang, self.swept_margin_m, self.swept_horizon_s,
                                          reach_m=SWEPT_KEEP_SLOW_M)
                    self.last_keep_m = keep
                    if keep is not None:
                        k_scale = max(0.0, (keep - SWEPT_KEEP_STOP_M) / (SWEPT_KEEP_SLOW_M - SWEPT_KEEP_STOP_M))
                        if k_scale < scale:
                            scale, reason = k_scale, "keep"
                            action = "stop" if k_scale <= 0.0 else "slow"
            elif lin <= 0.0:
                scale, action, reason = 1.0, "none", None
        mem_pts = self.memory.blind_points(now) if self.memory is not None else []
        self.last_memory_limited = False
        if self.side_margin_m > 0.0:
            left, right = side_nearest(self._points, self.geom, self.side_margin_m)
            live_side = (left, right)
            if mem_pts:
                ml, mr = side_nearest(mem_pts, self.geom, self.side_margin_m)
                left = ml if left is None else (left if ml is None else min(left, ml))
                right = mr if right is None else (right if mr is None else min(right, mr))
            self.last_side = (left, right)
            gaps = [g for g in (left, right) if g is not None]
            if gaps:
                g = min(gaps)
                side_scale = max(0.0, (g - self.side_stop_m) / (self.side_margin_m - self.side_stop_m))
                if side_scale < scale:
                    scale, reason = side_scale, "side"
                    action = "stop" if side_scale <= 0.0 else "slow"
                    if (left, right) != live_side:
                        reason = "memory"
                        self.last_memory_limited = True
            if left is not None and left <= self.side_stop_m and ang > 0.0:
                by_mem = live_side[0] is None or live_side[0] > self.side_stop_m
                ang, self.last_omega_scale, reason = 0.0, 0.0, "memory" if by_mem else "side"
                self.last_memory_limited = self.last_memory_limited or by_mem
            if right is not None and right <= self.side_stop_m and ang < 0.0:
                by_mem = live_side[1] is None or live_side[1] > self.side_stop_m
                ang, self.last_omega_scale, reason = 0.0, 0.0, "memory" if by_mem else "side"
                self.last_memory_limited = self.last_memory_limited or by_mem
        if (self.swept_path or self.memory is not None) and ang != 0.0 and lin * scale < SWEPT_MIN_LINEAR:
            clear = rotation_clearance(self._points, self.geom, ang, self.geom.margin) if self.swept_path else None
            turn_reason = "turn"
            if mem_pts:
                clear_m = rotation_clearance(self._points + mem_pts, self.geom, ang, self.geom.margin)
                if clear_m is not None and (clear is None or clear_m < clear):
                    clear, turn_reason = clear_m, "memory"
            if clear is not None:
                w_scale = 0.0 if clear <= SWEPT_TURN_STOP_RAD else min(
                    1.0, (clear - SWEPT_TURN_STOP_RAD) / (SWEPT_TURN_SLOW_RAD - SWEPT_TURN_STOP_RAD))
                if w_scale < 1.0:
                    ang *= w_scale
                    self.last_omega_scale = min(self.last_omega_scale, w_scale)
                    reason = turn_reason
                    if turn_reason == "memory":
                        self.last_memory_limited = True
        self.last_reason = reason
        return scale, action, nearest, ang

    def apply(self, linear_x, angular_z, now):
        """回傳要轉發的 (linear, angular)。"""
        req_angular = float(angular_z)
        if self._motion_flags:
            scale, action, nearest, angular_z = self._evaluate_motion(linear_x, angular_z, now)
        else:
            scale, action, nearest = self.evaluate(angular_z, now)
        if (self.front_invalid_slow_ratio is not None and action != "scan_stale" and self.front_invalid is not None
                and self.front_invalid > self.front_invalid_slow_ratio and scale > self.front_invalid_scale):
            scale = self.front_invalid_scale
            if action == "none":
                action = "slow"
            self.invalid_limited_count += 1
        lin = float(linear_x)
        if action == "scan_stale":
            lin = 0.0
        elif lin > 0.0:
            lin = lin * scale
        stop_below = 0.0 < lin < self.stop_below_mps
        if stop_below:
            lin, action, scale = 0.0, "stop", 0.0
            self.stop_below_count += 1
        if self.rotate_check:
            # 用要求的 ω 檢查（現有 --swept-path／記憶的轉向限制可能已經壓過，rot_block 仍照實回報），取較嚴者
            if self._rotate_check(lin, req_angular, now) == 0.0 and req_angular != 0.0:
                angular_z = 0.0
        self._last_stop_below = stop_below
        self.last_action, self.last_nearest = action, nearest
        self.counts[action] += 1
        self.last_scale, self.last_sent_linear, self.last_applied_t = scale, lin, now
        self.last_sent_angular = float(angular_z)
        return lin, float(angular_z)

    def status(self, now, enabled=True):
        """/cmd_vel_guard/status 的內容（dict，呼叫端轉 JSON）。

        action／nearest 是最近一次轉發時的判斷；沒在轉發時以 ω=0 即時重算。
        """
        age = self.scan_age(now)
        if self.scan_stale(now):
            action, nearest = "scan_stale", None
        else:
            _, action, nearest = self.evaluate(0.0, now)
            # --stop-below-mps：剛轉發時被改成 0，就回報 stop（關閉時永遠不會進來）
            if self._last_stop_below and self.last_applied_t is not None and now - self.last_applied_t <= 0.5:
                action = "stop"
            # 新開關打開時，action 回報實際轉發用的判斷（--cmd-log 的 guard_action 才看得到）
            if self._motion_flags and self.last_applied_t is not None and now - self.last_applied_t <= 0.5:
                action = self.last_action
        extra = {}
        if self._motion_flags:
            side = self.last_side
            if self.last_applied_t is None or now - self.last_applied_t > 0.5:
                side = (None, None) if self.side_margin_m <= 0.0 else side_nearest(self._points, self.geom, self.side_margin_m)
            extra = {"swept_distance_m": None if self.last_swept_m is None else round(self.last_swept_m, 3),
                     "swept_keep_m": None if self.last_keep_m is None else round(self.last_keep_m, 3),
                     "omega_scale": None if self.last_omega_scale is None else round(self.last_omega_scale, 3),
                     "sent_angular": None if self.last_sent_angular is None else round(self.last_sent_angular, 4),
                     "limit_reason": self.last_reason,
                     "side_nearest_left_m": None if side[0] is None else round(side[0], 3),
                     "side_nearest_right_m": None if side[1] is None else round(side[1], 3)}
            if self.memory is not None:
                n_mem, age_max = self.memory.stats(now)
                extra["memory_points"] = n_mem
                extra["memory_age_max_s"] = age_max
        if self.rotate_check:
            recent = self.last_applied_t is not None and now - self.last_applied_t <= 0.5
            rot = bool(recent and self.last_rot_block)
            extra["rot_block"] = rot
            extra["rot_block_dir"] = self.last_rot_block_dir if rot else None
            om = extra.get("omega_scale")
            extra["omega_scale"] = 0.0 if rot else (1.0 if om is None else om)
        return {"obstacle_guard_enabled": bool(enabled),
                "scan_age_s": None if age is None else round(age, 3),
                "nearest_front_m": None if nearest is None else round(nearest, 3),
                "action": action,
                "scale": None if self.last_scale is None else round(self.last_scale, 4),
                "sent_linear": None if self.last_sent_linear is None else round(self.last_sent_linear, 4),
                "applied_action": self.last_action if self.last_applied_t is not None else None,
                "applied_nearest_m": None if self.last_nearest is None else round(self.last_nearest, 3),
                "front_invalid_ratio": None if self.front_invalid is None else round(self.front_invalid, 3),
                **extra}


class ObstacleRecorder:
    """--obstacle-guard 開啟時 --log-file 多寫的列。純邏輯，回傳字串。

      O <monotonic> <wall> <舊 action> -> <新 action> nearest=<m|none> scan_age=<s|none>
      OS <monotonic> <wall> scans=<n> none=<拍> slow=<拍> stop=<拍> scan_stale=<拍>（這 1 s 的增量）
    """

    KEYS = ("none", "slow", "stop", "scan_stale")

    def __init__(self, obstacle, stats_period_s=1.0):
        self.obstacle = obstacle
        self.stats_period_s = stats_period_s
        self._action = None
        self._last_stats_t = None
        self._last = None

    def _snapshot(self):
        o = self.obstacle
        return (o.scans,) + tuple(o.counts[k] for k in self.KEYS)

    def tick(self, now, action, nearest, wall=None):
        lines = []
        wall_s = "" if wall is None else f"{wall:.3f}"
        if action != self._action:
            age = self.obstacle.scan_age(now)
            near_s = "none" if nearest is None else f"{nearest:.3f}"
            age_s = "none" if age is None else f"{age:.3f}"
            lines.append(f"O {now:.3f} {wall_s} {self._action or 'start'} -> {action} "
                         f"nearest={near_s} scan_age={age_s}")
            self._action = action
        if self._last_stats_t is None:
            self._last_stats_t = now
            self._last = self._snapshot()
        elif now - self._last_stats_t >= self.stats_period_s - 1e-9:
            c = self._snapshot()
            d = [a - b for a, b in zip(c, self._last)]
            lines.append(f"OS {now:.3f} {wall_s} scans={d[0]} none={d[1]} slow={d[2]} stop={d[3]} "
                         f"scan_stale={d[4]}")
            self._last_stats_t = now
            self._last = c
        return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-topic", default="/follow/cmd_vel")
    ap.add_argument("--out-topic", default="/cmd_vel")
    ap.add_argument("--max-linear", type=float, default=MAX_LINEAR, help=f"線速度上限 m/s（預設 {MAX_LINEAR}）")
    ap.add_argument("--max-angular", type=float, default=MAX_ANGULAR,
                    help=f"角速度上限 rad/s（預設 {MAX_ANGULAR}）")
    ap.add_argument("--timeout-s", type=float, default=TIMEOUT_S,
                    help=f"多久沒收到指令就開始送零（預設 {TIMEOUT_S}）")
    ap.add_argument("--log-file", default=None, help="記錄狀態轉換與每秒統計（預設不寫）")
    ob = ap.add_argument_group("光達近距離安全層（--obstacle-guard 開啟才有作用；尺寸預設值需現場量測更新）")
    ob.add_argument("--obstacle-guard", action="store_true",
                    help="訂閱 /scan，依車體前方走廊內的障礙物縮減或歸零線速度（預設關閉）")
    ob.add_argument("--scan-topic", default="/scan")
    ob.add_argument("--status-topic", default="/cmd_vel_guard/status")
    ob.add_argument("--footprint-front-m", type=float, default=FOOTPRINT_FRONT_M,
                    help=f"車體前緣在 base_footprint 前方多遠（預設 {FOOTPRINT_FRONT_M}）")
    ob.add_argument("--footprint-rear-m", type=float, default=FOOTPRINT_REAR_M,
                    help=f"車體後緣在 base_footprint 後方多遠（預設 {FOOTPRINT_REAR_M}）")
    ob.add_argument("--footprint-half-width-m", type=float, default=FOOTPRINT_HALF_WIDTH_M,
                    help=f"車體半寬（預設 {FOOTPRINT_HALF_WIDTH_M}）")
    ob.add_argument("--lidar-offset-x-m", type=float, default=LIDAR_OFFSET_X_M,
                    help=f"光達中心在 base_footprint 前方多遠（預設 {LIDAR_OFFSET_X_M}）")
    ob.add_argument("--lidar-offset-y-m", type=float, default=LIDAR_OFFSET_Y_M,
                    help=f"光達中心在中線左邊多遠（預設 {LIDAR_OFFSET_Y_M}）")
    ob.add_argument("--lidar-yaw-deg", type=float, default=LIDAR_YAW_DEG,
                    help=f"光達 0° 相對車頭的偏航，逆時針為正（預設 {LIDAR_YAW_DEG}）")
    ob.add_argument("--obstacle-margin-m", type=float, default=OBSTACLE_MARGIN_M,
                    help=f"走廊左右各加寬多少（預設 {OBSTACLE_MARGIN_M}）")
    ob.add_argument("--obstacle-stop-m", type=float, default=OBSTACLE_STOP_M,
                    help=f"前緣到障礙物小於等於這個距離就停（預設 {OBSTACLE_STOP_M}）")
    ob.add_argument("--obstacle-slow-m", type=float, default=OBSTACLE_SLOW_M,
                    help=f"小於這個距離開始線性減速（預設 {OBSTACLE_SLOW_M}）")
    ob.add_argument("--obstacle-min-points", type=int, default=OBSTACLE_MIN_POINTS,
                    help=f"走廊內至少幾個點才算障礙（預設 {OBSTACLE_MIN_POINTS}）")
    ob.add_argument("--scan-timeout-s", type=float, default=SCAN_TIMEOUT_S,
                    help=f"/scan 多久沒更新就把線速度夾為 0（預設 {SCAN_TIMEOUT_S}）")
    ob.add_argument("--scan-mask", default="",
                    help="忽略的角度區間（度，光達座標），例如 '150:210,85:95'；用 scan_mask_tool.py 產生。"
                         "'起:迄@距離' 只忽略該區間內距離 ≤ 距離（m）的點（車身附屬物）")
    ob.add_argument("--turn-horizon-s", type=float, default=TURN_HORIZON_S,
                    help=f"轉向時走廊往轉向側加寬：前角在這段時間內轉過的弧長（預設 {TURN_HORIZON_S}）")
    ob.add_argument("--stop-below-mps", type=float, default=0.0,
                    help="減速後的前進速度大於 0 但低於這個值就送 0，action 記 stop（預設 0＝關閉）")
    ob.add_argument("--front-invalid-slow-ratio", type=float, default=None,
                    help="前方走廊方向無效讀值比例超過這個值，線速度倍率上限壓到 --front-invalid-scale（預設關閉）")
    ob.add_argument("--front-invalid-scale", type=float, default=0.5,
                    help="--front-invalid-slow-ratio 觸發時的倍率上限（預設 0.5）")
    ob.add_argument("--swept-path", action="store_true",
                    help="用要求的 v、ω 預測車體掃過的路徑判斷障礙（含轉彎與原地轉的角落）；原地轉太近時會壓低 ω（預設關閉）")
    ob.add_argument("--swept-horizon-s", type=float, default=SWEPT_HORIZON_S,
                    help=f"--swept-path 沿圓弧預測多久，之後直線延伸到減速距離（預設 {SWEPT_HORIZON_S}）")
    ob.add_argument("--swept-margin-m", type=float, default=None,
                    help="--swept-path 路徑上不准進入的外圈：車體外這個距離（預設不開）")
    ob.add_argument("--side-margin-m", type=float, default=0.0,
                    help="車身兩側這個距離內有點就依側向距離減速（預設 0＝關閉）；只看得到車身前段，見檔頭")
    ob.add_argument("--side-stop-m", type=float, default=SIDE_STOP_M,
                    help=f"--side-margin-m：側向距離小於這個值就停止前進、禁止往那一側轉（預設 {SIDE_STOP_M}）")
    ob.add_argument("--scan-memory-s", type=float, default=0.0,
                    help="車尾盲區記憶：靜態光達點保留這麼多秒，只給側邊與原地轉檢查用；要訂閱 /odom（預設 0＝關閉）")
    ob.add_argument("--memory-static-s", type=float, default=MEMORY_STATIC_S,
                    help=f"連續被掃到多久才算靜態點（預設 {MEMORY_STATIC_S}）")
    ob.add_argument("--memory-visible-min-deg", type=float, default=MEMORY_VISIBLE_MIN_DEG,
                    help=f"光達可靠範圍的下限，範圍外才用記憶點（預設 {MEMORY_VISIBLE_MIN_DEG}）")
    ob.add_argument("--memory-visible-max-deg", type=float, default=MEMORY_VISIBLE_MAX_DEG,
                    help=f"光達可靠範圍的上限（預設 {MEMORY_VISIBLE_MAX_DEG}）")
    ob.add_argument("--odom-topic", default="/odom", help="--scan-memory-s 用的里程計 topic（預設 /odom）")
    ob.add_argument("--rotate-check", action="store_true",
                    help="原地轉向防撞：|v|<0.02 且 |ω|>0 時預測車體掃過範圍，會碰到就把 ω 歸零、status 回報 rot_block（預設關閉）")
    ob.add_argument("--rotate-margin-m", type=float, default=ROTATE_MARGIN_M,
                    help=f"--rotate-check 的車體外餘裕（預設 {ROTATE_MARGIN_M}）")
    ob.add_argument("--rotate-horizon-s", type=float, default=ROTATE_HORIZON_S,
                    help=f"--rotate-check 預測多久的轉動（預設 {ROTATE_HORIZON_S}）")
    a = ap.parse_args(argv)
    if a.max_linear < 0 or a.max_angular < 0 or a.timeout_s <= 0:
        ap.error("--max-linear／--max-angular 不可為負，--timeout-s 必須大於 0")
    obstacle = None
    if a.obstacle_guard:
        try:
            geom = ObstacleGeometry(a.footprint_front_m, a.footprint_rear_m, a.footprint_half_width_m,
                                    a.lidar_offset_x_m, a.lidar_offset_y_m, a.lidar_yaw_deg,
                                    a.obstacle_margin_m)
            obstacle = ObstacleGuard(geom, a.obstacle_stop_m, a.obstacle_slow_m, a.obstacle_min_points,
                                     a.scan_timeout_s, parse_scan_mask(a.scan_mask), a.turn_horizon_s,
                                     stop_below_mps=a.stop_below_mps,
                                     front_invalid_slow_ratio=a.front_invalid_slow_ratio,
                                     front_invalid_scale=a.front_invalid_scale, swept_path=a.swept_path,
                                     swept_horizon_s=a.swept_horizon_s, swept_margin_m=a.swept_margin_m,
                                     side_margin_m=a.side_margin_m, side_stop_m=a.side_stop_m,
                                     scan_memory_s=a.scan_memory_s, memory_static_s=a.memory_static_s,
                                     memory_visible_min_deg=a.memory_visible_min_deg,
                                     memory_visible_max_deg=a.memory_visible_max_deg,
                                     rotate_check=a.rotate_check, rotate_margin_m=a.rotate_margin_m,
                                     rotate_horizon_s=a.rotate_horizon_s)
        except ValueError as exc:
            ap.error(str(exc))

    import rclpy  # noqa: PLC0415 - 只在真的執行時才需要
    from geometry_msgs.msg import Twist  # noqa: PLC0415
    from rclpy.signals import SignalHandlerOptions  # noqa: PLC0415

    # 訊號由這支程式自己處理（見檔頭）：context 要留到零速度送完才 shutdown
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("cmd_vel_guard")
    logic = GuardLogic(max_linear=a.max_linear, max_angular=a.max_angular, timeout_s=a.timeout_s)
    pub = node.create_publisher(Twist, a.out_topic, 10)
    recorder = GuardRecorder(logic) if a.log_file else None
    log_fh = open(a.log_file, "a") if a.log_file else None

    def send(lin, ang):
        msg = Twist()
        msg.linear.x = float(lin)
        msg.angular.z = float(ang)
        pub.publish(msg)

    def on_cmd(msg):
        logic.on_command(msg.linear.x, msg.angular.z, time.monotonic())

    node.create_subscription(Twist, a.in_topic, on_cmd, 10)
    last_state = ["idle"]
    status_pub = ob_recorder = None
    if obstacle is not None:
        from rclpy.qos import qos_profile_sensor_data  # noqa: PLC0415 - 只有 --obstacle-guard 才需要
        from sensor_msgs.msg import LaserScan  # noqa: PLC0415
        from std_msgs.msg import String  # noqa: PLC0415

        def on_scan(msg):
            obstacle.on_scan(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
                             msg.range_max, time.monotonic())

        node.create_subscription(LaserScan, a.scan_topic, on_scan, qos_profile_sensor_data)
        if a.scan_memory_s > 0.0:
            from nav_msgs.msg import Odometry  # noqa: PLC0415 - 只有 --scan-memory-s 才需要

            def on_odom(msg):
                q = msg.pose.pose.orientation
                yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                obstacle.on_odom(msg.pose.pose.position.x, msg.pose.pose.position.y, yaw, time.monotonic())

            node.create_subscription(Odometry, a.odom_topic, on_odom, 10)
        status_pub = node.create_publisher(String, a.status_topic, 10)
        ob_recorder = ObstacleRecorder(obstacle) if a.log_file else None

        def on_status():
            msg = String()
            msg.data = json.dumps(obstacle.status(time.monotonic()))
            status_pub.publish(msg)

        node.create_timer(1.0 / STATUS_RATE_HZ, on_status)

    def on_timer():
        now = time.monotonic()
        out = logic.tick(now)
        s = logic.state(now)
        if s != last_state[0]:
            node.get_logger().info(f"{last_state[0]} -> {s}")
            last_state[0] = s
        if obstacle is not None:
            if out is not None and s == "forward":
                out = obstacle.apply(out[0], out[1], now)
                action, nearest = obstacle.last_action, obstacle.last_nearest
            else:
                st = obstacle.status(now)
                action, nearest = st["action"], st["nearest_front_m"]
        if out is not None:
            send(*out)
        if recorder is not None:
            try:
                lines = recorder.tick(now, time.time())
                if ob_recorder is not None:
                    lines += ob_recorder.tick(now, action, nearest, time.time())
                for line in lines:
                    log_fh.write(line + "\n")
                log_fh.flush()
            except Exception as exc:  # noqa: BLE001 - 記錄失敗不能影響轉發與送零
                node.get_logger().warn(f"記錄失敗：{exc!r}")

    node.create_timer(1.0 / RATE_HZ, on_timer)

    stop = []

    def on_signal(signum, frame):
        if not stop:
            stop.append(signal.Signals(signum).name)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    node.get_logger().info(
        f"{a.in_topic} -> {a.out_topic}，{RATE_HZ:.0f} Hz，上限 {a.max_linear} m/s／{a.max_angular} rad/s，"
        f"逾時 {a.timeout_s} s 後送零 {ZERO_HOLD_S} s 再放手"
        + (f"，記錄 {a.log_file}" if a.log_file else "")
        + ("" if obstacle is None else
           f"；光達安全層開啟：{a.scan_topic}，停 {a.obstacle_stop_m} m／減速 {a.obstacle_slow_m} m"
           f"（從前緣 {a.footprint_front_m} m 量），半寬 {a.footprint_half_width_m}+{a.obstacle_margin_m} m，"
           f"光達 ({a.lidar_offset_x_m}, {a.lidar_offset_y_m}, {a.lidar_yaw_deg}°)，"
           f"遮罩 {parse_scan_mask(a.scan_mask)}，scan 逾時 {a.scan_timeout_s} s"))
    try:
        while not stop:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        sent, errors = send_shutdown_zeros(send)
        msg = f"結束（{stop[0] if stop else 'exception'}）：送出零速度 {sent} 次"
        if errors:
            node.get_logger().error(msg + "；失敗：" + "; ".join(errors))
        else:
            node.get_logger().info(msg)
        if log_fh is not None:
            try:
                log_fh.write(f"E {time.monotonic():.3f} {time.time():.3f} shutdown zeros={sent} "
                             f"errors={len(errors)}\n")
            except Exception:  # noqa: BLE001
                pass
            log_fh.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
