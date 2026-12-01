"""runner --ros2 的 rclpy 部分：一個 node、一個 Twist publisher、一個 Odometry subscriber，
executor 跑在背景執行緒。只有 runner 帶 --ros2 時才會 import 這個模組。

發布邏輯（夾限、看門狗、結束送零）在 bridge.py；里程計沿用 provider.Ros2OdometryProvider。

rclpy.init 不安裝 rclpy 自己的 SIGINT／SIGTERM handler（SignalHandlerOptions.NO）。預設的
handler 收到 Ctrl+C 會先 shutdown context，runner 的收尾流程再發布零速度時就會丟
「publisher's context is invalid」，車子收不到停車指令。訊號一律交給 runner 處理：
先送零、再寫檔、最後才由 close() 關閉 node 與 context。
"""
from __future__ import annotations

import json
import threading
import time
from typing import Optional

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions

from .provider import Ros2OdometryProvider


class RunnerRos2Link:
    def __init__(self, cmd_topic: str, odom_topic: str, odom_timeout_s: float = 0.5,
                 node_name: str = "follow_runner", status_topic: Optional[str] = None,
                 scan_topic: Optional[str] = None):
        self._owns_context = not rclpy.ok()
        if self._owns_context:
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node(node_name)
        self.odometry = Ros2OdometryProvider(timeout_s=odom_timeout_s)
        self.odom_msgs = 0
        self.published = 0
        self._closed = False
        self._pub = self.node.create_publisher(Twist, cmd_topic, 10)
        self._sub = self.node.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        # 車上 guard 的狀態（cmd_vel_guard/status）：只有呼叫端給 status_topic 才訂閱
        # （lost_continue_trail 或 --cmd-log），否則行為與加入之前相同。
        self._status_lock = threading.Lock()
        self._status: Optional[dict] = None
        self._status_t: Optional[float] = None
        self.status_msgs = 0
        self.status_topic = status_topic
        self._status_sub = None
        if status_topic:
            from std_msgs.msg import String  # noqa: PLC0415 - 只有需要時才載入
            self._status_sub = self.node.create_subscription(String, status_topic, self._on_status, 10)
        # /scan 只在 BREADCRUMB_LOS／LIDAR_HANDOFF／FOLLOW_AVOID 開啟時才訂閱（呼叫端給 scan_topic），否則行為與加入之前相同。
        self._scan_lock = threading.Lock()
        self._scan: Optional[tuple] = None
        self._scan_limits: tuple = (None, None)
        self.scan_msgs = 0
        self.scan_topic = scan_topic
        self._scan_sub = None
        if scan_topic:
            from rclpy.qos import qos_profile_sensor_data  # noqa: PLC0415 - 只有需要時才載入
            from sensor_msgs.msg import LaserScan  # noqa: PLC0415
            self._scan_sub = self.node.create_subscription(LaserScan, scan_topic, self._on_scan,
                                                           qos_profile_sensor_data)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread: Optional[threading.Thread] = threading.Thread(
            target=self._spin, name="follow-rclpy-executor", daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        try:
            self._executor.spin()
        except Exception:  # noqa: BLE001 - 關閉時 executor 可能丟例外
            pass

    def _on_odom(self, msg: Odometry) -> None:
        self.odometry.update_from_msg(msg)
        self.odom_msgs += 1

    def _on_scan(self, msg) -> None:
        with self._scan_lock:
            self._scan = (msg.angle_min, msg.angle_increment, msg.ranges, time.monotonic())
            self._scan_limits = (msg.range_min, msg.range_max)
            self.scan_msgs += 1

    def scan_snapshot(self):
        """最新一筆 /scan（follow.los.ScanSnapshot）；從未收到時是 None。"""
        from ..los import ScanSnapshot  # noqa: PLC0415
        with self._scan_lock:
            if self._scan is None:
                return None
            a_min, a_inc, ranges, t = self._scan
        return ScanSnapshot(a_min, a_inc, ranges, time.monotonic() - t)

    def avoid_scan(self):
        """FOLLOW_AVOID 用：(angle_min, angle_increment, ranges, range_min, range_max, 年齡秒)；從未收到時是 None。"""
        with self._scan_lock:
            if self._scan is None:
                return None
            a_min, a_inc, ranges, t = self._scan
            rmin, rmax = self._scan_limits
        return a_min, a_inc, ranges, rmin, rmax, time.monotonic() - t

    def _on_status(self, msg) -> None:
        try:
            data = json.loads(msg.data)
        except (TypeError, ValueError):
            data = None
        with self._status_lock:
            self._status = data if isinstance(data, dict) else None
            self._status_t = time.monotonic()
            self.status_msgs += 1

    def guard_status(self) -> Optional[tuple]:
        """(最新的 status dict, 距收到的秒數)；從未收到時是 None。解析失敗的訊息 dict 是 None。"""
        with self._status_lock:
            if self._status_t is None:
                return None
            return self._status, time.monotonic() - self._status_t

    def publish(self, linear_x: float, angular_z: float) -> None:
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self._pub.publish(msg)
        self.published += 1

    @property
    def odom_timeout_s(self) -> float:
        return self.odometry._watchdog.timeout_s

    def close(self) -> None:
        """可以重複呼叫。"""
        if self._closed:
            return
        self._closed = True
        try:
            self._executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if self._owns_context and rclpy.ok():
            rclpy.shutdown()


__all__ = ["RunnerRos2Link"]
