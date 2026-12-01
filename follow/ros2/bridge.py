"""runner --ros2 的發布邏輯：上限夾限、看門狗、結束時送零。純 Python，不 import rclpy。

實際的 rclpy node 在 runner_link.py；這裡只拿一個 `publish(linear_x, angular_z)` 函式
與一個時鐘，所以可以用假的 publisher 和時鐘測試（tests/test_runner_ros2.py）。

安全規則：
  - 主迴圈每處理完一幀呼叫 publish_command()；發布前夾到 max_linear／max_angular
  - 看門狗執行緒以 20 Hz 呼叫 watchdog_tick()：主迴圈超過 command_timeout_s 沒有產生
    新指令，或里程計過期（包含從未收到），就發布零速度
  - 主迴圈的指令在里程計過期時也改送零，避免和看門狗互相覆蓋
  - 任何結束方式都呼叫 shutdown_zero()：連送 5 次零速度、每次間隔 20 ms；發布失敗只記錄不拋出
  - no_publish：照常計算與收里程計，但完全不發布（包含零速度）
  - 網頁暫停（web link，預設關閉）：set_web_paused(True) 後主迴圈的指令改送零，zero_reason=web_pause；
    只能讓車停，不能讓車動。odom_stale 優先（同時成立時記 odom_stale）

逐筆記錄（runner --cmd-log，預設關閉）：建構時給 `logger`（有 log(dict) 方法，例如
follow.ros2.cmd_log.CmdLogger）才會記錄；沒給時不多呼叫時鐘、不多做任何事，行為與
加入記錄之前相同。`odom_snapshot` 回傳 (age_s, x, y, yaw, linear, angular)，任一項可為 None。
`guard_snapshot`（項目 F）回傳 (車上 guard 的 status dict, 訊息年齡) 或 None，寫進 guard_* 欄位。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

PublishFn = Callable[[float, float], None]


@dataclass
class BridgeStats:
    commands: int = 0            # 主迴圈送出的指令（含因里程計過期改送的零）
    nonzero: int = 0
    odom_gated: int = 0          # 因里程計過期而改送零的次數
    web_paused: int = 0          # 因網頁暫停（web link 的 pause）而改送零的次數
    watchdog_zero: int = 0       # 看門狗送出的零
    shutdown_zero: int = 0
    reasons: dict = field(default_factory=dict)


class CommandBridge:
    def __init__(self, publish: PublishFn, *, max_linear: float, max_angular: float,
                 odom_is_stale: Callable[[], bool], command_timeout_s: float = 0.3,
                 no_publish: bool = False, clock: Callable[[], float] = time.monotonic,
                 logger=None, odom_snapshot: Optional[Callable[[], tuple]] = None,
                 stall_threshold_s: float = 0.5,
                 guard_snapshot: Optional[Callable[[], Optional[tuple]]] = None):
        if max_linear < 0 or max_angular < 0:
            raise ValueError("max_linear / max_angular must not be negative")
        self._publish = publish
        self.max_linear = max_linear
        self.max_angular = max_angular
        self._odom_is_stale = odom_is_stale
        self.command_timeout_s = command_timeout_s
        self.no_publish = no_publish
        self._clock = clock
        self._lock = threading.Lock()
        self._last_command_t: Optional[float] = None
        self._closed = False
        self.stats = BridgeStats()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._logger = logger
        self._odom_snapshot = odom_snapshot
        self.stall_threshold_s = stall_threshold_s
        # 只有 logger 也有時才會被呼叫：回傳 (guard status dict, 訊息年齡) 或 None
        self._guard_snapshot = guard_snapshot
        # web link 的暫停（FOLLOW_WEB_LINK，預設關閉）：只由 runner 主迴圈設定；只會把指令歸零
        self._web_paused = False

    # -- 網頁暫停 ---------------------------------------------------------------------
    @property
    def web_paused(self) -> bool:
        return self._web_paused

    def set_web_paused(self, paused: bool) -> None:
        """暫停時主迴圈的線速度、角速度都送 0（和 odom_stale 閘並列）；看門狗、收尾照舊。"""
        self._web_paused = bool(paused)

    # -- 發布 -----------------------------------------------------------------------
    def _send(self, linear: float, angular: float) -> None:
        if self.no_publish:
            return
        with self._lock:
            self._publish(float(linear), float(angular))

    def _send_timed(self, linear: float, angular: float) -> Optional[float]:
        """只在有 logger 時使用：送出並回傳 publish 耗時（含等鎖）；no_publish 時回 None。"""
        if self.no_publish:
            return None
        t0 = self._clock()
        self._send(linear, angular)
        return self._clock() - t0

    def _log(self, source: str, req, sent, gated: bool, zero_reason: Optional[str],
             publish_s: Optional[float], frame_number=None, stall_s: Optional[float] = None,
             t: Optional[float] = None) -> None:
        snap = (None,) * 6
        if self._odom_snapshot is not None:
            try:
                snap = tuple(self._odom_snapshot())
            except Exception:  # noqa: BLE001 - 記錄不能影響發布
                snap = (None,) * 6
        age, ox, oy, oyaw, olin, oang = snap
        g, g_age = {}, None
        if self._guard_snapshot is not None:
            try:
                got = self._guard_snapshot()
                if got is not None:
                    g, g_age = (got[0] or {}), got[1]
            except Exception:  # noqa: BLE001 - 記錄不能影響發布
                g, g_age = {}, None
        self._logger.log({
            "source": source, "t_mono": self._clock() if t is None else t,
            "frame_number": frame_number,
            "req_linear": None if req is None else float(req[0]),
            "req_angular": None if req is None else float(req[1]),
            "sent_linear": None if sent is None else float(sent[0]),
            "sent_angular": None if sent is None else float(sent[1]),
            "odom_gated": gated, "zero_reason": zero_reason, "odom_age_s": age,
            "odom_x": ox, "odom_y": oy, "odom_yaw": oyaw,
            "odom_linear": olin, "odom_angular": oang,
            "publish_s": publish_s, "stall_s": stall_s,
            "guard_msg_age_s": g_age, "guard_enabled": g.get("obstacle_guard_enabled"),
            "guard_scan_age_s": g.get("scan_age_s"), "guard_nearest_front_m": g.get("nearest_front_m"),
            "guard_action": g.get("action"),
        })

    def _note(self, reason: str) -> None:
        self.stats.reasons[reason] = self.stats.reasons.get(reason, 0) + 1

    def publish_command(self, linear_x: float, angular_z: float,
                        frame_number: Optional[int] = None) -> tuple[float, float]:
        """主迴圈每一幀呼叫一次。回傳實際送出的 (linear, angular)。"""
        if self._closed:
            return 0.0, 0.0
        previous_t = self._last_command_t
        self._last_command_t = self._clock()
        gated = False
        zero_reason = None
        if self._odom_is_stale():
            linear, angular = 0.0, 0.0
            gated = True
            zero_reason = "odom_stale"
            self.stats.odom_gated += 1
            self._note("odom_stale")
        elif self._web_paused:
            linear, angular = 0.0, 0.0
            zero_reason = "web_pause"
            self.stats.web_paused += 1
            self._note("web_pause")
        else:
            linear = max(-self.max_linear, min(self.max_linear, float(linear_x)))
            angular = max(-self.max_angular, min(self.max_angular, float(angular_z)))
        if self._logger is None:
            self._send(linear, angular)
        else:
            now = self._last_command_t
            if previous_t is not None and now - previous_t > self.stall_threshold_s:
                self._log("stall", None, None, False, None, None, frame_number,
                          stall_s=now - previous_t, t=now)
            publish_s = self._send_timed(linear, angular)
            self._log("main", (linear_x, angular_z), (linear, angular), gated,
                      zero_reason, publish_s, frame_number, t=now)
        self.stats.commands += 1
        if linear != 0.0 or angular != 0.0:
            self.stats.nonzero += 1
        return linear, angular

    def watchdog_tick(self) -> Optional[str]:
        """看門狗每一拍呼叫。送了零就回傳原因，否則 None。"""
        if self._closed:
            return None
        reason = None
        last = self._last_command_t
        if last is None or self._clock() - last > self.command_timeout_s:
            reason = "command_timeout"
        elif self._odom_is_stale():
            reason = "odom_stale"
        if reason is not None:
            if self._logger is None:
                self._send(0.0, 0.0)
            else:
                publish_s = self._send_timed(0.0, 0.0)
                self._log("watchdog", None, (0.0, 0.0), False, reason, publish_s)
            self.stats.watchdog_zero += 1
            self._note("watchdog_" + reason)
        return reason

    # -- 看門狗執行緒 -------------------------------------------------------------------
    def start_watchdog(self, rate_hz: float = 20.0) -> None:
        period = 1.0 / rate_hz

        def loop():
            while not self._stop.wait(period):
                try:
                    self.watchdog_tick()
                except Exception:  # noqa: BLE001 - 看門狗本身不能死
                    pass

        self._thread = threading.Thread(target=loop, name="follow-cmd-watchdog", daemon=True)
        self._thread.start()

    def stop_watchdog(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    # -- 結束 ------------------------------------------------------------------------
    def shutdown_zero(self, count: int = 5, interval_s: float = 0.02,
                      sleep: Callable[[float], None] = time.sleep) -> list[str]:
        """先停看門狗，再連送 count 次零速度。可以重複呼叫，只會送一輪。

        任何一次發布失敗（例如 rclpy 的 RCLError：context 已失效）只記錄、不往外拋，
        其餘幾次照送；回傳失敗訊息的清單，全部成功時是空清單。
        """
        if self._closed:
            return []
        errors: list[str] = []
        try:
            self.stop_watchdog()
            for i in range(count):
                try:
                    if self._logger is None:
                        self._send(0.0, 0.0)
                    else:
                        publish_s = self._send_timed(0.0, 0.0)
                        self._log("shutdown", None, (0.0, 0.0), False, "shutdown", publish_s)
                    self.stats.shutdown_zero += 1
                except Exception as exc:  # noqa: BLE001 - 結束流程不能因為發布失敗而中斷
                    errors.append(f"shutdown_zero[{i}]: {exc!r}")
                if i + 1 < count:
                    sleep(interval_s)
        finally:
            self._closed = True
        return errors


__all__ = ["BridgeStats", "CommandBridge"]
