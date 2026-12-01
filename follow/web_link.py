"""web link：給網頁（Flask 代理）與 tools/follow_ctl.py 用的跟隨狀態／指令服務（FOLLOW_WEB_LINK，預設關閉）。

API v1 的完整規格在 docs/web_link.md。這裡只用 Python 標準函式庫。

執行緒模型（安全規則）：
  - HTTP 由 ThreadingHTTPServer 在 daemon 執行緒處理。HTTP 執行緒只做兩件事：
    讀快照（加鎖複製一份）、把指令放進 queue.Queue（非阻塞）。**絕不碰狀態機或 ROS。**
  - runner 主迴圈每一幀在 pipeline.step() 之前呼叫 WebLinkHooks.before_step()：取出指令並套用
    （pause／resume 設 bridge 的暫停旗標，release 呼叫 pipeline.release()）；step 之後呼叫
    after_step() 更新快照。快照只讀 step 的結果，不影響任何決策。
  - POST 的 HTTP 執行緒最多等 COMMAND_WAIT_S，讓主迴圈套用完指令後回報執行後的狀態；
    主迴圈卡住時照樣回應（applied=false），指令留在佇列裡，下一幀套用。
  - 網頁能下的指令只會讓車更安全：pause 只歸零；resume 只解除網頁自己的暫停，不繞過任何閘門；
    release 回 IDLE。跟隨運作不依賴網頁：沒有心跳要求，網頁斷線不影響跟隨。
"""
from __future__ import annotations

import hmac
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

API_VERSION = "v1"
PREFIX = "/api/v1"
COMMANDS = ("pause", "resume", "release")
GET_PATHS = ("health", "state")
MAX_BODY = 1024
MAX_SOURCE_LEN = 32
RATE_LIMIT_PER_S = 5
COMMAND_WAIT_S = 0.5
QUEUE_MAX = 32
DEFAULT_TOKEN_FILE = "~/.config/follow/web_token"


class WebLinkError(RuntimeError):
    """web link 無法啟動（token 檔、綁定）。呼叫端記錄後停用 web link，跟隨照常。"""


def read_token(path: str) -> str:
    p = os.path.expanduser(path)
    try:
        with open(p) as fh:
            token = fh.read().strip()
    except OSError as exc:
        raise WebLinkError(f"讀不到 token 檔 {p}：{exc.strerror or exc}") from None
    if not token:
        raise WebLinkError(f"token 檔 {p} 是空的")
    return token


@dataclass
class PendingCommand:
    cmd: str
    source: str
    ts: float
    done: threading.Event
    result: Optional[dict] = None


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    link: "WebLink"


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    server_version = "follow-web-link/" + API_VERSION
    sys_version = ""

    def log_message(self, *args) -> None:      # 不印 access log
        pass

    # -- 回應 ------------------------------------------------------------------------
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, error: str, message: str) -> None:
        self._send(status, {"ok": False, "version": API_VERSION, "error": error, "message": message})

    def _route(self) -> Optional[str]:
        path = self.path.split("?", 1)[0].rstrip("/")
        if not path.startswith(PREFIX + "/"):
            return None
        name = path[len(PREFIX) + 1:]
        return name if name in GET_PATHS or name in COMMANDS else None

    def _dispatch(self, method: str) -> None:
        link = self.server.link
        try:
            name = self._route()
            if name is None:
                self._error(404, "not_found", f"未知路徑 {self.path}")
                return
            if name in GET_PATHS:
                if method != "GET":
                    self._error(405, "method_not_allowed", f"{PREFIX}/{name} 只接受 GET")
                    return
                self._send(200, link.health() if name == "health" else link.state())
                return
            if method != "POST":
                self._error(405, "method_not_allowed", f"{PREFIX}/{name} 只接受 POST")
                return
            self._post(link, name)
        except Exception as exc:  # noqa: BLE001 - HTTP 執行緒不能把例外丟出去
            link.note_error(f"handler: {exc!r}")
            try:
                self._error(500, "internal_error", "web link 內部錯誤")
            except Exception:  # noqa: BLE001
                pass

    def _post(self, link: "WebLink", cmd: str) -> None:
        if not link.check_token(self.headers.get("X-Follow-Token")):
            link.count("unauthorized")
            self._error(401, "unauthorized", "缺少 X-Follow-Token 或 token 錯誤")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._error(400, "bad_request", "Content-Length 不是整數")
            return
        if length > MAX_BODY:
            self._error(400, "bad_request", f"body 超過 {MAX_BODY} bytes")
            return
        source = "api"
        if length > 0:
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._error(400, "bad_request", "body 不是合法 JSON")
                return
            if not isinstance(body, dict):
                self._error(400, "bad_request", "body 必須是 JSON 物件")
                return
            if "source" in body:
                src = body["source"]
                if not isinstance(src, str) or not 0 < len(src) <= MAX_SOURCE_LEN:
                    self._error(400, "bad_request", f"source 必須是 1–{MAX_SOURCE_LEN} 字的字串")
                    return
                source = src
        if not link.allow(cmd):
            self._error(429, "rate_limited", f"{cmd} 每秒最多 {RATE_LIMIT_PER_S} 次")
            return
        pending = link.submit(cmd, source)
        if pending is None:
            self._error(503, "busy", "指令佇列已滿，稍後再試")
            return
        applied = pending.done.wait(link.command_wait_s)
        snap = link.state()
        result = pending.result or {}
        self._send(200, {"ok": True, "version": API_VERSION, "accepted": cmd, "applied": applied,
                         "state": result.get("state_after", snap.get("state")),
                         "paused": result.get("paused_after", snap.get("paused"))})

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch("PATCH")


class WebLink:
    """HTTP 服務本體：快照（加鎖）、指令佇列、驗證、速率限制。不知道狀態機與 ROS 的存在。"""

    def __init__(self, token: str, binds: list[str], port: int, *,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 command_wait_s: float = COMMAND_WAIT_S, log: Callable[[str], None] = None):
        if not token:
            raise WebLinkError("token 是空的")
        self._token = token.encode("utf-8")
        self.binds = [b.strip() for b in binds if b.strip()]
        self.port = int(port)
        self._clock = clock
        self._wall = wall
        self.command_wait_s = command_wait_s
        self._log = log or (lambda msg: print(msg, file=sys.stderr))
        self._lock = threading.Lock()
        self._snapshot: dict[str, Any] = {
            "ts": None, "state": None, "paused": False, "target_id": None, "distance_m": None,
            "reid_score": None, "loop_hz": None, "guard": None, "last_command": None}
        self._queue: "queue.Queue[PendingCommand]" = queue.Queue(maxsize=QUEUE_MAX)
        self._recent: dict[str, deque] = {c: deque() for c in COMMANDS}
        self._servers: list[_Server] = []
        self._threads: list[threading.Thread] = []
        self.bound: list[tuple[str, int]] = []
        self.bind_errors: list[str] = []
        self.counts: dict[str, int] = {"unauthorized": 0, "rate_limited": 0}
        self.errors: list[str] = []

    # -- 生命週期 ---------------------------------------------------------------------
    def start(self) -> list[tuple[str, int]]:
        """逐一綁定；個別失敗記警告後繼續。全部失敗丟 WebLinkError。回傳成功的 (位址, 埠)。"""
        for addr in self.binds:
            try:
                srv = _Server((addr, self.port), _Handler)
            except OSError as exc:
                msg = f"{addr}:{self.port} 綁定失敗：{exc.strerror or exc}"
                self.bind_errors.append(msg)
                self._log(f"警告：web link {msg}，略過這個位址")
                continue
            srv.link = self
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.2},
                                 name=f"follow-web-link-{addr}", daemon=True)
            t.start()
            self._servers.append(srv)
            self._threads.append(t)
            self.bound.append(srv.server_address[:2])
        if not self._servers:
            raise WebLinkError("所有綁定位址都失敗：" + "；".join(self.bind_errors or ["沒有位址"]))
        return list(self.bound)

    def stop(self) -> None:
        for srv in self._servers:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:  # noqa: BLE001
                pass
        for t in self._threads:
            t.join(timeout=1.0)
        self._servers.clear()
        self._threads.clear()

    # -- HTTP 執行緒用 ----------------------------------------------------------------
    def check_token(self, given: Optional[str]) -> bool:
        if not given:
            return False
        return hmac.compare_digest(given.encode("utf-8"), self._token)

    def allow(self, cmd: str) -> bool:
        now = self._clock()
        with self._lock:
            q = self._recent[cmd]
            while q and now - q[0] >= 1.0:
                q.popleft()
            if len(q) >= RATE_LIMIT_PER_S:
                self.counts["rate_limited"] += 1
                return False
            q.append(now)
            return True

    def submit(self, cmd: str, source: str) -> Optional[PendingCommand]:
        p = PendingCommand(cmd=cmd, source=source, ts=self._wall(), done=threading.Event())
        try:
            self._queue.put_nowait(p)
        except queue.Full:
            return None
        return p

    def health(self) -> dict:
        return {"ok": True, "version": API_VERSION}

    def state(self) -> dict:
        with self._lock:
            snap = dict(self._snapshot)
            if snap["guard"] is not None:
                snap["guard"] = dict(snap["guard"])
            if snap["last_command"] is not None:
                snap["last_command"] = dict(snap["last_command"])
        ts = snap["ts"]
        snap["age_s"] = None if ts is None else round(max(0.0, self._wall() - ts), 3)
        return {"ok": True, "version": API_VERSION, **snap}

    def count(self, key: str) -> None:
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + 1

    def note_error(self, msg: str) -> None:
        with self._lock:
            if len(self.errors) < 50:
                self.errors.append(msg)

    # -- 主迴圈用 --------------------------------------------------------------------
    def drain(self) -> list[PendingCommand]:
        out = []
        while True:
            try:
                out.append(self._queue.get_nowait())
            except queue.Empty:
                return out

    def update(self, **fields) -> None:
        with self._lock:
            self._snapshot.update(fields)
            self._snapshot["ts"] = self._wall()


def _round(v, nd=3):
    return None if v is None else round(float(v), nd)


class WebLinkHooks:
    """runner 主迴圈與 WebLink 之間的接點。所有方法都只在主迴圈執行緒呼叫。

    bridge 是 CommandBridge（沒有 --ros2 時是 None，pause 不影響輸出，只記錄）；pipeline 要有
    release(now, reason) 與 state_machine.state；guard_status 回傳 (dict, 年齡) 或 None。
    cmd_logger 有就把指令也寫進 cmd_log.csv（source=web_<cmd>）。
    """

    def __init__(self, link: WebLink, pipeline, bridge=None, guard_status=None, cmd_logger=None,
                 clock: Callable[[], float] = time.monotonic):
        self.link = link
        self.pipeline = pipeline
        self.bridge = bridge
        self.guard_status = guard_status
        self.cmd_logger = cmd_logger
        self._clock = clock
        self._paused = False
        self._last_t: Optional[float] = None
        self._hz: Optional[float] = None
        self._reid_score: Optional[float] = None
        self._last_command: Optional[dict] = None
        self.history: list[dict] = []
        self._frame_number = None

    @property
    def paused(self) -> bool:
        return self._paused

    def _set_paused(self, value: bool) -> None:
        self._paused = value
        if self.bridge is not None:
            self.bridge.set_web_paused(value)

    def _state(self) -> str:
        return self.pipeline.state_machine.state.value

    def before_step(self, now: float) -> list[str]:
        """取出並套用所有指令。回傳要併進這一幀 per_frame events 的字串。"""
        events = []
        for p in self.link.drain():
            before_state, before_paused = self._state(), self._paused
            if p.cmd == "pause":
                self._set_paused(True)
            elif p.cmd == "resume":
                self._set_paused(False)
            elif p.cmd == "release":
                self.pipeline.release(now, f"web release ({p.source})")
                self._set_paused(False)
            after_state, after_paused = self._state(), self._paused
            rec = {"cmd": p.cmd, "source": p.source, "ts": p.ts, "t_rel_s": round(now, 4),
                   "state_before": before_state, "state_after": after_state,
                   "paused_before": before_paused, "paused_after": after_paused}
            self.history.append(rec)
            self._last_command = {"cmd": p.cmd, "source": p.source, "ts": p.ts}
            events.append(f"WEB_CMD {p.cmd} source={p.source} ts={p.ts:.3f} "
                          f"state={before_state}->{after_state} "
                          f"paused={int(before_paused)}->{int(after_paused)}")
            if self.cmd_logger is not None:
                self.cmd_logger.log({"source": f"web_{p.cmd}", "t_mono": self._clock(),
                                     "zero_reason": f"{before_state}->{after_state} "
                                                    f"paused={int(before_paused)}->{int(after_paused)} "
                                                    f"src={p.source}"})
            p.result = {"state_after": after_state, "paused_after": after_paused}
            p.done.set()
        if events:
            self.link.update(state=self._state(), paused=self._paused,
                             last_command=self._last_command)
        return events

    def after_step(self, result) -> None:
        """step 之後更新快照。只讀 result，不改任何東西。"""
        now = self._clock()
        if self._last_t is not None:
            dt = now - self._last_t
            if dt > 0:
                inst = 1.0 / dt
                self._hz = inst if self._hz is None else 0.9 * self._hz + 0.1 * inst
        self._last_t = now
        state = result.state.value
        reid = getattr(result.diagnostics, "reid", None)
        if state == "IDLE":
            self._reid_score = None
        elif reid is not None and getattr(reid, "score", None) is not None:
            self._reid_score = reid.score
        guard = None
        if self.guard_status is not None:
            try:
                got = self.guard_status()
            except Exception:  # noqa: BLE001 - 拿不到就是 null
                got = None
            if got is not None and got[0]:
                g = got[0]
                guard = {"action": g.get("action"), "nearest_front_m": g.get("nearest_front_m"),
                         "scale": g.get("scale"), "scan_age_s": g.get("scan_age_s")}
        self.link.update(state=state, paused=self._paused,
                         target_id=None if result.target_id is None else int(result.target_id),
                         distance_m=_round(result.distance_m),
                         reid_score=_round(self._reid_score, 4),
                         loop_hz=_round(self._hz, 2), guard=guard, last_command=self._last_command)
        # FOLLOW_SEARCH（預設關閉）：對外 state 仍是 LOST，子狀態放在 search；關閉時不加這個欄位
        if getattr(self.pipeline, "search", None) is not None:
            try:
                self.link.update(search=self.pipeline.search_snapshot())
            except Exception:  # noqa: BLE001 - 只是觀測，拿不到就略過
                pass

    def stats(self) -> dict:
        return {"bound": [f"{a}:{p}" for a, p in self.link.bound], "bind_errors": list(self.link.bind_errors),
                "commands": list(self.history), "counts": dict(self.link.counts),
                "errors": list(self.link.errors), "paused_at_end": self._paused,
                "loop_hz_ema": _round(self._hz, 2)}


__all__ = ["API_VERSION", "COMMANDS", "DEFAULT_TOKEN_FILE", "WebLink", "WebLinkError", "WebLinkHooks",
           "read_token"]
