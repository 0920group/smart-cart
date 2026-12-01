"""web link（FOLLOW_WEB_LINK，預設關閉）：API v1、驗證、錯誤碼、執行緒安全的指令套用。

全部只綁 127.0.0.1 的隨機埠，不碰 ROS。
"""
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeScorer, make_person
from follow.config import Config
from follow.diagnostics import TransitionReason
from follow.pipeline import FollowPipeline
from follow.ros2.bridge import CommandBridge
from follow.state_machine import FollowStateMachine
from follow.types import State, StepInput
from follow.web_link import WebLink, WebLinkError, WebLinkHooks, read_token

REPO = Path(__file__).resolve().parents[1]
TOKEN = "test-token-abc"


# --- 小工具 ------------------------------------------------------------------------------
def req(link, method, path, body=None, token=None, raw=None, headers=None):
    host, port = link.bound[0]
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    r = urllib.request.Request(f"http://{host}:{port}{path}", data=data, method=method)
    if token is not None:
        r.add_header("X-Follow-Token", token)
    if data is not None:
        r.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        r.add_header(k, v)
    try:
        with urllib.request.urlopen(r, timeout=3) as resp:
            return resp.status, json.loads(resp.read()), resp.headers
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), e.headers


@pytest.fixture
def link():
    lk = WebLink(TOKEN, ["127.0.0.1"], 0, command_wait_s=0.2)
    lk.start()
    yield lk
    lk.stop()


class Loop:
    """模擬 runner 主迴圈：背景執行緒每 20 ms 跑 before_step → pipeline.step → bridge → after_step。"""

    def __init__(self, link, pipeline, bridge):
        self.hooks = WebLinkHooks(link, pipeline, bridge=bridge)
        self.pipeline, self.bridge = pipeline, bridge
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.t = 0.0
        self.persons = []
        self.sent = []
        self.events = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def tick(self):
        with self._lock:
            ev = self.hooks.before_step(self.t)
            res = self.pipeline.step(StepInput(now=self.t, persons=list(self.persons),
                                               depth={p.track_id: 2.0 for p in self.persons}, frame=self.frame))
            if ev:
                res.events.extend(ev)
            self.events.extend(res.events)
            self.sent.append(self.bridge.publish_command(res.command.linear_x, res.command.angular_z))
            self.hooks.after_step(res)
            self.t += 0.05
            return res

    def _run(self):
        while not self._stop.wait(0.02):
            self.tick()

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join(2)


@pytest.fixture
def following(link, config):
    """已綁定、FOLLOWING、目標在 2.5 m（會往前走）的管線＋主迴圈。"""
    pipe = FollowPipeline(config=config, scorer=FakeScorer(scores={1: 0.95}))
    published = []
    bridge = CommandBridge(lambda a, b: published.append((a, b)), max_linear=0.3, max_angular=1.0,
                           odom_is_stale=lambda: False)
    loop = Loop(link, pipe, bridge)
    loop.persons = [make_person(track_id=1, gesture=True)]
    for _ in range(config.bind_frames + 2):
        loop.tick()
    loop.persons = [make_person(track_id=1)]
    for _ in range(3):
        loop.tick()
    assert pipe.state_machine.state is State.FOLLOWING
    loop.start()
    yield loop
    loop.stop()


def wait_until(fn, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.02)
    return False


# --- 格式 ---------------------------------------------------------------------------------
def test_health(link):
    status, body, headers = req(link, "GET", "/api/v1/health")
    assert status == 200 and body == {"ok": True, "version": "v1"}
    assert headers["Content-Type"].startswith("application/json")


def test_state_format_before_and_after_snapshot(link):
    status, body, _ = req(link, "GET", "/api/v1/state")
    assert status == 200
    expected = {"ok", "version", "ts", "age_s", "state", "paused", "target_id", "distance_m", "reid_score",
                "loop_hz", "guard", "last_command"}
    assert set(body) == expected
    assert body["ts"] is None and body["age_s"] is None
    link.update(state="FOLLOWING", paused=False, target_id=3, distance_m=1.5, reid_score=0.9, loop_hz=15.0,
                guard={"action": "pass", "nearest_front_m": 1.2, "scale": 1.0, "scan_age_s": 0.05})
    status, body, _ = req(link, "GET", "/api/v1/state")
    assert body["state"] == "FOLLOWING" and body["target_id"] == 3 and body["guard"]["action"] == "pass"
    assert isinstance(body["ts"], float) and 0 <= body["age_s"] < 1.0


def test_state_with_running_loop(following, link):
    assert wait_until(lambda: req(link, "GET", "/api/v1/state")[1]["loop_hz"] is not None)
    _, body, _ = req(link, "GET", "/api/v1/state")
    assert body["state"] in ("FOLLOWING", "WAITING") and body["target_id"] == 1
    assert body["distance_m"] == 2.0 and body["paused"] is False and body["guard"] is None
    assert body["loop_hz"] > 1.0


# --- 驗證與錯誤碼 ---------------------------------------------------------------------------
def test_post_without_token_is_401(link):
    status, body, _ = req(link, "POST", "/api/v1/pause")
    assert status == 401 and body["ok"] is False and body["error"] == "unauthorized"


def test_post_with_wrong_token_is_401(link):
    status, body, _ = req(link, "POST", "/api/v1/pause", token="nope")
    assert status == 401
    assert link.drain() == []


def test_post_with_token_is_200(link):
    status, body, _ = req(link, "POST", "/api/v1/pause", token=TOKEN, body={"source": "pytest"})
    assert status == 200 and body["ok"] is True and body["accepted"] == "pause"
    assert body["applied"] is False            # 沒有主迴圈，等不到套用
    cmds = link.drain()
    assert [(c.cmd, c.source) for c in cmds] == [("pause", "pytest")]


def test_empty_body_is_allowed(link):
    status, body, _ = req(link, "POST", "/api/v1/resume", token=TOKEN)
    assert status == 200 and link.drain()[0].source == "api"


@pytest.mark.parametrize("raw", [b"{not json", b"[1,2]", json.dumps({"source": "x" * 33}).encode(),
                                 json.dumps({"source": 5}).encode(), b"\xff\xfe"])
def test_bad_body_is_400(link, raw):
    status, body, _ = req(link, "POST", "/api/v1/pause", token=TOKEN, raw=raw)
    assert status == 400 and body["error"] == "bad_request"
    assert link.drain() == []


def test_body_over_1kb_is_400(link):
    raw = json.dumps({"source": "a", "pad": "x" * 1100}).encode()
    status, body, _ = req(link, "POST", "/api/v1/pause", token=TOKEN, raw=raw)
    assert status == 400


def test_unknown_path_is_404(link):
    for method, path in (("GET", "/"), ("GET", "/api/v1/nope"), ("POST", "/api/v2/pause"),
                         ("GET", "/api/v1/state/extra")):
        status, body, _ = req(link, method, path, token=TOKEN, raw=b"" if method == "POST" else None)
        assert status == 404 and body["error"] == "not_found", path


def test_wrong_method_is_405(link):
    assert req(link, "GET", "/api/v1/pause")[0] == 405
    assert req(link, "POST", "/api/v1/state", token=TOKEN, raw=b"")[0] == 405
    assert req(link, "DELETE", "/api/v1/release", token=TOKEN)[0] == 405
    assert req(link, "PUT", "/api/v1/health")[0] == 405


def test_rate_limit_is_429():
    link = WebLink(TOKEN, ["127.0.0.1"], 0, command_wait_s=0.0)     # 不等主迴圈，6 次都落在 1 秒內
    link.start()
    try:
        _rate_limit_body(link)
    finally:
        link.stop()


def _rate_limit_body(link):
    codes = [req(link, "POST", "/api/v1/pause", token=TOKEN)[0] for _ in range(6)]
    assert codes[:5] == [200] * 5 and codes[5] == 429
    assert req(link, "POST", "/api/v1/resume", token=TOKEN)[0] == 200      # 另一個指令另外計
    time.sleep(1.05)
    assert req(link, "POST", "/api/v1/pause", token=TOKEN)[0] == 200


def test_token_compare_uses_hmac(monkeypatch, link):
    calls = []
    import follow.web_link as W
    real = W.hmac.compare_digest
    monkeypatch.setattr(W.hmac, "compare_digest", lambda a, b: calls.append(1) or real(a, b))
    req(link, "POST", "/api/v1/pause", token=TOKEN)
    assert calls


# --- 指令的效果 -------------------------------------------------------------------------------
def test_pause_zeroes_bridge_and_resume_restores(following, link):
    assert wait_until(lambda: following.sent and following.sent[-1][0] > 0.0), "FOLLOWING 應該在前進"
    status, body, _ = req(link, "POST", "/api/v1/pause", token=TOKEN, body={"source": "pytest"})
    assert status == 200 and body["applied"] is True and body["paused"] is True
    n = len(following.sent)
    assert wait_until(lambda: len(following.sent) > n + 5)
    assert all(s == (0.0, 0.0) for s in following.sent[n:])
    assert following.pipeline.state_machine.state in (State.FOLLOWING, State.WAITING), "狀態機照常運作"
    assert following.bridge.stats.reasons.get("web_pause", 0) > 0
    _, st, _ = req(link, "GET", "/api/v1/state")
    assert st["paused"] is True and st["last_command"]["cmd"] == "pause" and st["last_command"]["source"] == "pytest"
    # 冪等：再 pause 一次沒事
    assert req(link, "POST", "/api/v1/pause", token=TOKEN)[1]["paused"] is True

    status, body, _ = req(link, "POST", "/api/v1/resume", token=TOKEN)
    assert status == 200 and body["paused"] is False and body["state"] in ("FOLLOWING", "WAITING")
    assert wait_until(lambda: following.sent[-1][0] > 0.0), "resume 後恢復輸出"
    ev = [e for e in following.events if e.startswith("WEB_CMD")]
    assert ev[0].startswith("WEB_CMD pause source=pytest") and "paused=0->1" in ev[0]


def test_release_goes_idle_and_clears_pause(following, link):
    req(link, "POST", "/api/v1/pause", token=TOKEN)
    status, body, _ = req(link, "POST", "/api/v1/release", token=TOKEN, body={"source": "web"})
    assert status == 200 and body["state"] == "IDLE" and body["paused"] is False
    assert following.pipeline.state_machine.state is State.IDLE
    assert following.pipeline.state_machine.target_id is None
    assert following.bridge.web_paused is False
    assert wait_until(lambda: req(link, "GET", "/api/v1/state")[1]["target_id"] is None)
    assert any(e.startswith("-> IDLE (web release (web))") for e in following.events)
    # 冪等：IDLE 時再 release 也是 200
    assert req(link, "POST", "/api/v1/release", token=TOKEN)[1]["state"] == "IDLE"


def test_resume_does_not_change_state(following, link):
    req(link, "POST", "/api/v1/release", token=TOKEN)
    assert req(link, "POST", "/api/v1/resume", token=TOKEN)[1]["state"] == "IDLE"


def test_http_thread_never_touches_state_machine(link, config):
    """沒有主迴圈時，POST 只會進佇列，狀態機和 bridge 都不變。"""
    pipe = FollowPipeline(config=config, scorer=FakeScorer())
    bridge = CommandBridge(lambda a, b: None, max_linear=0.3, max_angular=1.0, odom_is_stale=lambda: False)
    WebLinkHooks(link, pipe, bridge=bridge)
    pipe.state_machine.state = State.FOLLOWING
    req(link, "POST", "/api/v1/release", token=TOKEN)
    req(link, "POST", "/api/v1/pause", token=TOKEN)
    assert pipe.state_machine.state is State.FOLLOWING and bridge.web_paused is False


# --- 狀態機 release ----------------------------------------------------------------------------
def test_state_machine_release_is_idempotent(config):
    frame = np.zeros((720, 1280, 3), np.uint8)
    scorer = FakeScorer(scores={1: 0.93})
    sm = FollowStateMachine(config, scorer=scorer)
    t = 0.0
    for _ in range(config.bind_frames + 1):
        sm.step(StepInput(now=t, persons=[make_person(track_id=1, gesture=True)], depth={1: 2.0}, frame=frame))
        t += 0.1
    assert sm.state is State.FOLLOWING
    assert sm.release(t, "test") is True
    assert sm.state is State.IDLE and sm.target_id is None and scorer.sample_count == 0
    assert sm.release(t, "test") is False
    out = sm.step(StepInput(now=t + 0.1, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.state is State.IDLE and out.transition.reason is TransitionReason.EXTERNAL_RELEASE
    assert "-> IDLE (test)" in out.events
    out = sm.step(StepInput(now=t + 0.2, persons=[make_person(track_id=1)], depth={1: 2.0}, frame=frame))
    assert out.transition is None and out.events == []


def test_bridge_pause_gate_only_zeroes(config):
    sent = []
    b = CommandBridge(lambda a, c: sent.append((a, c)), max_linear=0.3, max_angular=1.0,
                      odom_is_stale=lambda: False)
    assert b.publish_command(0.2, 0.5) == (0.2, 0.5)
    b.set_web_paused(True)
    assert b.publish_command(0.2, 0.5) == (0.0, 0.0)
    assert b.publish_command(-0.2, -0.5) == (0.0, 0.0)
    b.set_web_paused(False)
    assert b.publish_command(0.2, 0.5) == (0.2, 0.5)
    assert b.stats.web_paused == 2 and b.stats.odom_gated == 0


def test_bridge_odom_stale_takes_precedence_in_log(config):
    rows = []

    class L:
        def log(self, r):
            rows.append(r)
    b = CommandBridge(lambda a, c: None, max_linear=0.3, max_angular=1.0, odom_is_stale=lambda: True, logger=L())
    b.set_web_paused(True)
    b.publish_command(0.2, 0.0)
    b2 = CommandBridge(lambda a, c: None, max_linear=0.3, max_angular=1.0, odom_is_stale=lambda: False, logger=L())
    b2.set_web_paused(True)
    b2.publish_command(0.2, 0.0)
    assert rows[0]["zero_reason"] == "odom_stale" and rows[0]["odom_gated"] is True
    assert rows[1]["zero_reason"] == "web_pause" and rows[1]["odom_gated"] is False
    assert rows[1]["sent_linear"] == 0.0 and rows[1]["req_linear"] == 0.2


# --- 綁定、token、旗標 ---------------------------------------------------------------------------
def test_unavailable_bind_address_is_skipped():
    lk = WebLink(TOKEN, ["203.0.113.77", "127.0.0.1"], 0, log=lambda m: None)
    try:
        bound = lk.start()
        assert [a for a, _ in bound] == ["127.0.0.1"]
        assert lk.bind_errors and "203.0.113.77" in lk.bind_errors[0]
    finally:
        lk.stop()


def test_all_binds_failing_raises():
    lk = WebLink(TOKEN, ["203.0.113.77"], 0, log=lambda m: None)
    with pytest.raises(WebLinkError):
        lk.start()


def test_read_token(tmp_path):
    p = tmp_path / "tok"
    p.write_text("  abc123\n")
    assert read_token(str(p)) == "abc123"
    with pytest.raises(WebLinkError):
        read_token(str(tmp_path / "missing"))
    (tmp_path / "empty").write_text("\n")
    with pytest.raises(WebLinkError):
        read_token(str(tmp_path / "empty"))


def test_runner_start_without_token_file_disables_but_follows(tmp_path, config, capsys):
    from follow.runner import start_web_link
    cfg = replace(config, follow_web_link=True, follow_web_port=0,
                  follow_web_token_file=str(tmp_path / "missing_token"))
    pipe = FollowPipeline(config=cfg, scorer=FakeScorer(scores={1: 0.95}))
    before = threading.active_count()
    hooks, info = start_web_link(cfg, pipe, None, None, None)
    assert hooks is None and info["enabled"] is False and "token" in info["error"]
    assert threading.active_count() == before
    assert "web link 未啟動" in capsys.readouterr().err
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i in range(cfg.bind_frames + 2):          # 跟隨照常
        r = pipe.step(StepInput(now=i * 0.1, persons=[make_person(track_id=1, gesture=True)], depth={1: 2.0},
                                frame=frame))
    assert r.state is State.FOLLOWING


def test_runner_start_with_bad_bind_disables(tmp_path, config):
    from follow.runner import start_web_link
    tok = tmp_path / "t"
    tok.write_text(TOKEN)
    cfg = replace(config, follow_web_link=True, follow_web_port=0, follow_web_bind="203.0.113.77",
                  follow_web_token_file=str(tok))
    hooks, info = start_web_link(cfg, FollowPipeline(config=cfg, scorer=FakeScorer()), None, None, None)
    assert hooks is None and "綁定" in info["error"]


def test_runner_start_ok_and_safe_hooks_disable_on_exception(tmp_path, config):
    from follow.runner import SafeWebHooks, start_web_link
    tok = tmp_path / "t"
    tok.write_text(TOKEN)
    cfg = replace(config, follow_web_link=True, follow_web_port=0, follow_web_token_file=str(tok))
    pipe = FollowPipeline(config=cfg, scorer=FakeScorer())
    hooks, info = start_web_link(cfg, pipe, None, None, None)
    try:
        assert hooks is not None and info["enabled"] is True
        assert req(hooks.link, "GET", "/api/v1/state")[1]["state"] == "IDLE"
        safe = SafeWebHooks(hooks, info)

        def boom(now):
            raise RuntimeError("boom")
        hooks.before_step = boom
        assert safe.before_step(0.0) is None and safe.disabled is True
        assert "boom" in info["error"]
        assert safe.before_step(0.1) is None and safe.after_step(None) is None    # 停用後什麼都不做
    finally:
        hooks.link.stop()


def test_config_defaults_and_env(monkeypatch):
    c = Config()
    assert (c.follow_web_link, c.follow_web_port, c.follow_web_bind, c.follow_web_token_file) == (
        False, 8765, "127.0.0.1", "~/.config/follow/web_token")
    monkeypatch.setenv("FOLLOW_WEB_LINK", "1")
    monkeypatch.setenv("FOLLOW_WEB_BIND", "127.0.0.1,172.18.0.1")
    monkeypatch.setenv("FOLLOW_WEB_PORT", "9000")
    c = Config()
    assert c.follow_web_link and c.follow_web_bind == "127.0.0.1,172.18.0.1" and c.follow_web_port == 9000
    with pytest.raises(ValueError):
        replace(c, follow_web_port=70000)


def test_flag_off_opens_nothing():
    """旗標關閉：runner 不 import follow.web_link、不開執行緒、不開埠。在乾淨的子行程裡檢查。"""
    code = r"""
import sys, threading
from follow.config import Config
from follow import runner
c = Config()
assert c.follow_web_link is False
assert 'follow.web_link' not in sys.modules, 'imported at module load'
n = threading.active_count()
# 走到 main() 裡 web link 的那一段：只有 config.follow_web_link 為真才呼叫 start_web_link
src = open(runner.__file__).read()
assert 'if config.follow_web_link:\n        web_hooks, web_info = start_web_link(' in src
assert 'follow.web_link' not in sys.modules and threading.active_count() == n
args = runner.parse_args(['--bag', 'x.db3', '--out-dir', '/tmp/x', '--detector', 'd'])
assert args.web_link is False
print('OK')
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
    assert out.returncode == 0, out.stderr
    assert "OK" in out.stdout


def test_run_without_hooks_is_unchanged():
    """run() 的 pre_step／post_step 預設 None：簽名相容、不呼叫任何東西。"""
    import inspect
    from follow.runner import run
    sig = inspect.signature(run)
    assert sig.parameters["pre_step"].default is None and sig.parameters["post_step"].default is None
