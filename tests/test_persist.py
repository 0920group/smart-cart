"""follow/persist.py 與 --persist-logs：邊跑邊寫、定期 flush／fsync、中途被殺保留內容、關閉時不改內容。"""
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from follow.persist import FrameRowStreamer, PeriodicSync, write_partial_meta
from follow.ros2.cmd_log import FIELDS, CmdLogger
from follow.runner import CSV_FIELDS, config_override_note, control_config_fields, write_rows
from follow.config import Config


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class _Fh:
    def __init__(self, path):
        self._fh = open(path, "w")

    def flush(self):
        self._fh.flush()

    def fileno(self):
        return self._fh.fileno()


def test_periodic_sync_intervals(tmp_path):
    clock = _Clock()
    sync = PeriodicSync(clock=clock)
    fh = _Fh(tmp_path / "x")
    sync.tick(fh)
    assert (sync.flushes, sync.fsyncs) == (0, 0)
    clock.t = 1.0
    sync.tick(fh)
    assert (sync.flushes, sync.fsyncs) == (1, 0)
    clock.t = 5.0
    sync.tick(fh)
    assert (sync.flushes, sync.fsyncs) == (2, 1)


def test_streamer_writes_header_immediately_and_rows(tmp_path):
    s = FrameRowStreamer(str(tmp_path), ["a", "b"])
    assert (tmp_path / "per_frame.csv").read_text().startswith("a,b")
    s.log({"a": 1, "b": 2})
    time.sleep(1.5)                # 1 s flush
    assert (tmp_path / "per_frame.csv").read_text().splitlines()[1] == "1,2"
    s.close()
    assert s.stats()["written"] == 1 and s.stats()["dropped_queue_full"] == 0


def test_streamer_drops_when_full_and_rewrite_restores(tmp_path):
    fields = list(CSV_FIELDS)
    rows = [{k: i for k in fields} for i in range(50)]
    s = FrameRowStreamer(str(tmp_path), fields, queue_max=2)
    for r in rows:
        s.log(r)
    s.close()
    write_rows(str(tmp_path), rows)
    streamed_then_full = (tmp_path / "per_frame.csv").read_bytes()
    plain = tmp_path / "plain"
    write_rows(str(plain), rows)
    assert streamed_then_full == (plain / "per_frame.csv").read_bytes()


def test_cmd_logger_default_vs_persist(tmp_path):
    for flag, d in ((False, tmp_path / "off"), (True, tmp_path / "on")):
        log = CmdLogger(str(d), **({"persist": True} if flag else {}))
        log.log({"source": "main", "t_mono": 1.0})
        if flag:
            time.sleep(1.5)
            assert "main" in (d / "cmd_log.csv").read_text()   # 不用等 close
        log.close()
    assert (tmp_path / "off/cmd_log.csv").read_bytes() == (tmp_path / "on/cmd_log.csv").read_bytes()
    assert len(next(csv.reader(open(tmp_path / "on/cmd_log.csv")))) == len(FIELDS)


def test_partial_meta_json(tmp_path):
    path = write_partial_meta(str(tmp_path), {"target_dist_m": 1.2, "p": Path("/x")})
    assert json.load(open(path))["target_dist_m"] == 1.2
    assert not (tmp_path / "meta.partial.json.tmp").exists()


def test_control_config_fields_have_target():
    d = control_config_fields(Config(target_dist_m=1.2))
    assert d["target_dist_m"] == 1.2 and "kp_linear" in d and "camera_lateral_m" in d


def test_banner_considers_environment():
    args = SimpleNamespace(gallery_mode=None, bind_rule=None, no_enroll_phase=False)
    assert config_override_note(args, {}) == ""
    assert "TARGET_DIST_M=1.2" in config_override_note(args, {"TARGET_DIST_M": "1.2", "HOME": "/x"})
    args.bind_rule = "r0"
    assert "bind_rule" in config_override_note(args, {})


def test_killed_process_keeps_rows(tmp_path):
    code = (
        "import sys,time\n"
        f"sys.path.insert(0,{str(Path(__file__).resolve().parents[1])!r})\n"
        "from follow.persist import FrameRowStreamer\n"
        f"s=FrameRowStreamer({str(tmp_path)!r},['i'])\n"
        "i=0\n"
        "while True:\n"
        "    s.log({'i':i}); i+=1; print(i,flush=True); time.sleep(0.05)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    time.sleep(3.0)
    os.kill(p.pid, signal.SIGKILL)
    out = p.communicate()[0].split()
    n = int(out[-1])
    lines = (tmp_path / "per_frame.csv").read_text().splitlines()
    assert lines[0] == "i"
    assert n - (len(lines) - 1) <= 30, (n, len(lines))        # 只少最後約 1 s 內的列（0.05 s 一列）
