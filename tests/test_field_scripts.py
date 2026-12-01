"""項目 3：現場腳本語法與 --dry-run。全部不連線：--dry-run 不會碰 tmux、ROS、樹莓派。"""
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ROBOT = REPO / "tools/robot"
SCRIPTS = ["session_start.sh", "session_stop.sh", "run_profile.sh", "deploy_guard.sh", "check_web_link_net.sh"]
PROFILES = sorted(p.stem for p in (ROBOT / "profiles").glob("*.env"))


def _run(*args, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("RPI_HOST", "FIELD_TMUX")}
    e.update(env or {})
    return subprocess.run(["bash", *map(str, args)], capture_output=True, text=True, env=e, timeout=30, cwd=REPO)


@pytest.mark.parametrize("name", SCRIPTS)
def test_bash_syntax(name):
    r = subprocess.run(["bash", "-n", str(ROBOT / name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("name", PROFILES)
def test_profile_header_and_syntax(name):
    text = (ROBOT / "profiles" / f"{name}.env").read_text()
    assert text.startswith("# " + name) and "風險" in text and "用途" in text
    assert "TARGET_DIST_M=1.2" in text and "--persist-logs" in text and "--live" not in text
    assert "CAMERA_" not in text          # 外參只在 car.env
    assert subprocess.run(["bash", "-n", str(ROBOT / "profiles" / f"{name}.env")]).returncode == 0


def test_run_profile_dry_run_prints_command_without_running():
    r = _run(ROBOT / "run_profile.sh", "--dry-run", "demo_avoid6_slow")
    assert r.returncode == 0, r.stderr
    assert "run_follow_car.sh --max-linear 0.10 --max-angular 1.0 --cmd-log --save-video --persist-logs" in r.stdout
    assert "TARGET_DIST_M=1.2" in r.stdout and "car_run_summary.py" in r.stdout



def test_run_profile_rejects_unknown_and_missing():
    assert _run(ROBOT / "run_profile.sh", "--dry-run", "nope").returncode == 2
    r = _run(ROBOT / "run_profile.sh")
    assert r.returncode == 2 and "demo_avoid6_slow" in r.stderr


def test_session_start_dry_run_windows():
    r = _run(ROBOT / "session_start.sh", "--dry-run")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "sudo iw dev" in out and "preflight.sh" in out
    for win, needle in ((0, "ROS_DOMAIN_ID=30"), (1, "ros2 topic echo /cmd_vel_guard/status"), (2, "ros2 bag record"), (3, "tegrastats --interval 1000")):
        assert re.search(rf"field:{win} '.*{re.escape(needle)}", out), win
    assert "/scan /cmd_vel_guard/status /odom /follow/cmd_vel /cmd_vel" in out
    assert "run_profile.sh demo_avoid6_slow" in out
    assert not re.search(r"^\+ sudo", out, re.M)


def test_session_stop_dry_run_and_rpi():
    r = _run(ROBOT / "session_stop.sh", "--dry-run", env={"B0_REC": "/nonexistent"})
    assert r.returncode == 0, r.stderr
    assert "C-c" in r.stdout and "metadata.yaml" in r.stdout and "關機順序" in r.stdout and "沒給 RPI_HOST" in r.stdout
    r = _run(ROBOT / "session_stop.sh", "--dry-run", env={"B0_REC": "/nonexistent", "RPI_HOST": "ubuntu@host"})
    assert "scp 'ubuntu@host:~/guard_*.log'" in r.stdout


def test_deploy_guard_dry_run_sha_and_start_script():
    r = _run(ROBOT / "deploy_guard.sh", "--dry-run")
    assert r.returncode == 0, r.stderr
    sha = subprocess.run(["sha256sum", str(ROBOT / "cmd_vel_guard.py")], capture_output=True, text=True).stdout[:12]
    assert sha in r.stdout and "cmd_vel_guard.py.bak_" in r.stdout
    for arg in ("--footprint-front-m 0.09", "--footprint-rear-m 0.275", "--footprint-half-width-m 0.16", "--lidar-offset-x-m -0.025",
                "--swept-path", "--swept-margin-m 0.15", "--side-margin-m 0.15", "--stop-below-mps 0.01", "--scan-memory-s 5", "new", "old"):
        assert arg in r.stdout


def test_deploy_guard_requires_host_without_dry_run():
    r = _run(ROBOT / "deploy_guard.sh")
    assert r.returncode == 2 and "RPI_HOST" in r.stderr


def test_guard_accepts_flags_used_by_start_script():
    """啟動腳本的參數要真的存在於 cmd_vel_guard.py（--help 不需要 rclpy）。"""
    h = subprocess.run(["python3", str(ROBOT / "cmd_vel_guard.py"), "--help"], capture_output=True, text=True).stdout
    for flag in ("--swept-path", "--swept-margin-m", "--side-margin-m", "--side-stop-m", "--stop-below-mps", "--scan-memory-s"):
        assert flag in h




RECORD_PROFILES = ("demo_avoid6_slow",)


@pytest.mark.parametrize("name", PROFILES)
def test_no_profile_records_raw_by_default(name):
    """原始串流（raw.db3，約 4 GB/分鐘）預設不錄：任何設定檔都不寫 --record-bag；--save-video 照舊。"""
    text = (ROBOT / "profiles" / f"{name}.env").read_text()
    args = re.search(r'^PROFILE_ARGS="([^"]*)"', text, re.M).group(1).split()
    assert "--record-bag" not in args and "--record-bag-max-s" not in args
    if name in RECORD_PROFILES:
        assert "--save-video" in args


def _dry(name, record_raw=None):
    env = {"RECORD_RAW": record_raw} if record_raw is not None else {}
    e = {k: v for k, v in os.environ.items() if k != "RECORD_RAW"}
    e.update(env)
    r = subprocess.run(["bash", str(ROBOT / "run_profile.sh"), "--dry-run", name], capture_output=True, text=True,
                       env=e, timeout=30, cwd=REPO)
    assert r.returncode == 0, r.stderr
    cmd = next(l for l in r.stdout.splitlines() if l.startswith("將執行：") and "run_follow_car.sh" in l)
    state = next(l for l in r.stdout.splitlines() if l.startswith("錄原始串流："))
    return cmd, state


@pytest.mark.parametrize("name", RECORD_PROFILES)
@pytest.mark.parametrize("value", [None, "0", ""])
def test_record_raw_default_off(name, value):
    cmd, state = _dry(name, value)
    assert "--record-bag" not in cmd and "--save-video" in cmd
    assert state == "錄原始串流：關（只存 camera.mp4；要高畫質疊圖請加 RECORD_RAW=1）"


@pytest.mark.parametrize("name", RECORD_PROFILES)
def test_record_raw_1_turns_on_record_bag(name):
    cmd, state = _dry(name, "1")
    assert cmd.endswith("--save-video --persist-logs --record-bag --record-bag-max-s 360")
    assert state.startswith("錄原始串流：開（") and "/raw.db3，最多 360 s）" in state


@pytest.mark.parametrize("name", [p for p in PROFILES if p not in RECORD_PROFILES])
def test_record_raw_does_not_change_other_profiles(name):
    off_cmd, off_state = _dry(name)
    on_cmd, on_state = _dry(name, "1")
    assert off_cmd == on_cmd and "--record-bag" not in on_cmd
    assert off_state == "錄原始串流：關" and "只對" in on_state










def test_demo_avoid6_slow_dry_run_flags():
    r = _run(ROBOT / "run_profile.sh", "--dry-run", "demo_avoid6_slow")
    assert r.returncode == 0, r.stderr
    assert "--max-linear 0.10 --max-angular 1.0 --cmd-log --save-video --persist-logs" in r.stdout
    for env in ("REACQ_EVIDENCE=1", "REACQ_EVIDENCE_K=2", "REACQ_MAX_M=99", "COVISIBLE_EXCLUDE=1", "BIND_TOLERANT=1",
                "DUP_CONTAIN_RATIO=0.9", "AVOID_BLIND_CONTINUE=1", "LOG_REID_DEBUG=1"):
        assert env in r.stdout
