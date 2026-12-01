"""web link 網路預檢（check_web_link_net.sh）與 run_profile.sh 的 FOLLOW_WEB_BIND 覆寫。用假的 docker，不碰真的 daemon。"""
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ROBOT = REPO / "tools/robot"
CHECK = ROBOT / "check_web_link_net.sh"

FAKE_DOCKER = r"""#!/usr/bin/env bash
# FAKE_NETS="名稱=閘道,名稱=閘道"；FAKE_DOCKER_DOWN=1 模擬 daemon 不可用
[ "${FAKE_DOCKER_DOWN:-0}" = "1" ] && { echo "permission denied" >&2; exit 1; }
[ "$1" = "network" ] || exit 1
IFS=',' read -r -a nets <<< "${FAKE_NETS:-}"
if [ "$2" = "ls" ]; then [ "$3" = "--filter" ] && exit 0; for n in "${nets[@]}"; do echo "${n%%=*}"; done; exit 0; fi
if [ "$2" = "inspect" ]; then
  for n in "${nets[@]}"; do [ "${n%%=*}" = "$3" ] && { echo "${n#*=} "; exit 0; }; done
  echo "Error: No such network: $3" >&2; exit 1
fi
exit 1
"""


@pytest.fixture
def docker(tmp_path):
    p = tmp_path / "docker"
    p.write_text(FAKE_DOCKER)
    p.chmod(0o755)
    return str(p)


def _env(docker, **kw):
    e = {k: v for k, v in os.environ.items()
         if k not in ("FOLLOW_WEB_BIND", "FOLLOW_WEB_LINK", "FOLLOW_WEB_PORT", "WEB_NET_PROD", "WEB_NET_TEST",
                      "RPI_HOST", "FIELD_TMUX")}
    e["DOCKER"] = docker
    e.update(kw)
    return e


def _check(env):
    return subprocess.run(["bash", str(CHECK)], capture_output=True, text=True, env=env, timeout=30)


def test_syntax():
    assert subprocess.run(["bash", "-n", str(CHECK)]).returncode == 0


def test_pass_when_prod_gateway_in_bind(docker):
    r = _check(_env(docker, FAKE_NETS="graduation-project_default=172.18.0.1"))
    assert r.returncode == 0, r.stdout
    assert "[PASS] 正式網頁可連線" in r.stdout
    assert "沒有 followtest 網路" in r.stdout


def test_fail_when_gateway_moved(docker):
    r = _check(_env(docker, FAKE_NETS="graduation-project_default=172.20.0.1,followtest_default=172.19.0.1"))
    assert r.returncode == 1
    assert "[FAIL] 正式網路閘道已變成 172.20.0.1，請以 FOLLOW_WEB_BIND=127.0.0.1,172.20.0.1,172.19.0.1 啟動" in r.stdout


def test_followtest_hint_and_pass(docker):
    nets = "graduation-project_default=172.18.0.1,followtest_default=172.19.0.1"
    r = _check(_env(docker, FAKE_NETS=nets))
    assert r.returncode == 0
    assert "[INFO] followtest 網路閘道是 172.19.0.1" in r.stdout
    assert "FOLLOW_WEB_BIND=127.0.0.1,172.18.0.1,172.19.0.1" in r.stdout
    r = _check(_env(docker, FAKE_NETS=nets, FOLLOW_WEB_BIND="127.0.0.1, 172.18.0.1 ,172.19.0.1"))
    assert r.returncode == 0
    assert "[PASS] followtest 測試網頁（8091）可連線" in r.stdout


def test_warn_when_docker_unavailable(docker, tmp_path):
    r = _check(_env(docker, FAKE_DOCKER_DOWN="1"))
    assert r.returncode == 0 and "[WARN] 無法存取 docker" in r.stdout
    r = _check(_env(str(tmp_path / "no-such-docker")))
    assert r.returncode == 0 and "[WARN] 無法存取 docker" in r.stdout


def test_warn_when_prod_network_missing(docker):
    r = _check(_env(docker, FAKE_NETS="followtest_default=172.19.0.1"))
    assert r.returncode == 0 and "[WARN] 找不到正式網路" in r.stdout


def _profile(docker, name, **kw):
    return subprocess.run(["bash", str(ROBOT / "run_profile.sh"), "--dry-run", name], capture_output=True, text=True,
                          env=_env(docker, FAKE_NETS="graduation-project_default=172.18.0.1,followtest_default=172.19.0.1",
                                   **kw), timeout=30, cwd=REPO)





@pytest.mark.parametrize("name", sorted(p.stem for p in (ROBOT / "profiles").glob("*.env")))
def test_other_profiles_unchanged(docker, name):
    r = _profile(docker, name)
    assert r.returncode == 0
    assert "網路預檢" not in r.stdout and "覆寫" not in r.stdout
    assert "WEB_LINK_NET_CHECK" not in (ROBOT / "profiles" / f"{name}.env").read_text()
