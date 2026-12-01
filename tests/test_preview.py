"""preview 的 MJPEG 串流：dashboard 斷線重連會帶 ?r=N，伺服器要認得。"""

import socket
import urllib.error
import urllib.request

import numpy as np
import pytest

from preview import FrameBroadcaster, start_mjpeg_server


@pytest.fixture(scope="module")
def base():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    broadcaster = FrameBroadcaster()
    broadcaster.update(np.zeros((8, 8, 3), np.uint8))
    start_mjpeg_server(broadcaster, port)
    return f"http://127.0.0.1:{port}"


@pytest.mark.parametrize("path", ["/stream", "/stream?r=3"])
def test_stream_accepts_reconnect_query(base, path):
    with urllib.request.urlopen(base + path, timeout=5) as r:
        assert r.status == 200
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        assert r.read(7) == b"--FRAME"


def test_unknown_path_is_404(base):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(base + "/streamx", timeout=5)
    assert e.value.code == 404
