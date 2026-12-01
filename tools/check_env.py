"""
部署前環境自檢 —— 在實際執行環境（Jetson AGX Orin / Ubuntu 22.04）上跑一次。

開發機是 Windows、部署機是 Jetson，兩邊差異大到足以讓程式在其中一邊完全跑不起來
（例如攝影機後端、CUDA 函式庫來源、容器 locale）。這支腳本把那些差異一次檢查完，
不用等到跑 main.py 才發現。

用法：
    python3 tools/check_env.py
    python3 tools/check_env.py --source 0 --server http://web:5000
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS = []


def report(level, name, detail=""):
    RESULTS.append((level, name))
    mark = {"OK": "  OK  ", "WARN": " WARN ", "FAIL": " FAIL "}[level]
    print(f"{mark} {name}" + (f"\n         {detail}" if detail else ""))


def check_python():
    v = sys.version_info
    ok = v >= (3, 8)
    report("OK" if ok else "FAIL", f"Python {v.major}.{v.minor}.{v.micro}",
           f"{platform.system()} {platform.release()} / {platform.machine()}")

    enc = (sys.stdout.encoding or "").lower()
    if "utf" in enc:
        report("OK", f"stdout 編碼 {enc}")
    else:
        report("FAIL", f"stdout 編碼為 {enc or '未知'}",
               "程式輸出含中文，非 UTF-8 會拋 UnicodeEncodeError 並中斷。"
               "請設 PYTHONIOENCODING=utf-8（Dockerfile 已內建）")


def check_numpy():
    try:
        import numpy as np
    except ImportError:
        return report("FAIL", "numpy 未安裝")
    major = int(np.__version__.split(".")[0])
    if platform.machine() == "aarch64" and major >= 2:
        report("FAIL", f"numpy {np.__version__}",
               "Jetson 基底映像的 onnxruntime-gpu / torch 是以 NumPy 1.x 編譯，"
               "升到 2.x 會讓它們無法載入。requirements-vision.txt 已釘 numpy<2")
    else:
        report("OK", f"numpy {np.__version__}")


def check_opencv(source):
    try:
        import cv2
    except ImportError:
        return report("FAIL", "opencv 未安裝")
    report("OK", f"OpenCV {cv2.__version__}")

    try:
        backends = [cv2.videoio_registry.getBackendName(b)
                    for b in cv2.videoio_registry.getCameraBackends()]
    except Exception as e:
        return report("WARN", "無法列舉攝影機後端", str(e))

    if platform.system() == "Linux" and "V4L2" not in backends:
        report("FAIL", f"可用後端 {backends}",
               "Linux 上沒有 V4L2，USB 攝影機無法開啟")
    else:
        report("OK", f"攝影機後端 {backends}")

    if source is None:
        return
    from main import ThreadedCamera          # 用與正式執行完全相同的路徑
    try:
        cam = ThreadedCamera(source, width=1920, height=1080, fps=30)
        ok, frame = cam.read()
        cam.release()
        if ok and frame is not None:
            report("OK", f"攝影機 {source} 可讀取", f"解析度 {frame.shape[1]}x{frame.shape[0]}")
        else:
            report("FAIL", f"攝影機 {source} 開啟了但讀不到影像")
    except Exception as e:
        report("FAIL", f"攝影機 {source} 無法開啟", str(e))


def check_onnx():
    try:
        import onnxruntime as ort
    except ImportError:
        return report("FAIL", "onnxruntime 未安裝")
    avail = ort.get_available_providers()
    report("OK", f"onnxruntime {ort.__version__}", f"providers: {avail}")

    if "CUDAExecutionProvider" not in avail and "TensorrtExecutionProvider" not in avail:
        report("FAIL", "沒有 GPU provider",
               "裝到 CPU 版 onnxruntime 會覆蓋掉 GPU 版，Jetson 上務必用基底映像內建的")

    onnx = Path("models/onnx/dinov2_base.onnx")
    if not onnx.exists():
        return report("FAIL", f"{onnx} 不存在", "先在開發機匯出後複製過來")
    data = Path(str(onnx) + ".data")
    if data.exists():
        report("OK", f"{onnx.name} 與外部權重檔都在", f"{data.stat().st_size/1e6:.0f} MB")
    elif onnx.stat().st_size < 50e6:
        report("FAIL", f"{onnx.name} 只有 {onnx.stat().st_size/1e6:.0f} MB 且缺 .data",
               "權重存成外部檔，兩個檔案都要複製")

    # 實際建 session，確認 CUDA 不是「列得出來但載不起來」
    from dino_onnx_utils import load_onnx_session
    try:
        sess = load_onnx_session(str(onnx))
        active = sess.get_providers()
        if any(p != "CPUExecutionProvider" for p in active):
            report("OK", f"推論實際使用 {active[0]}")
        else:
            report("FAIL", "session 退回 CPU",
                   "provider 列得出來不代表載得起來；CUDA/cuDNN 執行期可能缺漏")
    except Exception as e:
        report("FAIL", "無法建立 ONNX session", str(e))


def check_artifacts():
    for path, hint in [
        ("artifacts/features/features.pkl", "執行 python3 main.py --build-library --no-show"),
        ("products", "特徵庫的來源圖片"),
    ]:
        p = Path(path)
        report("OK" if p.exists() else "FAIL", f"{path}", "" if p.exists() else hint)

    pt = list(Path("models/pt").glob("best.*")) if Path("models/pt").exists() else []
    report("OK" if pt else "FAIL", "YOLO 權重",
           ", ".join(x.name for x in pt) if pt else "models/pt/ 下找不到 best.pt 或 best.engine")


def check_runtime(server):
    token = os.environ.get("AI_TOKEN")
    if token:
        report("OK", "AI_TOKEN 已設定", "後端必須設成相同的值")
    else:
        report("WARN", "AI_TOKEN 未設定",
               "區網內任何人都能往顧客的購物車塞商品；正式環境務必設定")

    if not server:
        return
    import urllib.request
    try:
        with urllib.request.urlopen(server.rstrip("/") + "/health", timeout=5) as r:
            report("OK" if r.status == 200 else "FAIL", f"後端可連線 {server}")
    except Exception as e:
        report("FAIL", f"後端無法連線 {server}", str(e))


def main():
    ap = argparse.ArgumentParser(description="部署前環境自檢")
    ap.add_argument("--source", default="0", help="攝影機來源；none 表示略過")
    ap.add_argument("--server", default=os.environ.get("SMART_CART_SERVER"))
    args = ap.parse_args()
    source = None if args.source.lower() == "none" else args.source
    if source and source.isdigit():
        source = int(source)

    print("=" * 66)
    print("Smart Cart 部署前環境自檢")
    print("=" * 66)
    for fn, arg in [(check_python, None), (check_numpy, None), (check_opencv, source),
                    (check_onnx, None), (check_artifacts, None), (check_runtime, args.server)]:
        print()
        try:
            fn(arg) if arg is not None or fn in (check_opencv, check_runtime) else fn()
        except Exception as e:
            report("FAIL", f"{fn.__name__} 檢查本身出錯", repr(e))

    fails = sum(1 for lv, _ in RESULTS if lv == "FAIL")
    warns = sum(1 for lv, _ in RESULTS if lv == "WARN")
    print()
    print("=" * 66)
    print(f"通過 {len(RESULTS)-fails-warns} / 警告 {warns} / 失敗 {fails}")
    if fails:
        print("\n有 FAIL 項目，main.py 很可能無法正常運作：")
        for lv, name in RESULTS:
            if lv == "FAIL":
                print(f"  - {name}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
