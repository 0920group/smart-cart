#!/usr/bin/env python3
"""
籃框／籃底 ROI 的點選校正，結果寫進 config.yaml 的 basket_roi 區塊。

AGX 沒有接螢幕，SSH 連線也沒有 DISPLAY（cv2.imshow 會直接 core dump），
所以拆成兩段：

  capture  在 AGX 上從相機抓一張空籃子的參考畫面（不需要螢幕）
  click    在任何有螢幕的電腦上，對參考畫面依序點籃框 4 角、籃底 4 角
  set      不開視窗，直接給 8 個像素座標（代理看圖讀出座標時用）

點的順序：籃框 遠左 → 遠右 → 近右 → 近左，再來籃底同樣順序。
「遠」是離相機遠＝畫面上方；左右以畫面為準。籃底四角是籃壁鐵線折進籃底的地方。
座標正規化到 0–1，點選時用的電腦解析度不影響結果。

click 的按鍵：左鍵點、u 復原上一點、r 全部重來、Enter 確認寫檔、q 放棄不寫檔。

寫檔只換掉 config.yaml 的 basket_roi 區塊，其他內容和註解都保留；
max_shift_px 沿用檔案裡原本的值。

用法（從 repo 根目錄）：
    python3 tools/calibrate_roi.py capture \\
        --device /dev/v4l/by-id/usb-046d_Logitech_StreamCam_A6CF8855-video-index0 \\
        --out <AGX_DATA>/roi/ref_<日期>.png --stream-port 8091
    python tools/calibrate_roi.py click --image <AGX_DATA>/roi/ref_<日期>.png --config config.yaml
    python3 tools/calibrate_roi.py set --image <AGX_DATA>/roi/ref_<日期>.png \\
        --rim "x,y; x,y; x,y; x,y" --floor "x,y; x,y; x,y; x,y"
操作說明見 docs/MEASUREMENT.md「ROI 校正」。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from recognition.roi import (  # noqa: E402
    ClickSequence, ROIError, normalise, render_block, replace_block, validate_pair,
)

DEFAULT_DEVICE = "/dev/v4l/by-id/usb-046d_Logitech_StreamCam_A6CF8855-video-index0"
DEFAULT_CONFIG = REPO / "config.yaml"


# ── 路徑 ─────────────────────────────────────────────────────────────────────

def portable_path(image: Path, agx_data: Optional[str] = None) -> str:
    """reference_image 只存 repo 相對路徑或 <AGX_DATA>/...，不存個人電腦的絕對路徑。"""
    p = image.expanduser().resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        pass
    if agx_data:
        try:
            return "<AGX_DATA>/" + p.relative_to(Path(agx_data).expanduser().resolve()).as_posix()
        except ValueError:
            pass
    raise ROIError(f"參考畫面 {image} 不在 repo 裡，也不在 <AGX_DATA> 底下。"
                   "放到 <AGX_DATA>/roi/（並設定環境變數 AGX_DATA），或 repo 的 artifacts/roi/")


def parse_points(text: str) -> List[Tuple[float, float]]:
    """'x,y; x,y; x,y; x,y' → 四個點（像素）。"""
    pts = []
    for part in text.replace("；", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        xy = [v for v in part.replace(" ", "").split(",") if v]
        if len(xy) != 2:
            raise ROIError(f"點的格式要是 x,y：{part!r}")
        pts.append((float(xy[0]), float(xy[1])))
    if len(pts) != 4:
        raise ROIError(f"要剛好 4 個點（遠左; 遠右; 近右; 近左），收到 {len(pts)} 個")
    return pts


# ── 寫檔 ─────────────────────────────────────────────────────────────────────

def write_config(config_path: Path, rim, floor, reference_image: str,
                 resolution: Tuple[int, int], now: Optional[str] = None) -> str:
    """只換 basket_roi 區塊。寫之前先確認換完之後整份設定仍然載得起來。"""
    import yaml
    from recognition.config import Config

    text = config_path.read_text(encoding="utf-8")
    old = (yaml.safe_load(text) or {}).get("basket_roi") or {}
    shift = int(old.get("max_shift_px", 15))
    block = render_block(rim, floor, reference_image,
                         now or datetime.now().strftime("%Y-%m-%d %H:%M:%S"), resolution, shift)
    new = replace_block(text, "basket_roi", block)
    Config.from_dict(yaml.safe_load(new))            # 載不起來就在這裡丟例外，不寫檔
    config_path.write_text(new, encoding="utf-8")
    return block


def image_size(path: Path) -> Tuple[int, int]:
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise ROIError(f"讀不到參考畫面 {path}")
    h, w = img.shape[:2]
    return w, h


# ── 指令 ─────────────────────────────────────────────────────────────────────

def cmd_capture(args) -> int:
    import cv2
    sys.path.insert(0, str(REPO / "scripts"))
    from record_trials import open_camera
    out = Path(args.out)
    if out.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        print("[錯誤] --out 要是 .png 或 .jpg", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    cap = open_camera(args.device, args.width, args.height, args.fps)
    broadcaster = None
    if args.stream_port > 0:
        from preview import FrameBroadcaster, start_mjpeg_server
        broadcaster = FrameBroadcaster()
        start_mjpeg_server(broadcaster, args.stream_port)
        print(f"[capture] 瀏覽器預覽 http://<jetson>:{args.stream_port}/ ——確認籃子是空的、畫面裡沒有人")
    # 自動曝光要有影像流過才會收斂；剛開相機的前幾秒通常偏暗或偏亮
    wait = args.settle if broadcaster is None else max(args.settle, args.wait)
    if broadcaster is not None and sys.stdin.isatty():
        print("[capture] 確認畫面之後按 Enter 拍照")
    frame, t0 = None, time.time()
    try:
        import select
        while True:
            ok, f = cap.read()
            if ok:
                frame = f
                if broadcaster is not None:
                    broadcaster.update(f)
            if broadcaster is not None and sys.stdin.isatty():
                if time.time() - t0 >= args.settle and select.select([sys.stdin], [], [], 0)[0]:
                    sys.stdin.readline()
                    break
            elif time.time() - t0 >= wait:
                break
    finally:
        cap.release()
    if frame is None:
        print("[錯誤] 相機讀不到影像", file=sys.stderr)
        return 1
    if not cv2.imwrite(str(out), frame):
        print(f"[錯誤] 寫不進 {out}", file=sys.stderr)
        return 1
    h, w = frame.shape[:2]
    meta = {"device": args.device, "resolution": [w, h],
            "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[capture] {w}x{h} → {out}")
    print(f"[capture] 下一步：python tools/calibrate_roi.py click --image {out}")
    return 0


def finish(args, rim, floor, size: Tuple[int, int]) -> int:
    ref = portable_path(Path(args.image), args.data_root)
    block = write_config(Path(args.config), rim, floor, ref, size)
    print(f"[roi] 已寫入 {args.config} 的 basket_roi：\n{block}")
    return 0


def cmd_set(args) -> int:
    size = image_size(Path(args.image))
    rim = normalise(parse_points(args.rim), *size)
    floor = normalise(parse_points(args.floor), *size)
    validate_pair(rim, floor)
    return finish(args, rim, floor, size)


def draw(img, seq: ClickSequence, message: str = ""):
    import cv2
    import numpy as np
    view = img.copy()
    colours = ((255, 255, 0), (255, 0, 255))      # 籃框青色、籃底洋紅
    for q in range(2):
        pts = seq.points[q * 4:(q + 1) * 4]
        for i, (x, y) in enumerate(pts):
            cv2.circle(view, (int(x), int(y)), 6, colours[q], -1)
            cv2.putText(view, str(i + 1), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colours[q], 2)
        if len(pts) >= 2:
            cv2.polylines(view, [np.array(pts, np.int32)], len(pts) == 4, colours[q], 2)
    # cv2.putText 不支援中文，提示同時印在終端機；畫面上只放英文進度
    cv2.putText(view, f"{len(seq.points)}/8  {'rim' if len(seq.points) < 4 else 'floor'}  "
                "[click] u=undo r=reset Enter=save q=quit", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    if message:
        cv2.putText(view, message, (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return view


def cmd_click(args) -> int:
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("[錯誤] 沒有 DISPLAY：這台電腦不能開視窗（cv2.imshow 會直接 core dump）。"
              "把參考畫面複製到有螢幕的電腦上執行 click，或改用 set 直接給座標", file=sys.stderr)
        return 2
    import cv2
    img = cv2.imread(str(args.image))
    if img is None:
        print(f"[錯誤] 讀不到參考畫面 {args.image}", file=sys.stderr)
        return 1
    h, w = img.shape[:2]
    seq = ClickSequence()
    state = {"msg": ""}

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and seq.add(x, y):
            state["msg"] = ""
            print(seq.prompt())

    win = "calibrate_roi"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    print(seq.prompt())
    try:
        while True:
            cv2.imshow(win, draw(img, seq, state["msg"]))
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                print("[roi] 放棄，沒有寫檔")
                return 1
            if key == ord("u"):
                seq.undo()
                print(seq.prompt())
            elif key == ord("r"):
                seq.reset()
                print(seq.prompt())
            elif key in (13, 10):
                try:
                    rim, floor = seq.result(w, h)
                except ROIError as e:
                    state["msg"] = "invalid - see terminal"
                    print(f"[roi][不能存] {e}")
                    continue
                return finish(args, rim, floor, (w, h))
    finally:
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="籃框／籃底 ROI 點選校正（操作見 docs/MEASUREMENT.md「ROI 校正」）")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("capture", help="在 AGX 上從相機抓一張空籃子的參考畫面")
    c.add_argument("--device", default=DEFAULT_DEVICE)
    c.add_argument("--out", required=True, help="<AGX_DATA>/roi/ref_<日期>.png")
    c.add_argument("--width", type=int, default=1280)
    c.add_argument("--height", type=int, default=720)
    c.add_argument("--fps", type=int, default=30)
    c.add_argument("--settle", type=float, default=3.0, help="開相機後等自動曝光收斂的秒數")
    c.add_argument("--stream-port", type=int, default=0, help="MJPEG 預覽埠（0=關閉；8090 被 web 容器占用）")
    c.add_argument("--wait", type=float, default=10.0,
                   help="開了預覽、但不是在終端機互動執行時（沒辦法按 Enter），等幾秒再拍")

    for name in ("click", "set"):
        s = sub.add_parser(name, help="點選" if name == "click" else "直接給 8 個像素座標")
        s.add_argument("--image", required=True, help="capture 拍的參考畫面")
        s.add_argument("--config", default=str(DEFAULT_CONFIG))
        s.add_argument("--data-root", default=os.environ.get("AGX_DATA"),
                       help="<AGX_DATA> 的實際位置（預設讀環境變數 AGX_DATA），用來把參考畫面路徑存成 <AGX_DATA>/...")
        if name == "set":
            s.add_argument("--rim", required=True, help="籃框 'x,y; x,y; x,y; x,y'（遠左; 遠右; 近右; 近左，像素）")
            s.add_argument("--floor", required=True, help="籃底，格式與順序同 --rim")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"capture": cmd_capture, "click": cmd_click, "set": cmd_set}[args.cmd](args)
    except ROIError as e:
        print(f"[roi][錯誤] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
