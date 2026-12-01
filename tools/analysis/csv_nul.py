"""讀可能含 NUL 位元組的 csv：突然斷電時，檔案大小已更新但資料頁沒落盤，檔尾會是一串 NUL。

csv 模組遇到 NUL 會丟 `line contains NUL`。這裡先移除再解析，並在 stderr 印警告
（stdout 可能是 --json 的輸出，不能混）。原檔不動。
"""
from __future__ import annotations

import io
import sys


def open_csv_text(path) -> io.StringIO:
    """回傳可交給 csv.reader／DictReader 的文字流（newline="" 語意）。

    沒有 NUL 時內容與 open(path, newline="") 相同。有 NUL 時移除並警告；移除後最後一列
    沒有換行就是寫到一半的列，一併丟掉，否則欄位數不足或數字被截斷都會變成錯的資料。
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    nul = raw.count(b"\0")
    if not nul:
        return io.StringIO(raw.decode("utf-8"), newline="")
    clean = raw.replace(b"\0", b"")
    dropped = ""
    if clean and not clean.endswith(b"\n"):
        cut = clean.rfind(b"\n") + 1
        dropped = f"；丟掉最後一列不完整的資料（{len(clean) - cut} bytes）"
        clean = clean[:cut]
    print(f"警告：{path} 含 {nul} 個 NUL 位元組（第一個在 offset {raw.find(bytes(1))}），"
          f"可能是突然斷電造成，已移除後解析{dropped}", file=sys.stderr)
    return io.StringIO(clean.decode("utf-8", "replace"), newline="")


__all__ = ["open_csv_text"]
