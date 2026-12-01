"""
量測儀表 —— baseline 測試用的逐次紀錄、延遲計時與環境快照。

預設不啟用。沒有 --measure 時 main.py 根本不建立 Recorder，熱路徑上只剩
一個 `if self.rec is not None` 的判斷，因此開啟量測與否量到的 FPS 是可比的。

輸出五個檔案，各自一列一事件，可獨立分析：

  manifest.json  這次測試的 baseline 快照：git commit、模型 SHA-256、全部
                 參數、攝影機實際解析度、Jetson 環境。用來證明「修改前後
                 比的是同一個東西」。
  frames.csv     每幀一列，FPS 與各階段延遲的原始時間序列。
  samples.csv    每次取樣決策一列，含被裁切品質擋掉的。離線重算門檻要用
                 這個檔——它保留每次觀測的完整浮點相似度，不是整數百分比。
  emits.csv      每次送出（或被去重抑制）一列。
  acks.csv       後端回覆一列，用 event_id 對回 emits.csv 算端到端延遲。

時間欄位有兩種，不要混用：

  *_ns   time.perf_counter_ns()。單調時鐘，只能在同一個程序內相減，
         不受系統對時影響，適合量單段延遲。
  *_ts   time.time()。Unix epoch 秒，可跨程序比較，但依賴兩端時鐘一致。
         視覺端與後端在同一台主機時是同一個時鐘，沒有問題；分開部署時
         測試前必須先對時，否則端到端延遲會是垃圾數字。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# frames.csv 的寫入頻率很高（30~60 Hz），逐列 flush 會讓 I/O 進入量測迴圈。
# 改成累積到這個數量才 flush；程序異常中止最多損失這麼多幀的計時資料。
# emits/acks/samples 是低頻事件，一律立即 flush，因為那些才是準確率的依據。
_FRAME_FLUSH_EVERY = 200


def now_ns() -> int:
    """單調時鐘，奈秒。用於同一程序內的區段計時。"""
    return time.perf_counter_ns()


def now_ts() -> float:
    """Unix epoch 秒。用於跨程序的時間點比較。"""
    return time.time()


def new_event_id() -> str:
    """一次送出的關聯鍵，讓 acks.csv 對得回 emits.csv。"""
    return uuid.uuid4().hex[:12]


def _sha256(path: Path, chunk: int = 1 << 20) -> Optional[str]:
    """檔案的 SHA-256；檔案不存在回 None（缺哪個檔案本身就是要記錄的事實）。"""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                block = f.read(chunk)
                if not block:
                    break
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def _run(cmd: Sequence[str]) -> Optional[str]:
    """跑一個環境查詢指令；失敗回 None 而不是拋出——環境資訊缺一項不該中斷測試。"""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or out.stderr.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Baseline 快照
# ─────────────────────────────────────────────────────────────────────────────

def build_manifest(
    params: Dict[str, Any],
    artifacts: Dict[str, str],
    operator: str = "",
    site_note: str = "",
) -> Dict[str, Any]:
    """
    把「這次測試到底跑的是什麼版本」固定下來。

    artifacts 是 {角色: 路徑}，例如 {"yolo": "models/pt/best.pt"}。每個檔案
    記 SHA-256、大小與 mtime。之後要比較修改前後，先比這份 manifest；
    對不上就代表兩批數據不可比，不必再看準確率。
    """
    files: Dict[str, Any] = {}
    for role, raw in artifacts.items():
        for label, p in _artifact_parts(role, Path(raw)):
            files[label] = {
                "path": str(p),
                "exists": p.exists(),
                "sha256": _sha256(p) if p.exists() else None,
                "bytes": p.stat().st_size if p.exists() else None,
                "mtime": (time.strftime("%Y-%m-%d %H:%M:%S",
                                        time.localtime(p.stat().st_mtime))
                          if p.exists() else None),
            }

    l4t = None
    try:
        l4t = Path("/etc/nv_tegra_release").read_text().strip()
    except OSError:
        pass

    return {
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S%z"),
        "operator": operator,
        "site_note": site_note,
        "git": {
            "commit": _run(["git", "rev-parse", "HEAD"]),
            "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
            # 有未提交修改時，這批數據無法只憑 commit id 重現，必須知道
            "dirty": bool(_run(["git", "status", "--porcelain"])),
        },
        "params": params,
        "artifacts": files,
        "env": {
            "hostname": platform.node(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "l4t_release": l4t,
            "nvpmodel": _run(["nvpmodel", "-q"]),
            "in_container": Path("/.dockerenv").exists(),
            "numpy": _module_version("numpy"),
            "opencv": _module_version("cv2"),
            "onnxruntime": _module_version("onnxruntime"),
            "onnxruntime_providers": _ort_providers(),
        },
    }


def _artifact_parts(role: str, path: Path) -> List[Tuple[str, Path]]:
    """
    一個模型可能不只一個檔案，全部都要雜湊。

    ONNX 超過 2GB protobuf 上限時會把權重外置到 `<model>.onnx.data`，本專案的
    dinov2_base.onnx 正是如此：主檔只有 1MB、權重 346MB 在旁邊。只雜湊主檔的話，
    換掉權重雜湊值完全不變——baseline 指紋會對得上，但跑的其實是別的模型。
    """
    parts = [(role, path)]
    sidecar = Path(str(path) + ".data")
    if sidecar.exists():
        parts.append((f"{role}__external_data", sidecar))
    return parts


def warn_if_cpu_only() -> bool:
    """
    量測開始前檢查 onnxruntime 有沒有 GPU provider，沒有就大聲警告。

    宿主機的 onnxruntime 是 CPU wheel，DINOv2 單次推論實測 497ms；容器內的
    onnxruntime-gpu 是 34.6ms，差 14 倍。在宿主機收一整天的延遲與 FPS，
    數字與實際部署的組態毫無關係，而且這件事在終端機上看不出來——管線照跑，
    只是慢。回傳 True 表示偵測到只有 CPU。
    """
    providers = _ort_providers()
    if providers is None:
        print("[measure][WARN] 無法查詢 onnxruntime provider，無法確認是否走 GPU")
        return False
    if any(p in providers for p in ("CUDAExecutionProvider",
                                    "TensorrtExecutionProvider")):
        return False
    print("=" * 70)
    print("[measure][警告] onnxruntime 沒有 GPU provider，DINOv2 會走 CPU。")
    print(f"           可用的 provider: {providers}")
    print("           實測差距約 14 倍（CPU 497ms vs GPU 35ms），這批延遲與")
    print("           FPS 數字不能代表實際部署的組態。")
    print("           正式量測請在 vision 容器內執行，見 docs/measurement_runbook.md。")
    print("=" * 70)
    return True


def describe_session(session: Any) -> Dict[str, Any]:
    """
    這次量測**實際**用的 provider，取自真正的 InferenceSession。

    為什麼不能只看 get_available_providers()：那是 build 層級的清單，只說明
    這顆 onnxruntime 編了什麼進去，不代表 session 拿得到。CUDA/cuDNN 執行期
    缺漏、容器沒有掛 nvidia runtime、numpy 被升到 2.x 而 ORT 是 1.x 編的——
    這些情況下 ORT 不會拋錯，只會安靜地退回 CPU 然後慢十幾倍。

    session.get_providers() 是 session 層級，強一級，但仍不保證每個節點都在
    GPU 上（ORT 會把不支援的節點切回 CPU）。要確認到底有沒有在算，唯一可靠的
    方法是量 GPU 使用率：在 vision 容器實測，DINOv2 持續推論時
    tegrastats 的 GR3D_FREQ 由閒置 0% 升到中位數 75%、GPU 功耗 3.6W 升到 24W。
    """
    info: Dict[str, Any] = {
        "available_providers": _ort_providers(),
        "active_providers": None,
        "gpu_active": None,
    }
    try:
        active = list(session.get_providers())
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    info["active_providers"] = active
    info["gpu_active"] = any(p in active for p in ("CUDAExecutionProvider",
                                                   "TensorrtExecutionProvider"))
    return info


def warn_if_session_is_cpu(info: Dict[str, Any]) -> bool:
    """模型載入後的權威檢查。回傳 True 表示這次量測實際跑在 CPU 上。"""
    if info.get("gpu_active") is False:
        print("=" * 70)
        print("[measure][警告] 模型已載入，但 session 實際只拿到 CPU provider。")
        print(f"           available: {info.get('available_providers')}")
        print(f"           active   : {info.get('active_providers')}")
        print("           常見原因：容器未以 nvidia runtime 啟動、CUDA/cuDNN")
        print("           執行期缺漏、或 numpy 被升到 2.x 與 ORT 的編譯版本不符。")
        print("           這批延遲與 FPS 不能代表實際部署組態，請先排除再重跑。")
        print("=" * 70)
        return True
    return False


def _module_version(name: str) -> Optional[str]:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", None)
    except Exception:
        return None


def _ort_providers() -> Optional[List[str]]:
    """
    CUDA provider 在不在，決定 DINOv2 是走 GPU 還是悄悄退回 CPU。
    延遲數字差一個數量級，所以這件事必須跟著數據一起記下來。
    """
    try:
        import onnxruntime
        return list(onnxruntime.get_available_providers())
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 系統資源取樣
# ─────────────────────────────────────────────────────────────────────────────

_TEGRA_PATTERNS = {
    "ram_used_mb":    (r"RAM (\d+)/\d+MB", int),
    "ram_total_mb":   (r"RAM \d+/(\d+)MB", int),
    "swap_used_mb":   (r"SWAP (\d+)/\d+MB", int),
    "gpu_pct":        (r"GR3D_FREQ (\d+)%", int),
    "tj_c":           (r"tj@([\d.]+)C", float),
    "cpu_c":          (r"cpu@([\d.]+)C", float),
    "vdd_gpu_soc_mw": (r"VDD_GPU_SOC (\d+)mW", int),
    "vdd_cpu_cv_mw":  (r"VDD_CPU_CV (\d+)mW", int),
    "vin_sys_5v0_mw": (r"VIN_SYS_5V0 (\d+)mW", int),
}


def parse_tegrastats(line: str) -> Dict[str, Any]:
    """
    解析一行 tegrastats。取不到的欄位留 None——不同 JetPack 版本的輸出欄位
    不完全一樣，缺一項不該讓整場量測中斷。
    """
    import re
    row: Dict[str, Any] = {}
    for key, (pattern, cast) in _TEGRA_PATTERNS.items():
        m = re.search(pattern, line)
        row[key] = cast(m.group(1)) if m else None
    cores = re.search(r"CPU \[([^\]]+)\]", line)
    if cores:
        pcts = [int(c.split("%")[0]) for c in cores.group(1).split(",")
                if "%" in c and c.split("%")[0].lstrip("-").isdigit()]
        row["cpu_avg_pct"] = round(sum(pcts) / len(pcts), 1) if pcts else None
        row["cpu_max_pct"] = max(pcts) if pcts else None
        row["cpu_cores"] = len(pcts)
    else:
        row["cpu_avg_pct"] = row["cpu_max_pct"] = row["cpu_cores"] = None
    return row


class TegraStatsSampler:
    """
    背景執行 tegrastats，把 GPU 使用率、功耗、溫度、記憶體寫進 sysmon.csv。

    與 frames.csv 共用同一個 time.time() 時間軸，所以資源曲線可以直接對回
    某一段延遲尖峰——先前這兩份資料分開收、沒有對時，只能用眼睛猜。

    tegrastats 不存在或起不來時靜默停用：資源數據是加分項，不該讓它擋住
    整場錄製或量測。
    """

    FIELDS = ("ts", "gpu_pct", "cpu_avg_pct", "cpu_max_pct", "cpu_cores",
              "ram_used_mb", "ram_total_mb", "swap_used_mb",
              "tj_c", "cpu_c", "vdd_gpu_soc_mw", "vdd_cpu_cv_mw",
              "vin_sys_5v0_mw", "raw")

    def __init__(self, path: Path, interval_ms: int = 500):
        self.path = Path(path)
        self.interval_ms = interval_ms
        self.rows: List[Dict[str, Any]] = []
        self._proc = None
        self._thread = None
        self._stop = threading.Event()
        self._sink: Optional[_CsvSink] = None

    def start(self) -> bool:
        try:
            self._proc = subprocess.Popen(
                ["tegrastats", "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"[sysmon] tegrastats 無法啟動（{exc}），資源數據不會被記錄")
            return False
        self._sink = _CsvSink(self.path, self.FIELDS, flush_every=10)
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        print(f"[sysmon] tegrastats 取樣中，每 {self.interval_ms}ms → {self.path}")
        return True

    def _pump(self) -> None:
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            line = line.strip()
            if not line:
                continue
            row = parse_tegrastats(line)
            row["ts"] = now_ts()
            row["raw"] = line
            self.rows.append(row)
            if self._sink is not None:
                self._sink.write(row)

    def summary(self) -> Dict[str, Any]:
        """取樣期間的摘要。沒有樣本時回空字典而不是零——沒測到就是沒測到。"""
        def stat(key):
            vals = [r[key] for r in self.rows if r.get(key) is not None]
            if not vals:
                return None
            vals_sorted = sorted(vals)
            return {"mean": round(sum(vals) / len(vals), 1),
                    "p50": vals_sorted[len(vals_sorted) // 2],
                    "max": max(vals_sorted)}
        if not self.rows:
            return {}
        return {"samples": len(self.rows),
                "gpu_pct": stat("gpu_pct"), "cpu_avg_pct": stat("cpu_avg_pct"),
                "ram_used_mb": stat("ram_used_mb"), "tj_c": stat("tj_c"),
                "vdd_gpu_soc_mw": stat("vdd_gpu_soc_mw"),
                "vin_sys_5v0_mw": stat("vin_sys_5v0_mw")}

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self._sink is not None:
            self._sink.close()


# ─────────────────────────────────────────────────────────────────────────────
# 測試場次清單
# ─────────────────────────────────────────────────────────────────────────────

class TrialBook:
    """
    預先排好的測試場次清單，操作者用一個按鍵往下推進。

    測試當下兩隻手都在拿商品，不可能同時打字輸入正確答案，所以 ground truth
    事先寫在 CSV 裡，現場只需要確認畫面上顯示的商品名稱與手上的相符，
    然後按鍵進入下一筆。這也順便強制了測試順序是事先決定的，不是臨場挑的。

    CSV 欄位：trial_id, ground_truth, kind, condition, note
      kind      known / unknown
      condition normal / occluded / reenter / lingering / double / edge …
    """

    FIELDS = ("trial_id", "ground_truth", "kind", "condition", "angle", "note")

    def __init__(self, rows: List[Dict[str, str]]):
        self.rows = rows
        self.index = -1          # -1 = 尚未開始，避免暖機階段的事件被算進第一筆

    @classmethod
    def load(cls, path: str) -> "TrialBook":
        with open(path, newline="", encoding="utf-8") as f:
            rows = [dict(r) for r in csv.DictReader(f)]
        if not rows:
            raise ValueError(f"測試清單是空的: {path}")
        missing = set(cls.FIELDS) - set(rows[0])
        if missing:
            raise ValueError(f"測試清單缺少欄位 {sorted(missing)}: {path}")
        return cls(rows)

    def advance(self) -> Optional[Dict[str, str]]:
        if self.index + 1 >= len(self.rows):
            self.index = len(self.rows)
            return None
        self.index += 1
        return self.rows[self.index]

    def goto(self, index: int) -> Optional[Dict[str, str]]:
        """
        直接跳到第 index 筆。replay 模式用：場次由片段決定，不是按鍵推進的。
        """
        if not 0 <= index < len(self.rows):
            self.index = len(self.rows)
            return None
        self.index = index
        return self.rows[index]

    def current(self) -> Optional[Dict[str, str]]:
        if 0 <= self.index < len(self.rows):
            return self.rows[self.index]
        return None

    def overlay(self) -> str:
        cur = self.current()
        if cur is None:
            return ("TRIAL --/%d  (按 n 開始第一筆)" % len(self.rows)
                    if self.index < 0 else "TRIAL 全部完成")
        return "TRIAL %s  %d/%d  expect: %s [%s/%s]" % (
            cur["trial_id"], self.index + 1, len(self.rows),
            cur["ground_truth"], cur.get("angle", "-"), cur["condition"])

    def fields_for_row(self) -> Dict[str, str]:
        cur = self.current()
        if cur is None:
            return {"trial_id": "", "ground_truth": "", "kind": "", "condition": ""}
        return {k: cur.get(k, "") for k in
                ("trial_id", "ground_truth", "kind", "condition", "angle")}


# ─────────────────────────────────────────────────────────────────────────────
# 紀錄器
# ─────────────────────────────────────────────────────────────────────────────

class _CsvSink:
    """單一 CSV 檔。低頻事件立即 flush，高頻事件累積後才 flush。"""

    def __init__(self, path: Path, fields: Sequence[str], flush_every: int = 1):
        self.path = path
        self.fields = list(fields)
        self.flush_every = flush_every
        self._pending = 0
        self._fh = open(path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._fh, fieldnames=self.fields, extrasaction="ignore")
        self._w.writeheader()
        self._fh.flush()

    def write(self, row: Dict[str, Any]) -> None:
        self._w.writerow(row)
        self._pending += 1
        if self._pending >= self.flush_every:
            self._fh.flush()
            self._pending = 0

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except OSError:
            pass


class Recorder:
    """
    所有量測輸出的單一入口。

    寫入會從兩個執行緒進來：主迴圈（frames/samples/emits）與 Socket.IO 的
    背景執行緒（acks）。csv 模組不保證執行緒安全，所以全部走同一把鎖；
    鎖的持有時間只有一次 writerow，不會影響管線節奏。
    """

    FRAME_FIELDS = (
        "frame_id", "trial_id", "ts", "capture_ts",
        "yolo_ms", "track_ms", "recog_ms", "annotate_ms", "process_ms", "loop_ms",
        "n_detections", "n_sampled", "n_active_tracks", "fps_instant",
        "n_hands",
    )
    SAMPLE_FIELDS = (
        "ts", "frame_id", "trial_id", "ground_truth", "kind", "condition", "angle",
        "track_id", "attempts", "samples",
        "reject_reason", "det_conf", "crop_w", "crop_h",
        "label", "similarity", "margin", "rival_similarity",
        "accepted", "vote_label", "embed_ms", "search_ms", "id_swap",
        "zone", "hand_contact", "occlusion",
    )
    EMIT_FIELDS = (
        "ts", "event_id", "frame_id", "trial_id", "ground_truth", "kind", "condition",
        "angle", "track_id", "label", "db_key", "display_name",
        "best_similarity", "samples", "attempts", "votes",
        "suppressed", "suppress_reason", "sent_ok", "queued",
        "zone", "wait_place_ms", "wait_place_frames", "entered_via_rim",
    )
    ACK_FIELDS = (
        "ts", "event_id", "trial_id", "added", "note",
        "backend_recv_ts", "backend_db_done_ts",
        "backend_handler_ms", "backend_db_ms", "end_to_end_ms", "emit_ts",
    )

    # 給顧客的提示（取出、 無法辨識）。不寫進 emits.csv：那裡每一列都被
    # 摘要工具當成「加入購物車」統計，提示混進去會改變既有比率的分母
    PROMPT_FIELDS = (
        "ts", "event_id", "frame_id", "trial_id", "ground_truth", "kind", "condition",
        "angle", "track_id", "prompt", "label", "db_key", "sent_ok", "ref_event_id",
    )

    def __init__(self, outdir: str):
        self.dir = Path(outdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._frames = _CsvSink(self.dir / "frames.csv", self.FRAME_FIELDS,
                                flush_every=_FRAME_FLUSH_EVERY)
        self._samples = _CsvSink(self.dir / "samples.csv", self.SAMPLE_FIELDS)
        self._emits = _CsvSink(self.dir / "emits.csv", self.EMIT_FIELDS)
        self._acks = _CsvSink(self.dir / "acks.csv", self.ACK_FIELDS)
        self._prompts = _CsvSink(self.dir / "prompts.csv", self.PROMPT_FIELDS)
        # event_id → 送出當下的 epoch 時間，收到 ack 時用來算端到端延遲
        self._emit_ts: Dict[str, float] = {}
        # 等待主迴圈收尾的當前幀紀錄
        self._pending_frame: Optional[Dict[str, Any]] = None
        print(f"[measure] 量測輸出目錄: {self.dir.resolve()}")

    def write_manifest(self, manifest: Dict[str, Any]) -> None:
        path = self.dir / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"[measure] baseline 快照: {path}")

    def update_manifest(self, **extra: Any) -> None:
        """
        補寫 manifest 欄位。攝影機的實際解析度與 FPS 要開啟之後才知道，
        而那正是 baseline 必須記下的東西——設定值與實際值經常不一樣。
        """
        path = self.dir / "manifest.json"
        data: Dict[str, Any] = {}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        data.update(extra)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    def frame(self, **row: Any) -> None:
        """
        暫存本幀的管線計時。真正寫出要等 frame_done()——「整圈耗時」包含
        繪製、錄影與串流，那些發生在 process_frame 之後，所以一列完整的
        幀紀錄必須由主迴圈收尾才寫得齊。
        """
        with self._lock:
            self._pending_frame = row

    def frame_done(self, loop_ms: Optional[float] = None,
                   fps_instant: Optional[float] = None) -> None:
        with self._lock:
            row = self._pending_frame
            if row is None:
                return          # 這一幀的 process_frame 拋了例外，沒有計時可寫
            self._pending_frame = None
            row["loop_ms"] = loop_ms
            row["fps_instant"] = fps_instant
            self._frames.write(row)

    def prompt(self, **row: Any) -> None:
        with self._lock:
            self._prompts.write(row)

    def sample(self, **row: Any) -> None:
        with self._lock:
            self._samples.write(row)

    def emit(self, event_id: str, emit_ts: float,
             expect_ack: bool = True, **row: Any) -> None:
        """
        expect_ack=False 用於根本沒送出的紀錄（例如被去重抑制）。那種事件
        永遠等不到後端回覆，登記進待回覆表只會讓收尾時誤報訊號遺失。
        """
        with self._lock:
            if expect_ack:
                self._emit_ts[event_id] = emit_ts
            self._emits.write({"event_id": event_id, "ts": emit_ts, **row})

    def ack(self, event_id: str, ack_ts: float, **row: Any) -> None:
        """
        後端回覆。end_to_end_ms 以送出時間為起點——涵蓋網路與後端寫入，
        但不含辨識本身；辨識那段在 frames.csv 與 samples.csv 裡。
        """
        with self._lock:
            emit_ts = self._emit_ts.pop(event_id, None)
        e2e = None
        if emit_ts is not None:
            e2e = round((ack_ts - emit_ts) * 1000, 3)
        recv = row.get("backend_recv_ts")
        done = row.get("backend_db_done_ts")
        handler_ms = None
        if isinstance(recv, (int, float)) and isinstance(done, (int, float)):
            handler_ms = round((done - recv) * 1000, 3)
        with self._lock:
            self._acks.write({
                "ts": ack_ts,
                "event_id": event_id,
                "emit_ts": emit_ts,
                "end_to_end_ms": e2e,
                "backend_handler_ms": handler_ms,
                **row,
            })

    def unacked(self) -> int:
        """送出後沒收到回覆的筆數。收尾時非零代表有訊號在路上或被丟了。"""
        with self._lock:
            return len(self._emit_ts)

    def close(self) -> None:
        pending = self.unacked()
        if pending:
            print(f"[measure][WARN] 有 {pending} 筆送出未收到後端回覆，"
                  f"acks.csv 會少這幾列")
        for sink in (self._frames, self._samples, self._emits, self._acks, self._prompts):
            sink.close()
        print(f"[measure] 已寫出: {self.dir.resolve()}")
