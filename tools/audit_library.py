"""
找出特徵庫裡「有毒」的圖片

一張拍歪、裁壞或背景太多的入庫圖，可能比缺一張圖更糟——它會變成其他類別
查詢的最近鄰，毒害整個類別。

毒性分數（只用 products/ 內部結構算，不碰 test/ 標籤）：

    toxicity = 對其他類別的最高相似度 - 對自己類別的平均相似度

分數越高，代表這張圖離別的類別比離自己同伴還近。因為選圖準則完全不依賴
test/，之後拿 test/ 驗證移除效果才不會是循環論證。

用法：
    python tools/audit_library.py
    python tools/audit_library.py --show 20 --sweep 5 10 15 20 30
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dino_faiss_search import DinoV2Embedder, FeatureLibrary
from dino_onnx_utils import ensure_onnx_model


def collect(root: Path) -> Tuple[List[Path], np.ndarray]:
    paths, labels = [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(p for p in d.rglob("*")
                        if p.suffix.lower() in FeatureLibrary.IMAGE_EXTENSIONS):
            paths.append(f)
            labels.append(d.name)
    return paths, np.array(labels)


def evaluate(q_emb, q_labels, lib_emb, lib_labels, keep: np.ndarray) -> dict:
    """在僅保留 keep 的特徵庫上評估查詢表現。"""
    sims = q_emb @ lib_emb[keep].T
    kept_labels = lib_labels[keep]
    best = sims.argmax(axis=1)
    pred = kept_labels[best]
    top1 = sims.max(axis=1)
    return {
        "acc": float((pred == q_labels).mean()),
        "errors": int((pred != q_labels).sum()),
        "mean_sim": float(top1.mean()),
        "pred": pred,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="稽核特徵庫圖片品質")
    ap.add_argument("--library-root", default="products")
    ap.add_argument("--test-root", default="test")
    ap.add_argument("--onnx", default="dinov2_base.onnx")
    ap.add_argument("--show", type=int, default=15, help="列出毒性最高的前幾張")
    ap.add_argument("--sweep", type=int, nargs="+", default=[5, 10, 15, 20, 30],
                    help="依序移除前 N 張毒性最高者並評估")
    args = ap.parse_args()

    onnx = ensure_onnx_model(args.onnx)
    embedder = DinoV2Embedder(model_size="base", onnx_path=str(onnx))

    lib_paths, lib_labels = collect(Path(args.library_root))
    q_paths, q_labels = collect(Path(args.test_root))
    print(f"特徵庫 {len(lib_paths)} 張 / 查詢 {len(q_paths)} 張\n")

    lib_emb = embedder.extract_batch(lib_paths, batch_size=32)
    q_emb = embedder.extract_batch(q_paths, batch_size=32)

    # ── 毒性分數：只用 products/ 內部結構 ──────────────────────────────────
    S = lib_emb @ lib_emb.T
    np.fill_diagonal(S, -np.inf)

    own_mean, other_max = [], []
    for i in range(len(lib_paths)):
        same = lib_labels == lib_labels[i]
        same[i] = False
        own_mean.append(S[i][same].mean())
        other_max.append(S[i][lib_labels != lib_labels[i]].max())
    own_mean, other_max = np.array(own_mean), np.array(other_max)
    toxicity = other_max - own_mean
    order = np.argsort(-toxicity)

    print("=" * 96)
    print(f"毒性最高的 {args.show} 張入庫圖（分數 = 異類最高相似度 - 同類平均相似度）")
    print("=" * 96)
    print(f"{'tox':>7}{'異類最高':>10}{'同類平均':>10}  {'最像的異類':<34}{'檔案'}")
    print("-" * 96)
    for i in order[:args.show]:
        rival_idx = np.where(lib_labels != lib_labels[i],
                             S[i], -np.inf).argmax()
        print(f"{toxicity[i]:>7.4f}{other_max[i]:>10.4f}{own_mean[i]:>10.4f}  "
              f"{lib_labels[rival_idx][:32]:<34}{lib_paths[i].name}")

    # ── 描述性診斷：實際害 test/ 出錯的是哪幾張（不用於選圖）──────────────
    base = evaluate(q_emb, q_labels, lib_emb, lib_labels,
                    np.arange(len(lib_paths)))
    sims = q_emb @ lib_emb.T
    winners = sims.argmax(axis=1)
    culprits = Counter(
        lib_paths[w].name for w, p, t in zip(winners, base["pred"], q_labels) if p != t
    )
    print()
    print("=" * 96)
    print("描述性診斷：實際吸走錯誤查詢的入庫圖（僅供參考，未用於上面的評分）")
    print("=" * 96)
    for name, c in culprits.most_common(10):
        print(f"  {c:>2}x  {name}")

    # ── 移除掃描：以 test/ 誠實驗證 ────────────────────────────────────────
    print()
    print("=" * 96)
    print("移除毒性最高的前 N 張後，在 test/ 上的表現")
    print("=" * 96)
    print(f"{'移除':>6}{'剩餘':>6}{'top-1':>9}{'錯誤數':>8}{'平均相似度':>12}")
    print("-" * 44)
    print(f"{0:>6}{len(lib_paths):>6}{base['acc']*100:>8.1f}%{base['errors']:>8}"
          f"{base['mean_sim']:>12.4f}")
    for n in args.sweep:
        keep = np.setdiff1d(np.arange(len(lib_paths)), order[:n])
        r = evaluate(q_emb, q_labels, lib_emb, lib_labels, keep)
        delta = (r["acc"] - base["acc"]) * 100
        print(f"{n:>6}{len(keep):>6}{r['acc']*100:>8.1f}%{r['errors']:>8}"
              f"{r['mean_sim']:>12.4f}   {delta:+.1f}pp")

    print()
    print("注意：選圖準則完全不使用 test/ 標籤，因此上表是誠實的樣本外驗證。")


if __name__ == "__main__":
    main()
