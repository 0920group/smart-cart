"""同款件數不超過畫面上同時看到的件數。

送出前多問一句：這個商品看得到幾件、購物車已經算了幾件。看得到的沒有比較多，就是
翻面、斷軌造成的同一件，不再加一次。這裡只放不碰模型和 Socket.IO 的部分。
"""

import threading
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Sequence, Set


class CartLedger:
    """
    視覺端的購物車件數副本，以後端的 cart_counts 為準。

    還沒有回應的送出另外記，不然回應之前下一條軌跡看到的還是舊數字。Socket.IO 執行緒
    和主迴圈都會用，所以要上鎖。replay 沒有後端，只會有 note_emit，每段開始時 clear。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._base: Counter = Counter()
        self._inflight: Dict[str, str] = {}
        self._decreased: Set[str] = set()

    def replace(self, counts: Mapping[str, int]) -> None:
        """後端通知的購物車內容，蓋掉副本（還沒回應的送出不動）。"""
        with self._lock:
            new = Counter({k: int(v) for k, v in counts.items() if int(v) > 0})
            self._decreased |= {k for k, v in self._base.items() if new[k] < v}
            self._base = new

    def pop_decreased(self) -> Set[str]:
        """
        上次問過之後，後端說變少的商品（移除、結帳、換顧客）。

        只比後端的數字。送出中的那筆收到回應時總數也會往下掉，但那不是購物車變少。
        """
        with self._lock:
            decreased, self._decreased = self._decreased, set()
            return decreased

    def note_emit(self, event_id: str, db_key: str) -> None:
        with self._lock:
            self._inflight[event_id] = db_key

    def resolve(self, event_id: str) -> None:
        """這筆送出有結果了：寫入的話後端的 cart_counts 已經算進去；丟棄就不該再算。"""
        with self._lock:
            self._inflight.pop(event_id, None)

    def count(self, db_key: str) -> int:
        with self._lock:
            return self._base[db_key] + sum(1 for k in self._inflight.values() if k == db_key)

    def clear(self) -> None:
        with self._lock:
            self._base.clear()
            self._inflight.clear()
            self._decreased.clear()


def _overlap_of_smaller(a: Sequence[float], b: Sequence[float]) -> float:
    """交集 ÷ 較小的框。一個框包在另一個裡面時 IoU 很低，這個比例才看得出來。"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return float(w * h / smaller) if smaller > 0 else 0.0


def count_objects(boxes: Iterable[Sequence[float]], overlap_max: float) -> int:
    """
    這些框是幾件商品。和已算的框重疊超過 overlap_max 的視為同一件被拆成兩個框。

    只擋得住重疊的拆框，上下斷成兩截、幾乎不重疊的擋不住，那靠 VisibleStreak 的連續幀。
    """
    kept: List[Sequence[float]] = []
    for box in boxes:
        if all(_overlap_of_smaller(box, k) <= overlap_max for k in kept):
            kept.append(box)
    return len(kept)


class VisibleStreak:
    """每個標籤「至少 n 件」連續成立了幾幀。一閃而過的兩個框不算兩件。"""

    def __init__(self, frames_required: int) -> None:
        self.frames_required = frames_required
        self._streak: Dict[str, Dict[int, int]] = {}

    def update(self, counts: Mapping[str, int]) -> None:
        updated: Dict[str, Dict[int, int]] = {}
        for label, n in counts.items():
            old = self._streak.get(label, {})
            updated[label] = {i: old.get(i, 0) + 1 for i in range(1, n + 1)}
        self._streak = updated

    def stable(self, label: str) -> int:
        """最多可以確定看得到幾件。"""
        streak = self._streak.get(label, {})
        return max((n for n, frames in streak.items() if frames >= self.frames_required),
                   default=0)

    def clear(self) -> None:
        self._streak.clear()


def gate_holds(counted: int, visible: int) -> bool:
    """購物車已經有這款，而且看得到的沒有比較多：這一件是已經算過的，不再加。"""
    return counted > 0 and visible <= counted


def should_release(counted: int, visible: int) -> bool:
    """
    被擋下的軌跡該不該補送。

    一定要同時看到兩件以上才算證據。不然顧客確認取出、商品其實還在籃子裡，或從購物車
    刪掉認錯的商品，都會被立刻加回去。
    """
    return visible >= 2 and visible > counted
