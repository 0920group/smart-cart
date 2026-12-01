"""找回與綁定的三個修正。

這裡只有不依賴狀態機的小類別，線上（follow/state_machine.py）與離線分析
用同一份程式：

  ScoreEvidence  F1 REACQ_EVIDENCE：同一個 track 最近 K 次分數的證據（consec／mean）
  CrossGuard     F2 CROSS_GUARD：交錯保護（重疊中消失 → 保護期 → 依等速推估位置選人）
  GestureWindow  F3 BIND_TOLERANT：綁定手勢容許短暫中斷

座標：世界座標 (x, y)，由呼叫端用里程計換算（車體座標方位左正）。框：(x1, y1, x2, y2) 像素。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence


# ---------------------------------------------------------------------------- F1
class ScoreEvidence:
    """同一個 track 最近 K 次分數。track 有一拍不在畫面就清掉它的紀錄（要重新累積）。

    consec：最近 K 次分數都 ≥ 門檻。
    mean  ：最近 K 次平均 ≥ 門檻，且最後一次 ≥ 門檻。
    紀錄不滿 K 次一律不成立。
    """

    def __init__(self, mode: str = "consec", k: int = 3):
        if mode not in ("consec", "mean"):
            raise ValueError(f"REACQ_EVIDENCE_MODE must be consec/mean, got {mode!r}")
        if k < 1:
            raise ValueError("REACQ_EVIDENCE_K must be >= 1")
        self.mode = mode
        self.k = int(k)
        self.hist: dict = {}

    def reset(self) -> None:
        self.hist = {}

    def update(self, seen_ids, scores: dict) -> None:
        """seen_ids：這一拍畫面上的 track；scores：這一拍算出分數的 {track_id: 分數}。
        在畫面上但這一拍沒算出分數（品質不足、被物理檢查排除）的 track 保留紀錄、不新增。"""
        seen = set(seen_ids)
        for tid in list(self.hist):
            if tid not in seen:
                del self.hist[tid]
        for tid, sc in scores.items():
            if sc is None:
                continue
            self.hist.setdefault(tid, deque(maxlen=self.k)).append(float(sc))

    def count(self, track_id) -> int:
        return len(self.hist.get(track_id, ()))

    def ok(self, track_id, threshold: float) -> bool:
        h = self.hist.get(track_id)
        if h is None or len(h) < self.k:
            return False
        if self.mode == "consec":
            return all(s >= threshold for s in h)
        return h[-1] >= threshold and sum(h) / len(h) >= threshold

    def describe(self, track_id) -> str:
        h = self.hist.get(track_id, ())
        return "[" + " ".join(f"{s:.3f}" for s in h) + "]"


# ---------------------------------------------------------------------------- F2
def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def h_overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    """兩框水平方向有重疊。"""
    return min(a[2], b[2]) - max(a[0], b[0]) > 0.0


@dataclass
class CrossGuardParams:
    hold_s: float = 1.5            # 分開後再等多久
    max_s: float = 5.0             # 保護期上限（從跟丟算），之後回到一般 LOST
    dup_iou: float = 0.7           # 重複框：IoU ≥ 這個值，而且…
    dup_depth_m: float = 0.3       # …深度差 < 這個值 → 視為同一人，不算重疊
    dup_contain: float = 0.0       # > 0 時：小框有這個比例以上落在大框裡（且深度差 < dup_depth_m）也算重複框。
                                   # 0＝不用（只看 IoU）。半身重複框常見 IoU 約 0.6、包含比例 0.9 以上。
    recent_s: float = 0.3          # 跟丟前這段時間內有重疊，才算「在重疊中消失」
    ambig_m: float = 0.5           # 最近與次近候選到推估位置的距離差 < 這個值 → 繼續停
    fit_from_s: float = 1.5        # 等速推估：用跟丟前 [fit_from_s, fit_to_s] 的位置線性迴歸
    fit_to_s: float = 0.2
    fit_min_pts: int = 4
    vel_cap_ms: float = 1.5        # 推估速度上限（m/s）

    @classmethod
    def from_config(cls, config) -> "CrossGuardParams":
        return cls(hold_s=getattr(config, "cross_guard_hold_s", 1.5),
                   max_s=getattr(config, "cross_guard_max_s", 5.0),
                   dup_contain=getattr(config, "dup_contain_ratio", 0.0))


def containment(a: Sequence[float], b: Sequence[float]) -> float:
    """兩框交集面積 ÷ 較小那個框的面積。"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def is_duplicate(box_a, box_b, depth_a, depth_b, p: CrossGuardParams) -> bool:
    """同一個人的重複框：IoU ≥ dup_iou（或 dup_contain > 0 且小框被包含比例 ≥ dup_contain），而且兩者深度都有效、
    相差 < dup_depth_m。深度缺一個就不當成重複框。"""
    if bbox_iou(box_a, box_b) < p.dup_iou and not (p.dup_contain > 0.0
                                                   and containment(box_a, box_b) >= p.dup_contain):
        return False
    if depth_a is None or depth_b is None or not (math.isfinite(depth_a) and math.isfinite(depth_b)):
        return False
    return abs(depth_a - depth_b) < p.dup_depth_m


def dedup(boxes: dict, depth: dict, p: CrossGuardParams, keep_first=None) -> dict:
    """去掉重複框後的 {track_id: box}。keep_first 指定的 track（目標）優先保留；其餘依 track_id 字串序。"""
    order = sorted(boxes, key=lambda t: (t != keep_first, str(t)))
    out: dict = {}
    for tid in order:
        if any(is_duplicate(boxes[tid], b, depth.get(tid), depth.get(k), p) for k, b in out.items()):
            continue
        out[tid] = boxes[tid]
    return out


def fit_velocity(samples, cap: float) -> Optional[tuple]:
    """samples: [(t, x, y)] → (vx, vy)；點數不足或時間跨度太小回 None。"""
    n = len(samples)
    if n < 2:
        return None
    tm = sum(s[0] for s in samples) / n
    den = sum((s[0] - tm) ** 2 for s in samples)
    if den < 1e-6:
        return None
    xm = sum(s[1] for s in samples) / n
    ym = sum(s[2] for s in samples) / n
    vx = sum((s[0] - tm) * (s[1] - xm) for s in samples) / den
    vy = sum((s[0] - tm) * (s[2] - ym) for s in samples) / den
    sp = math.hypot(vx, vy)
    if cap > 0 and sp > cap:
        vx, vy = vx * cap / sp, vy * cap / sp
    return (vx, vy)


class CrossGuard:
    """交錯保護。呼叫順序（每一拍一次）：

      跟隨中看得到目標      → observe_following(now, target_id, boxes, depth, world)
      這一拍轉進 LOST       → on_lost(now, reason)（盲繞造成的 LOST 不啟動）
      LOST 中（含轉進那一拍）→ update_lost(now, boxes, depth, world) → (blocked, allowed)
          blocked=True        這一拍不找回、車要停
          blocked=False 且 allowed 不是 None → 只准找回 allowed 這個 track（仍要過分數條件）
          blocked=False 且 allowed 是 None   → 保護期不在作用中，照一般 LOST
      找回、回 IDLE、解除綁定 → clear()
    """

    def __init__(self, params: Optional[CrossGuardParams] = None):
        self.p = params or CrossGuardParams()
        self.hist: deque = deque()          # 跟隨中目標的 (t, x, y)
        self.last_overlap_t: Optional[float] = None
        self.last_overlap_ids: tuple = ()
        self.active = False
        self.phase = "off"                  # off / wait_sep / hold / select
        self.t_lost: Optional[float] = None
        self.t_sep: Optional[float] = None
        self.ref: Optional[tuple] = None    # (t, x, y) 推估起點
        self.last_xy: Optional[tuple] = None
        self.vel: Optional[tuple] = None
        self.events: list = []              # 這一拍產生的事件字串（呼叫端取走）
        self.last_choice: Optional[dict] = None

    # -- 跟隨中 ---------------------------------------------------------
    def observe_following(self, now: float, target_id, boxes: dict, depth: dict, world: dict) -> None:
        self.events = []
        if self.active:
            self.clear()
        w = world.get(target_id)
        if w is not None:
            self.hist.append((now, float(w[0]), float(w[1])))
        while self.hist and now - self.hist[0][0] > 3.0:
            self.hist.popleft()
        tb = boxes.get(target_id)
        if tb is None:
            return
        others = [tid for tid, b in boxes.items()
                  if tid != target_id and h_overlap(tb, b)
                  and not is_duplicate(tb, b, depth.get(target_id), depth.get(tid), self.p)]
        if others:
            self.last_overlap_t = now
            self.last_overlap_ids = tuple(others)

    # -- 轉進 LOST ------------------------------------------------------
    def on_lost(self, now: float, reason: str) -> bool:
        """回傳是否啟動保護期。reason 是 TransitionReason 的值；BLIND_AVOID 不啟動。"""
        self.events = []
        self.active = False
        self.phase = "off"
        if str(reason) == "BLIND_AVOID":
            return False
        if self.last_overlap_t is None or now - self.last_overlap_t > self.p.recent_s:
            return False
        self.active = True
        self.phase = "wait_sep"
        self.t_lost = now
        self.t_sep = None
        self.last_choice = None
        pts = list(self.hist)
        if pts:
            t_last = pts[-1][0]
            self.last_xy = (pts[-1][1], pts[-1][2])
            use = [s for s in pts if t_last - self.p.fit_from_s <= s[0] <= t_last - self.p.fit_to_s]
            self.vel = fit_velocity(use, self.p.vel_cap_ms) if len(use) >= self.p.fit_min_pts else None
            r = use[-1] if (use and self.vel is not None) else pts[-1]
            self.ref = (r[0], r[1], r[2])
        else:
            self.last_xy, self.vel, self.ref = None, None, None
        ids = ",".join(str(i) for i in self.last_overlap_ids)
        self.events.append(f"CROSS_GUARD start (target lost while overlapping track {ids}; "
                           f"hold {self.p.hold_s}s after separation, max {self.p.max_s}s)")
        return True

    def predicted(self, now: float) -> Optional[tuple]:
        if self.ref is None:
            return None
        if self.vel is None:
            return self.last_xy
        dt = now - self.ref[0]
        return (self.ref[1] + self.vel[0] * dt, self.ref[2] + self.vel[1] * dt)

    # -- LOST 中 --------------------------------------------------------
    def update_lost(self, now: float, boxes: dict, depth: dict, world: dict):
        self.events = []
        if not self.active:
            return False, None
        p = self.p
        if now - self.t_lost >= p.max_s:
            self.events.append(f"CROSS_GUARD end (max {p.max_s}s; back to plain LOST)")
            self.clear(keep_history=True)
            return False, None
        uniq = dedup(boxes, depth, p)
        ids = list(uniq)
        any_overlap = any(h_overlap(uniq[a], uniq[b]) for i, a in enumerate(ids) for b in ids[i + 1:])
        separated = len(ids) >= 2 and not any_overlap
        if self.phase == "wait_sep":
            if separated:
                self.phase = "hold"
                self.t_sep = now
                self.events.append(f"CROSS_GUARD separated ({len(ids)} persons, no overlap); hold {p.hold_s}s")
            return True, None
        if any_overlap:
            # 分開後又重疊：重新等分開
            self.phase = "wait_sep"
            self.t_sep = None
            self.events.append("CROSS_GUARD overlap again; wait for separation")
            return True, None
        if self.phase == "hold":
            if now - self.t_sep < p.hold_s:
                return True, None
            self.phase = "select"
        # select：每一拍依當下位置重新判斷
        pred = self.predicted(now)
        cands = []
        if pred is not None:
            for tid in ids:
                w = world.get(tid)
                if w is not None:
                    cands.append((math.hypot(w[0] - pred[0], w[1] - pred[1]), tid))
        cands.sort(key=lambda c: (c[0], str(c[1])))
        choice = {"t": now, "pred": pred, "cands": [(tid, round(d, 3)) for d, tid in cands]}
        changed = self.last_choice is None or [c[0] for c in self.last_choice["cands"]] != [c[0] for c in choice["cands"]]
        if not cands:
            if changed or self.last_choice.get("result") != "none":
                self.events.append("CROSS_GUARD hold: no locatable candidate")
            choice["result"] = "none"
            self.last_choice = choice
            return True, None
        if len(cands) >= 2 and cands[1][0] - cands[0][0] < p.ambig_m:
            if self.last_choice is None or self.last_choice.get("result") != "ambiguous":
                self.events.append(f"CROSS_GUARD hold: ambiguous (track {cands[0][1]} {cands[0][0]:.2f} m vs "
                                   f"track {cands[1][1]} {cands[1][0]:.2f} m from predicted, diff < {p.ambig_m})")
            choice["result"] = "ambiguous"
            self.last_choice = choice
            return True, None
        if self.last_choice is None or self.last_choice.get("result") != f"pick{cands[0][1]}":
            other = "" if len(cands) < 2 else f"; next track {cands[1][1]} {cands[1][0]:.2f} m"
            self.events.append(f"CROSS_GUARD candidate track {cands[0][1]} ({cands[0][0]:.2f} m from predicted{other})")
        choice["result"] = f"pick{cands[0][1]}"
        self.last_choice = choice
        return False, cands[0][1]

    def clear(self, keep_history: bool = False) -> None:
        self.active = False
        self.phase = "off"
        self.t_lost = None
        self.t_sep = None
        self.last_overlap_t = None
        self.last_overlap_ids = ()
        self.last_choice = None
        if not keep_history:
            self.hist.clear()
            self.ref, self.last_xy, self.vel = None, None, None


# ---------------------------------------------------------------------------- F3
class GestureWindow:
    """綁定手勢容許短暫中斷：最近 window_s 內 R2 成立的時間累計 ≥ hold_s，且每一次中斷 ≤ max_gap_s。

    每一拍對每個看得到的 track 呼叫 update(now, track_id, r2)；不在畫面的 track 用 miss(now, seen_ids)
    記成不成立。成立時間＝相鄰兩拍都成立的時間差的總和；中斷＝兩個成立的拍之間夾著不成立（或不在畫面）的拍，
    長度是這兩個成立拍的時間差，不計入累計。中斷超過 max_gap_s 就從中斷之後重新累計（手放下再舉要重來）。
    這一拍本身必須成立才會回報 ready。
    """

    def __init__(self, window_s: float = 1.5, hold_s: float = 1.0, max_gap_s: float = 0.3):
        self.window_s = float(window_s)
        self.hold_s = float(hold_s)
        self.max_gap_s = float(max_gap_s)
        self.samples: dict = {}

    def clear(self) -> None:
        self.samples = {}

    def update(self, now: float, track_id, r2: bool) -> None:
        dq = self.samples.setdefault(track_id, deque())
        dq.append((now, bool(r2)))
        while dq and now - dq[0][0] > self.window_s:
            dq.popleft()

    def miss(self, now: float, seen_ids) -> None:
        seen = set(seen_ids)
        for tid in list(self.samples):
            if tid not in seen:
                dq = self.samples[tid]
                dq.append((now, False))
                while dq and now - dq[0][0] > self.window_s:
                    dq.popleft()
                if not any(ok for _, ok in dq):
                    del self.samples[tid]

    def accumulated(self, track_id, now: float) -> float:
        """從最新一拍往回算、沒有被 > max_gap_s 的中斷切斷的那一段裡，R2 成立的累計秒數。"""
        dq = self.samples.get(track_id)
        if not dq or not dq[-1][1]:
            return 0.0
        acc = 0.0
        prev_ok_t = None          # 往回走時，上一個（時間較晚的）成立拍
        gap_between = False       # prev_ok_t 與目前位置之間有沒有夾著不成立的拍
        for t, ok in reversed(dq):
            if now - t > self.window_s:
                break
            if ok:
                if prev_ok_t is not None:
                    dt = prev_ok_t - t
                    if gap_between:
                        if dt > self.max_gap_s:
                            break
                    else:
                        acc += dt
                prev_ok_t = t
                gap_between = False
            else:
                gap_between = True
        return acc

    def ready(self, track_id, now: float) -> bool:
        return self.accumulated(track_id, now) >= self.hold_s - 1e-9
