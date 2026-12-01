"""條件 B：找回本人「外觀＋位置」（提案，TIERB_SHADOW 影子模式，預設關閉）。

只計算與記錄，不改變任何狀態轉換或控制輸出。現有找回條件 A（≥ REID_REACQUIRE_TH 0.80、次佳差距、0.6–4.0 m、
連續 3 幀）完全不動。

條件 B（全部成立才算「會認」）：
  時間窗    失去本人（本人 track 不再被看到，含進入 LOST／盲繞／短暫遮擋）後 TIERB_WINDOW_S 內；超過就只用條件 A。
  分數      候選人分數 ≥ TIERB_SCORE（預設 0.75＝核對門檻）。
  位置吻合  候選人（里程計座標）與推估本人位置的距離 ≤ r(t) = min(TIERB_R0 + TIERB_VMAX·t, TIERB_RMAX)，
            t＝失去本人後的秒數。推估位置＝失去前最後的位置＋最近 1 s 的速度 × t（點少於 3 或跨度 < 0.5 s → 靜止；
            速度上限 1.0 m/s）。
  排他      r(t) 內只有這一位候選人，且 r(t)+TIERB_EXCL_MARGIN_M（0.5 m）內沒有其他人；畫面裡有人沒有深度（位置未知）
            時不算排他（保守）。
  連續      同一位候選人連續 TIERB_FRAMES（預設 5）幀都成立。
  距離      候選人離車 SEARCH_REACQ_MIN_M–SEARCH_REACQ_MAX_M（0.6–4.0 m），與條件 A 讀同一組設定。
  開窗原因  只有一般跟丟（TARGET_LOST、跟隨中短暫被遮擋）與盲繞（BLIND_AVOID，含其後的轉回與尋人）才開時間窗；
            週期核對失敗（VERIFY_FAILED、VERIFY_DEFERRED_TIMEOUT）與物理檢查（GUARD_SUSPICIOUS）造成的 LOST 不開——
            那兩條是防「追蹤編號偷換成別人」的防線，不讓條件 B 用連續 5 幀推翻。

這個類別不依賴狀態機：呼叫端每拍給「本人是否在跟隨中被看到、本人位置、其他候選人的（分數、位置）」。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

# 轉進 LOST 時，只有這些原因會開條件 B 的時間窗（其餘例如 VERIFY_FAILED、VERIFY_DEFERRED_TIMEOUT、GUARD_SUSPICIOUS 不開）
OPEN_REASONS = frozenset({"TARGET_LOST", "BLIND_AVOID"})

TIERB_FIELDS = ("tierb_window", "tierb_r", "tierb_candidate", "tierb_score", "tierb_dist", "tierb_exclusive",
                "tierb_streak", "tierb_would_accept")


@dataclass(frozen=True)
class TierBParams:
    window_s: float = 5.0
    score_th: float = 0.75
    r0: float = 0.4
    vmax: float = 1.0
    rmax: float = 1.2
    frames: int = 5
    excl_margin_m: float = 0.5
    hist_s: float = 1.0
    vel_cap: float = 1.0
    dist_min_m: float = 0.6
    dist_max_m: float = 4.0

    @classmethod
    def from_config(cls, config) -> "TierBParams":
        g = lambda n, d: getattr(config, n, d)  # noqa: E731
        return cls(window_s=g("tierb_window_s", 5.0), score_th=g("tierb_score", 0.75), r0=g("tierb_r0", 0.4),
                   vmax=g("tierb_vmax", 1.0), rmax=g("tierb_rmax", 1.2), frames=g("tierb_frames", 5),
                   excl_margin_m=g("tierb_excl_margin_m", 0.5),
                   dist_min_m=g("search_reacq_min_m", 0.6), dist_max_m=g("search_reacq_max_m", 4.0))


def empty_row() -> dict:
    return {k: "" for k in TIERB_FIELDS}


class TierB:
    def __init__(self, params: TierBParams):
        self.p = params
        self.hist: deque = deque()
        self.t_lost: Optional[float] = None
        self.p0: Optional[tuple] = None
        self.vel: Optional[tuple] = None
        self.streak: dict = {}
        self.blocked = False             # 這次失去是核對失敗／物理檢查造成：不開時間窗，直到再看到本人
        self.accepts = 0
        self.last: dict = empty_row()

    def _velocity(self) -> Optional[tuple]:
        pts = list(self.hist)
        if len(pts) < 3 or pts[-1][0] - pts[0][0] < 0.5:
            return None
        dt = pts[-1][0] - pts[0][0]
        vx, vy = (pts[-1][1] - pts[0][1]) / dt, (pts[-1][2] - pts[0][2]) / dt
        sp = math.hypot(vx, vy)
        if sp > self.p.vel_cap:
            vx, vy = vx * self.p.vel_cap / sp, vy * self.p.vel_cap / sp
        return vx, vy

    def radius(self, t: float) -> float:
        return min(self.p.r0 + self.p.vmax * max(0.0, t), self.p.rmax)

    def predicted(self, now: float) -> Optional[tuple]:
        if self.p0 is None:
            return None
        t = now - self.t_lost
        if self.vel is None:
            return self.p0
        return self.p0[0] + self.vel[0] * t, self.p0[1] + self.vel[1] * t

    def update(self, now: float, target_seen: bool, target_pos: Optional[tuple], candidates: dict,
               lost_reason: Optional[str] = None) -> dict:
        """target_seen：這一拍在跟隨中看到本人（FOLLOWING／WAITING 且本人 track 在畫面）。
        candidates：{track_id: (分數或 None, 世界座標 (x, y) 或 None[, 離車距離 m 或 None])}，不含正在跟隨的本人；
        沒給離車距離時當作不知道（距離條件不成立）。
        lost_reason：這一拍轉進 LOST 的原因（TransitionReason 的值）；None＝這一拍沒有轉換（例如跟隨中短暫被遮擋）。
        回傳 tierb_* 欄位。"""
        p = self.p
        if target_seen:
            if target_pos is not None:
                self.hist.append((now, float(target_pos[0]), float(target_pos[1])))
                while self.hist and now - self.hist[0][0] > p.hist_s:
                    self.hist.popleft()
            self.t_lost, self.p0, self.vel, self.streak = None, None, None, {}
            self.blocked = False
            self.last = dict(empty_row(), tierb_window=0)
            return self.last
        if self.t_lost is None:
            self.blocked = lost_reason is not None and str(lost_reason) not in OPEN_REASONS
            if self.hist:
                t_last, x, y = self.hist[-1]
                self.t_lost, self.p0, self.vel = t_last, (x, y), self._velocity()
            else:
                self.t_lost, self.p0, self.vel = now, None, None
            self.hist.clear()
        elif lost_reason is not None and str(lost_reason) not in OPEN_REASONS:
            self.blocked = True                  # 短暫遮擋開了窗，接著卻是核對失敗／物理檢查轉 LOST：關掉
        t = now - self.t_lost
        if self.blocked or self.p0 is None or t > p.window_s:
            self.streak = {}
            self.last = dict(empty_row(), tierb_window=0)
            return self.last
        pred = self.predicted(now)
        r = self.radius(t)
        dist = {}
        unknown = 0
        for tid, c in candidates.items():
            pos = c[1]
            if pos is None:
                unknown += 1
            else:
                dist[tid] = math.hypot(pos[0] - pred[0], pos[1] - pred[1])
        within = [tid for tid, d in dist.items() if d <= r]
        if within:
            cand = min(within, key=lambda k: dist[k])
        elif dist:
            cand = min(dist, key=lambda k: dist[k])
        else:
            cand = None
        exclusive = (len(within) == 1 and unknown == 0
                     and not any(d <= r + p.excl_margin_m for tid, d in dist.items() if tid != cand))
        score = None if cand is None else candidates[cand][0]
        rng = None if cand is None or len(candidates[cand]) < 3 else candidates[cand][2]
        in_range = rng is not None and math.isfinite(rng) and p.dist_min_m <= rng <= p.dist_max_m
        ok = bool(cand is not None and cand in within and exclusive and score is not None and score >= p.score_th
                  and in_range)
        n = (self.streak.get(cand, 0) + 1) if ok else 0
        self.streak = {cand: n} if cand is not None else {}
        would = ok and n >= p.frames
        if would:
            self.accepts += 1
        self.last = {"tierb_window": 1, "tierb_r": f"{r:.2f}", "tierb_candidate": "" if cand is None else cand,
                     "tierb_score": "" if score is None else f"{score:.3f}",
                     "tierb_dist": "" if cand is None else f"{dist[cand]:.2f}",
                     "tierb_exclusive": int(exclusive), "tierb_streak": n, "tierb_would_accept": int(would)}
        return self.last


__all__ = ["OPEN_REASONS", "TIERB_FIELDS", "TierB", "TierBParams", "empty_row"]
