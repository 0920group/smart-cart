"""先置中再判斷（SEARCH_CENTER，預設關閉）。純 Python。

尋人原地轉（含第二層盲繞的轉回）時，畫面出現候選人（物理檢查沒判可疑、這一拍有分數）且分數 ≥
SEARCH_CENTER_MIN_SCORE：停轉，轉到這個人位於相機中央 ±SEARCH_CENTER_DEG 內，停最多 SEARCH_CENTER_DWELL_S
讓狀態機用**原本的**找回條件判斷；沒找回就把這個 track 記為已檢查（SEARCH_CENTER_SKIP_S 內不再置中），恢復原本的轉動。

這裡只決定「車頭怎麼轉」。找回與否完全由狀態機 _try_reacquire_search 決定（門檻 reid_reacquire_th、
次佳差距、距離、連續幀數都不經過這個模組）。理由：同一個人在畫面中央的外觀分數（約 0.86–0.90）明顯高於邊緣（約 0.64–0.72）。
"""
from __future__ import annotations

import math
from typing import Optional

from .config import Config

CENTER_FIELDS = ("center_phase", "center_track")
MIN_OMEGA = 0.12


class SearchCenter:
    def __init__(self, config: Config):
        self.cfg = config
        self.skip: dict = {}          # track_id -> 到這個時間之前不再置中
        self.checked = 0
        self.reset()

    def reset(self) -> None:
        self.phase = "none"
        self.track: Optional[int] = None
        self._until: Optional[float] = None
        self._last_seen: Optional[float] = None

    @property
    def active(self) -> bool:
        return self.phase != "none"

    def _omega(self, b: float) -> float:
        w = max(-self.cfg.search_omega, min(self.cfg.search_omega, 1.5 * b))
        return math.copysign(max(abs(w), MIN_OMEGA), b)

    def _give_up(self, now: float, why: str, events: list) -> None:
        events.append(f"SEARCH center track {self.track} done: {why}; skip {self.cfg.search_center_skip_s:.0f}s")
        self.skip[self.track] = now + self.cfg.search_center_skip_s
        self.checked += 1
        self.reset()

    def step(self, now: float, candidates: dict, events: list) -> Optional[float]:
        """candidates：{track_id: (分數, 相機方位 rad)}（只含物理檢查沒判可疑、這一拍有分數的人）。
        回傳要送的 ω；None 代表沒在置中（呼叫端照原本的尋人轉動）。"""
        cfg = self.cfg
        if self.phase == "none":
            pick = None
            for tid, (score, b) in candidates.items():
                if score is None or score < cfg.search_center_min_score or self.skip.get(tid, -1e18) > now:
                    continue
                if pick is None or score > candidates[pick][0]:
                    pick = tid
            if pick is None:
                return None
            self.phase, self.track, self._last_seen = "center", pick, now
            events.append(f"SEARCH center track {pick} score {candidates[pick][0]:.3f} "
                          f"bearing {math.degrees(candidates[pick][1]):.1f} deg")
        c = candidates.get(self.track)
        if c is None:
            if self._last_seen is not None and now - self._last_seen > cfg.search_center_lost_s:
                self._give_up(now, "lost from view", events)
                return None
            return 0.0
        self._last_seen = now
        b = c[1]
        lim = math.radians(cfg.search_center_deg)
        if self.phase == "center":
            if abs(b) <= lim:
                self.phase = "dwell"
                self._until = now + cfg.search_center_dwell_s
                events.append(f"SEARCH center track {self.track} centered ({math.degrees(b):.1f} deg), dwell")
                return 0.0
            return self._omega(b)
        # dwell
        if self._until is None or now >= self._until:
            self._give_up(now, "not reacquired", events)
            return None
        return self._omega(b) if abs(b) > 2 * lim else 0.0

    def row(self) -> dict:
        return {"center_phase": self.phase, "center_track": "" if self.track is None else self.track}


__all__ = ["CENTER_FIELDS", "SearchCenter"]
