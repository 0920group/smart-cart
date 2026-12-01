"""籃框與籃底的 ROI：兩個四邊形，座標正規化到 0–1。

放置確認（P2）要知道畫面上哪裡是籃框、哪裡是籃底：商品要「經過籃框進來」、
「放在籃底」才算放進籃子。兩個四邊形用一次性點選校正（tools/calibrate_roi.py），
存在 config.yaml 的 basket_roi 區塊。

每個四邊形的點順序固定為**遠左、遠右、近右、近左**（遠＝離相機遠＝畫面上方，
左右以畫面為準）。座標正規化到 0–1，點選時用的螢幕解析度不影響結果。

籃底「大致落在籃框裡面」的檢查刻意放寬：斜俯拍時籃底的投影比籃框低，
近端兩角會落在籃框四邊形外面（例如俯角 55° 時：籃底近端 y≈670、籃框近端 y≈600，
1280x720）。所以只檢查籃底的中心與遠端兩角在籃框內、籃底比籃框小。
點錯順序或把籃框籃底對調，這幾項至少會有一項不成立。

本模組只做計算，不碰相機、不載入 cv2，可以單獨測試。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]
Quad = Tuple[Point, Point, Point, Point]

CORNER_NAMES = ("遠左", "遠右", "近右", "近左")
QUAD_NAMES = {"rim": "籃框", "floor": "籃底"}

# 籃底遠端兩角允許超出籃框的距離（正規化座標）。點是人點的，差幾個像素很正常。
FLOOR_MARGIN = 0.02
MIN_AREA = 0.005            # 四邊形面積下限（畫面面積的比例），太小多半是點錯


class ROIError(ValueError):
    """ROI 的點不合理。訊息要讓操作的人看得懂該怎麼重點。"""


# ── 幾何 ──────────────────────────────────────────────────────────────────────

def signed_area(quad: Sequence[Point]) -> float:
    """鞋帶公式。畫面座標 y 向下，照遠左→遠右→近右→近左的順序時為正。"""
    s = 0.0
    for i in range(len(quad)):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % len(quad)]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_cross(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """兩線段是否在內部相交（共用端點不算）。"""
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def is_self_intersecting(quad: Sequence[Point]) -> bool:
    """四邊形只有兩組對邊可能交叉：0-1 對 2-3、1-2 對 3-0。"""
    a, b, c, d = quad
    return segments_cross(a, b, c, d) or segments_cross(b, c, d, a)


def point_in_quad(pt: Point, quad: Sequence[Point], margin: float = 0.0) -> bool:
    """凸或凹四邊形都適用（射線法）；margin > 0 時，離邊界這麼近的外側點也算在內。"""
    x, y = pt
    inside = False
    n = len(quad)
    for i in range(n):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xs = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xs:
                inside = not inside
    if inside or margin <= 0:
        return inside
    return min(_dist_to_segment(pt, quad[i], quad[(i + 1) % n]) for i in range(n)) <= margin


def _dist_to_segment(p: Point, a: Point, b: Point) -> float:
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L))
    cx, cy = ax + t * dx, ay + t * dy
    return ((p[0] - cx) ** 2 + (p[1] - cy) ** 2) ** 0.5


def centroid(quad: Sequence[Point]) -> Point:
    return (sum(p[0] for p in quad) / len(quad), sum(p[1] for p in quad) / len(quad))


# ── 驗證 ─────────────────────────────────────────────────────────────────────

def to_quad(raw: Any, name: str) -> Quad:
    """設定檔裡的 [[x, y], ...] → 四個 (x, y)，順便檢查格式與範圍。"""
    label = QUAD_NAMES.get(name, name)
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        n = len(raw) if isinstance(raw, (list, tuple)) else "不是清單"
        raise ROIError(f"{label}（basket_roi.{name}）要剛好 4 個點，收到 {n}")
    pts = []
    for i, p in enumerate(raw):
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ROIError(f"{label}第 {i + 1} 點（{CORNER_NAMES[i]}）格式要是 [x, y]，收到 {p!r}")
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError) as e:
            raise ROIError(f"{label}第 {i + 1} 點（{CORNER_NAMES[i]}）不是數字：{p!r}") from e
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ROIError(f"{label}第 {i + 1} 點（{CORNER_NAMES[i]}）座標 {p!r} 超出 0–1；"
                           "座標要除以畫面寬高（正規化）")
        pts.append((x, y))
    return tuple(pts)  # type: ignore[return-value]


def validate_quad(quad: Quad, name: str) -> None:
    label = QUAD_NAMES.get(name, name)
    order = "、".join(CORNER_NAMES)
    if is_self_intersecting(quad):
        raise ROIError(f"{label}的四邊交叉成 8 字形：點的順序錯了，要照{order}的順序點")
    area = signed_area(quad)
    if area < 0:
        raise ROIError(f"{label}是逆著點的（例如先點了右邊，或從近端開始點）：要照{order}的順序點")
    if area < MIN_AREA:
        raise ROIError(f"{label}面積只有畫面的 {area:.1%}，太小了，可能點到同一個位置")
    far_y = (quad[0][1] + quad[1][1]) / 2
    near_y = (quad[2][1] + quad[3][1]) / 2
    if far_y >= near_y:
        raise ROIError(f"{label}的遠端（第 1、2 點）比近端（第 3、4 點）還低：遠端是畫面上方，"
                       f"要照{order}的順序點")


def validate_pair(rim: Quad, floor: Quad) -> None:
    """籃底要大致落在籃框裡面（見模組說明：近端兩角允許超出）。"""
    validate_quad(rim, "rim")
    validate_quad(floor, "floor")
    if signed_area(floor) >= signed_area(rim):
        raise ROIError("籃底比籃框還大：可能把籃框和籃底點反了（先點籃框上緣，再點籃底）")
    if not point_in_quad(centroid(floor), rim):
        raise ROIError("籃底的中心在籃框外面：籃框或籃底點錯位置了")
    for i in (0, 1):
        if not point_in_quad(floor[i], rim, FLOOR_MARGIN):
            raise ROIError(f"籃底第 {i + 1} 點（{CORNER_NAMES[i]}）在籃框外面，可能點錯順序")


# ── 設定區塊 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BasketROI:
    """config.yaml 的 basket_roi。rim／floor 都是 None 代表還沒校正。"""

    rim: Optional[Quad]
    floor: Optional[Quad]
    reference_image: Optional[str]
    calibrated_at: Optional[str]
    resolution: Optional[Tuple[int, int]]
    max_shift_px: int

    @property
    def calibrated(self) -> bool:
        return self.rim is not None and self.floor is not None

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "BasketROI":
        raw = raw or {}
        has_rim, has_floor = raw.get("rim") is not None, raw.get("floor") is not None
        if has_rim != has_floor:
            missing = "floor（籃底）" if has_rim else "rim（籃框）"
            raise ROIError(f"basket_roi 只有一半：缺 {missing}。重新執行 tools/calibrate_roi.py")
        rim = floor = None
        if has_rim:
            rim, floor = to_quad(raw["rim"], "rim"), to_quad(raw["floor"], "floor")
            validate_pair(rim, floor)
        res = raw.get("resolution")
        if res is not None:
            if not isinstance(res, (list, tuple)) or len(res) != 2 or min(int(v) for v in res) <= 0:
                raise ROIError(f"basket_roi.resolution 要是 [寬, 高]，收到 {res!r}")
            res = (int(res[0]), int(res[1]))
        shift = int(raw.get("max_shift_px", 15))
        if shift <= 0:
            raise ROIError(f"basket_roi.max_shift_px 要 > 0，收到 {shift}")
        return cls(rim=rim, floor=floor,
                   reference_image=raw.get("reference_image"),
                   calibrated_at=None if raw.get("calibrated_at") is None else str(raw["calibrated_at"]),
                   resolution=res, max_shift_px=shift)

    def to_pixels(self, width: int, height: int) -> Dict[str, List[Tuple[float, float]]]:
        """換回某個解析度下的像素座標（疊圖、P2 判斷用）。"""
        if not self.calibrated:
            raise ROIError("basket_roi 還沒校正")
        return {name: [(x * width, y * height) for x, y in quad]
                for name, quad in (("rim", self.rim), ("floor", self.floor))}


def normalise(points: Sequence[Sequence[float]], width: int, height: int) -> Quad:
    if width <= 0 or height <= 0:
        raise ROIError(f"畫面尺寸不合理：{width}x{height}")
    return tuple((round(float(x) / width, 5), round(float(y) / height, 5))  # type: ignore[return-value]
                 for x, y in points)


# ── 點選流程（tools/calibrate_roi.py 的互動部分抽出來的純邏輯）─────────────────

STEPS = tuple(f"{QUAD_NAMES[q]}第 {i + 1} 個角（{CORNER_NAMES[i]}）"
              for q in ("rim", "floor") for i in range(4))


class ClickSequence:
    """依序收 8 個點：籃框 4 角、籃底 4 角。支援復原與全部重來。"""

    def __init__(self) -> None:
        self.points: List[Point] = []

    def add(self, x: float, y: float) -> bool:
        """收下一點；8 點都點完之後再點不收，回傳 False。"""
        if self.complete:
            return False
        self.points.append((float(x), float(y)))
        return True

    def undo(self) -> None:
        if self.points:
            self.points.pop()

    def reset(self) -> None:
        self.points.clear()

    @property
    def complete(self) -> bool:
        return len(self.points) == len(STEPS)

    def prompt(self) -> str:
        if self.complete:
            return "8 個點都點完了：Enter 確認寫檔，u 復原上一點，r 全部重來，q 放棄"
        return f"現在點：{STEPS[len(self.points)]}（{len(self.points) + 1}/8）"

    def result(self, width: int, height: int) -> Tuple[Quad, Quad]:
        """像素點 → 正規化的 (籃框, 籃底)，並驗證。點不完整或不合理就丟 ROIError。"""
        if not self.complete:
            raise ROIError(f"還沒點完：{len(self.points)}/8")
        rim = normalise(self.points[:4], width, height)
        floor = normalise(self.points[4:], width, height)
        validate_pair(rim, floor)
        return rim, floor


# ── 寫回 config.yaml（只換 basket_roi 區塊，保留其他內容與註解）─────────────────

def render_block(rim: Quad, floor: Quad, reference_image: str, calibrated_at: str,
                 resolution: Tuple[int, int], max_shift_px: int) -> str:
    def pts(q: Quad) -> str:
        return "[" + ", ".join(f"[{x:.5f}, {y:.5f}]" for x, y in q) + "]"
    return (
        "basket_roi:\n"
        f"  rim: {pts(rim)}\n"
        f"  floor: {pts(floor)}\n"
        f"  reference_image: {reference_image}\n"
        f"  calibrated_at: '{calibrated_at}'\n"
        f"  resolution: [{resolution[0]}, {resolution[1]}]\n"
        f"  max_shift_px: {max_shift_px}                             # 未校正。籃子偏移檢查的容許像素（目前未使用）\n"
    )


def replace_block(text: str, key: str, block: str) -> str:
    """把 YAML 頂層 `key:` 那一段（到下一個頂層鍵或檔尾）換成 block。

    區塊前面緊鄰的註解屬於說明，保留不動。沒有這個鍵就接在檔尾。
    """
    lines = text.splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if l.rstrip("\r\n") == f"{key}:"
                  or l.startswith(f"{key}: ") or l.startswith(f"{key}:#")), None)
    if start is None:
        sep = "" if not text or text.endswith("\n\n") else ("\n" if text.endswith("\n") else "\n\n")
        return text + sep + block
    end = start + 1
    while end < len(lines):
        l = lines[end]
        if l.strip() and not l[0].isspace() and not l.lstrip().startswith("#"):
            break
        end += 1
    # 區塊尾端的空行與下一段的說明註解不屬於這個區塊
    while end > start + 1 and (not lines[end - 1].strip() or
                               (lines[end - 1].lstrip().startswith("#") and not lines[end - 1][0].isspace())):
        end -= 1
    if not block.endswith("\n"):
        block += "\n"
    return "".join(lines[:start]) + block + "".join(lines[end:])
