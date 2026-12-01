"""config.yaml → frozen dataclass，環境變數可覆寫。

為什麼是 YAML 而不是 follow/config.py 那種純環境變數：這裡的設定有結構
（backbone / preprocess / retrieval 三組），而且 preprocess 那組要整組序列化
進特徵庫的中繼資料當指紋。環境變數覆寫仍然保留，理由與 follow/config.py
相同：同一個 image 不重建就能在車上改參數。

指紋（fingerprint）是本模組存在的真正原因。用 CLAHE 建的庫配上不帶 CLAHE 的
查詢不會報任何錯，只會讓準確率掉幾個百分點——那種錯查不出來，只能靠建庫時
把設定存下來、載入時比對。
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .pair_color import PairColor
from .roi import BasketROI, ROIError

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"

BACKBONES = ("dinov2", "dinov3")
BACKBONE_SIZES = ("small", "base", "large", "giant")
ALPHA_MODES = ("black", "pad_color")
AGGREGATES = ("max",)
TTA_KINDS = ("brightness", "contrast", "flip", "rotate")


class ConfigError(ValueError):
    """設定檔本身有問題：缺欄位、值不在允許範圍、型別不對。"""


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return default if raw is None or raw.strip() == "" else raw.strip()


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} 必須是數字，收到 {raw!r}") from None


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} 必須是整數，收到 {raw!r}") from None


EDGE_SIDE_NAMES = ("left", "right", "top", "bottom")


def _edge_sides(raw) -> Tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ConfigError(f"detect.edge_sides 要是清單，收到 {raw!r}")
    bad = [s for s in raw if s not in EDGE_SIDE_NAMES]
    if bad:
        raise ConfigError(f"detect.edge_sides 只能是 {EDGE_SIDE_NAMES}，收到 {bad}")
    return tuple(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} 必須是布林值（1/0、true/false），收到 {raw!r}")


def _require(section: Dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ConfigError(f"設定缺少 {where}.{key}")
    return section[key]


def _choice(value: Any, allowed: Tuple[str, ...], where: str) -> str:
    text = str(value)
    if text not in allowed:
        raise ConfigError(f"{where} 必須是 {list(allowed)} 之一，收到 {text!r}")
    return text


@dataclass(frozen=True)
class Paths:
    gallery_root: Path
    cart_data_root: Path
    features: Path
    eval_output_root: Path

    @property
    def eval_root(self) -> Path:
        """查詢集根目錄：<cart_data_root>/eval/<label>/*.jpg"""
        return self.cart_data_root / "eval"

    @property
    def manifest(self) -> Path:
        return self.eval_root / "manifest.csv"


@dataclass(frozen=True)
class Backbone:
    name: str
    size: str
    onnx: Path
    input_size: int


@dataclass(frozen=True)
class Preprocess:
    """建庫與查詢都必須用同一組。整組會寫進特徵庫中繼資料。"""

    pad_to_square: bool
    pad_color: Tuple[int, int, int]
    alpha_background: str
    clahe: bool
    clahe_clip_limit: float
    clahe_tile_grid: int
    patch_mean: bool
    query_tta: bool
    build_tta: Tuple[str, ...]


@dataclass(frozen=True)
class Retrieval:
    top_k: int
    aggregate: str
    threshold: float
    margin: float


@dataclass(frozen=True)
class Detect:
    """裁切品質閘。main.py 與評估裁切工具共用同一組值。"""

    yolo_weights: str
    min_crop_px: int
    edge_margin_px: int
    min_det_confidence: float
    min_sharpness: float
    crop_padding: float
    # 偵測結果依類別分流（hand／product）。預設關閉，退路版本的 32 類權重
    # 沒有這兩個類別
    class_split: bool = False
    edge_sides: Tuple[str, ...] = ("left", "right", "top", "bottom")

    def crop_settings(self):
        from .crops import CropSettings

        return CropSettings(
            min_crop_px=self.min_crop_px,
            edge_margin_px=self.edge_margin_px,
            min_det_confidence=self.min_det_confidence,
            min_sharpness=self.min_sharpness,
            crop_padding=self.crop_padding,
            edge_sides=self.edge_sides,
        )


@dataclass(frozen=True)
class Evaluate:
    recall_at: Tuple[int, ...]
    map_at: int
    negative_dirname: str
    batch_size: int


@dataclass(frozen=True)
class Camera:
    """即時相機要求的解析度與幀率。實際值可能不同，manifest 兩者都記；影片 replay 不套用。"""

    width: int = 1280
    height: int = 720
    fps: int = 30


@dataclass(frozen=True)
class Placement:
    """放置確認與取出提示的門檻，給 recognition/placement.py 與放置狀態機用。實際值在 config.yaml。"""

    # 預設關閉，要和 detect.class_split 一起開。開啟但沒有 basket_roi 或
    # class_split 關閉時，自動視為關閉（recognition/placement_fsm.resolve）
    enabled: bool = False
    rim_inside_min: float = 0.5          # mask 至少這個比例在籃框內，算進入籃子
    contact_dilate_frac: float = 0.015   # 手部 mask 膨脹量，畫面對角線的比例
    contact_min: float = 0.02            # 接觸比例超過這個值算「碰到手」
    release_frames: int = 15             # 連續這麼多幀沒碰到手才算放手
    still_frac: float = 0.02             # 位移小於畫面對角線的這個比例算靜止
    floor_inside_min: float = 0.7        # mask 至少這個比例在籃底 ROI 內（不使用，放下只看接地點）
    occlusion_max: float = 0.3           # 手蓋住商品框超過這個比例，這一幀不做判斷
    removal_contact_frames: int = 30     # 已放下的商品離開籃框前這麼多幀內碰過手，才送取出提示
    removal_grace_frames: int = 30       # 碰過手後消失的商品：手離開籃框再等這麼多幀沒回來，才送提示
    removal_reappear_iou: float = 0.2    # 新軌跡的框和消失前的框重疊到這個 IoU，算商品又出現了
    # 下面兩項在設定檔沒寫時關閉。
    # PLACED 的商品出框前這麼多幀內沒碰到手，維持 PLACED（當成被擋住）。0＝關閉
    placed_leave_contact_frames: int = 0
    # 已加入的商品最後一次看到時在籃框外，消失後送取出提示，不要求碰過手
    vanish_outside_prompt: bool = False
    # 上一項的兩個限制，預設不限制。
    # 最後一次看到時 rim_ratio 不超過這個值才算「在籃外」（整件出框，不是擠出一半）
    vanish_outside_rim_max: float = 1.0
    # 只靠上一項才會提示的消失，多等這麼多幀；期間在原位置附近再出現就不提示
    vanish_outside_extra_frames: int = 0
    # 手伸進來時商品已偵測不到，手和商品沒有一幀重疊，算不到碰手。
    # 已加入、放好的商品消失後這麼多幀內，籃框內的手碰到它最後的框，就算消失時碰過手。0＝關閉
    vanish_hand_frames: int = 0
    # 接手購物車商品 A 的軌跡定論成別的商品，
    # A 就沒有軌跡代表，拿走時不會提示。開啟時 A 掛回「待認領」：同款都看得到就算認領；
    # 手進過籃框、離開後 removal_grace_frames 幀同款仍不夠，就送 A 的取出提示
    orphan_prompt: bool = False
    # 待認領的商品只在這次伸手後籃內看得到的件數變少、而且少的比已送的取出提示多時才提示。
    # False＝只要同款看不到就提示
    orphan_need_drop: bool = True
    # 同款件數不超過同時看到的件數。設定檔沒寫時關閉
    visible_count_gate: bool = False
    covisible_frames: int = 15           # 同時看到幾件要連續成立這麼多幀才算數
    covisible_overlap: float = 0.5       # 兩個框重疊超過較小框的這個比例，算同一件被拆成兩個框
    # 補送時「同時看到幾件」只算可信的框——已放好
    # （不是拿在手上）、標籤是自己認出來的（不是放棄後吸收來的）、最後一次碰手之後外觀確認過。
    # 設定檔沒寫時全部都算
    count_release_trusted: bool = False
    # 已放好的商品出框後等這麼多幀才送
    # 取出提示，期間又放回籃內（或同款都看得到）就不提示。0＝立刻提示
    removal_left_delay_frames: int = 0
    # 「消失的商品在原位置又出現」還要外觀像。新軌跡還沒取樣時最多等這麼多幀
    reappear_check_appearance: bool = False
    reappear_wait_frames: int = 15
    # 手動加入的商品放好後外觀劇變也當同一件。False＝照一般流程當成 ID 交換重新辨識，
    # 翻面重加改由同款件數判斷擋。設定檔沒寫時維持 True
    manual_keep_on_change: bool = True
    # 出框取出提示送出前多看幾個條件，預設都不開：
    # 判斷「同款都看得到」時，這一幀已經有標籤的也算（不等連續幀數累積）
    left_check_now_visible: bool = False
    # 籃內有剛出現、還在投票的新軌跡時，先等它投完再判斷，最多這麼多幀。0＝不等
    left_wait_voting_frames: int = 0
    # 「在籃外消失就提示」也處理接手來的商品（軌跡被重設、只接手了購物車裡那件）
    vanish_outside_inherited: bool = False
    # 下面兩項只管「碰手後消失」這條，不影響掛回待認領那條。設定檔沒寫時關閉。
    # 消失那件最後的框，被籃內看得到的其他商品的框蓋住到這個比例以上，當成被擋住、不提示。0＝關閉
    vanish_occluded_cover: float = 0.0
    # 這次伸手後籃內看得到的件數有變少（扣掉已送的取出提示）才提示
    vanish_need_drop: bool = False
    # 誤跳的取出提示可能掛很久才收回：換位置時軌跡互換，牛奶的框掛著豆漿的標籤，
    # 重新辨識一直認出是牛奶，提示卻要等新軌跡投完票才收回。
    # 取出提示開著時，每隔這麼多幀把籃內已放好的框各重新辨識一次；這款的件數連續
    # removal_recheck_hits 次都不少於購物車就收回。0＝關閉
    removal_recheck_frames: int = 0
    removal_recheck_hits: int = 2
    # 手動加入的商品換了編號後常常又認不出來，會再跳一次無法辨識提示。
    # 認不出來、最像的那款在這麼多幀內手動加入過，就當成那一件、不提示。
    # 代價：期間真的放第二件同款會漏加。0＝關閉
    manual_recent_absorb_frames: int = 0
    # 外觀很像的兩款（例如兩種口味的牛奶糖）換了編號後，最像的可能變成另一款。這裡列在同一組的商品互相認錯，剛手動加入其中一款，最像的是另一款也當成那一件。
    # 代價：期間真的放同組的另一款、又認不出來，會漏加。空＝關閉（只比同一款）
    manual_recent_groups: Tuple[Tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class Config:
    paths: Paths
    backbone: Backbone
    embed_head_version: str
    preprocess: Preprocess
    retrieval: Retrieval
    evaluate: Evaluate
    detect: Detect
    # 籃框／籃底 ROI（tools/calibrate_roi.py 寫入）。沒校正時 calibrated=False，
    # 系統照舊執行，只是放置確認不能啟用
    basket_roi: BasketROI = BasketROI(None, None, None, None, None, 15)
    placement: Placement = Placement()
    camera: Camera = Camera()
    source_path: Optional[Path] = None
    # 米漿、豆漿的顏色輔助判斷。舊設定檔沒有這一節，關閉
    pair_color: PairColor = PairColor()

    # ── 載入 ────────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Config":
        import yaml

        if path is None:
            # RECOG_CONFIG：整份換掉，給參數掃描用。路徑欄位都是相對於 cwd，
            # 不是相對於設定檔，所以複本放哪裡都可以。用了哪一份會寫進 manifest
            path = os.environ.get("RECOG_CONFIG") or DEFAULT_CONFIG_PATH
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"找不到設定檔: {path}")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise ConfigError(f"設定檔不是一個 mapping: {path}")
        return cls.from_dict(raw, source_path=path)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any],
                  source_path: Optional[Path] = None) -> "Config":
        p = _require(raw, "paths", "設定檔根")
        b = _require(raw, "backbone", "設定檔根")
        pre = _require(raw, "preprocess", "設定檔根")
        ret = _require(raw, "retrieval", "設定檔根")
        ev = _require(raw, "evaluate", "設定檔根")
        det = raw.get("detect", {}) or {}
        head = raw.get("embed_head", {}) or {}

        paths = Paths(
            gallery_root=Path(_env_str("RECOG_GALLERY_ROOT",
                                       str(_require(p, "gallery_root", "paths")))),
            cart_data_root=Path(_env_str("RECOG_CART_DATA_ROOT",
                                         str(_require(p, "cart_data_root", "paths")))),
            features=Path(_env_str("RECOG_FEATURES",
                                   str(_require(p, "features", "paths")))),
            eval_output_root=Path(_env_str("RECOG_EVAL_OUT",
                                           str(_require(p, "eval_output_root", "paths")))),
        )

        backbone = Backbone(
            name=_choice(_env_str("RECOG_BACKBONE", str(_require(b, "name", "backbone"))),
                         BACKBONES, "backbone.name"),
            size=_choice(_env_str("RECOG_BACKBONE_SIZE", str(_require(b, "size", "backbone"))),
                         BACKBONE_SIZES, "backbone.size"),
            onnx=Path(_env_str("RECOG_ONNX", str(_require(b, "onnx", "backbone")))),
            input_size=int(b.get("input_size", 224)),
        )

        pad_color = tuple(int(v) for v in pre.get("pad_color", (255, 255, 255)))
        if len(pad_color) != 3 or not all(0 <= v <= 255 for v in pad_color):
            raise ConfigError(f"preprocess.pad_color 必須是三個 0–255 的整數，收到 {pad_color}")
        build_tta = tuple(str(v) for v in (pre.get("build_tta") or ()))
        for kind in build_tta:
            _choice(kind, TTA_KINDS, "preprocess.build_tta")

        preprocess = Preprocess(
            pad_to_square=_env_bool("RECOG_PAD", bool(_require(pre, "pad_to_square", "preprocess"))),
            pad_color=pad_color,  # type: ignore[arg-type]
            alpha_background=_choice(
                _env_str("RECOG_ALPHA_BG", str(pre.get("alpha_background", "black"))),
                ALPHA_MODES, "preprocess.alpha_background"),
            clahe=_env_bool("RECOG_CLAHE", bool(_require(pre, "clahe", "preprocess"))),
            clahe_clip_limit=float(pre.get("clahe_clip_limit", 2.0)),
            clahe_tile_grid=int(pre.get("clahe_tile_grid", 8)),
            patch_mean=bool(pre.get("patch_mean", False)),
            query_tta=_env_bool("RECOG_QUERY_TTA", bool(pre.get("query_tta", False))),
            build_tta=build_tta,
        )

        retrieval = Retrieval(
            top_k=_env_int("RECOG_TOP_K", int(_require(ret, "top_k", "retrieval"))),
            aggregate=_choice(str(ret.get("aggregate", "max")), AGGREGATES, "retrieval.aggregate"),
            threshold=_env_float("RECOG_THRESHOLD", float(_require(ret, "threshold", "retrieval"))),
            margin=_env_float("RECOG_MARGIN", float(_require(ret, "margin", "retrieval"))),
        )
        if retrieval.top_k < 1:
            raise ConfigError(f"retrieval.top_k 必須 ≥ 1，收到 {retrieval.top_k}")

        recall_at = tuple(int(v) for v in (ev.get("recall_at") or (1, 5)))
        if any(k < 1 for k in recall_at):
            raise ConfigError(f"evaluate.recall_at 必須全部 ≥ 1，收到 {recall_at}")
        evaluate = Evaluate(
            recall_at=recall_at,
            map_at=int(ev.get("map_at", 20)),
            negative_dirname=str(ev.get("negative_dirname", "_negative")),
            batch_size=_env_int("RECOG_BATCH", int(ev.get("batch_size", 32))),
        )

        detect = Detect(
            yolo_weights=_env_str("RECOG_YOLO", str(det.get("yolo_weights", "best.pt"))),
            min_crop_px=int(det.get("min_crop_px", 96)),
            edge_margin_px=int(det.get("edge_margin_px", 8)),
            edge_sides=_edge_sides(det.get("edge_sides", ["left", "right", "top", "bottom"])),
            min_det_confidence=_env_float("RECOG_MIN_CONF",
                                          float(det.get("min_det_confidence", 0.50))),
            min_sharpness=float(det.get("min_sharpness", 0.0)),
            crop_padding=float(det.get("crop_padding", 0.08)),
            class_split=_env_bool("RECOG_CLASS_SPLIT", bool(det.get("class_split", False))),
        )

        try:
            basket_roi = BasketROI.from_dict(raw.get("basket_roi"))
        except ROIError as e:
            raise ConfigError(f"basket_roi：{e}") from e

        pl = raw.get("placement") or {}
        if not isinstance(pl, dict):
            raise ConfigError(f"placement 必須是 mapping，收到 {pl!r}")
        d = Placement()
        placement = Placement(
            enabled=_env_bool("RECOG_PLACEMENT", bool(pl.get("enabled", d.enabled))),
            rim_inside_min=float(pl.get("rim_inside_min", d.rim_inside_min)),
            contact_dilate_frac=float(pl.get("contact_dilate_frac", d.contact_dilate_frac)),
            contact_min=float(pl.get("contact_min", d.contact_min)),
            release_frames=int(pl.get("release_frames", d.release_frames)),
            still_frac=float(pl.get("still_frac", d.still_frac)),
            floor_inside_min=float(pl.get("floor_inside_min", d.floor_inside_min)),
            occlusion_max=float(pl.get("occlusion_max", d.occlusion_max)),
            removal_contact_frames=int(pl.get("removal_contact_frames", d.removal_contact_frames)),
            removal_grace_frames=int(pl.get("removal_grace_frames", d.removal_grace_frames)),
            removal_reappear_iou=float(pl.get("removal_reappear_iou", d.removal_reappear_iou)),
            placed_leave_contact_frames=int(pl.get("placed_leave_contact_frames",
                                                   d.placed_leave_contact_frames)),
            vanish_outside_prompt=bool(pl.get("vanish_outside_prompt", d.vanish_outside_prompt)),
            vanish_outside_rim_max=float(pl.get("vanish_outside_rim_max", d.vanish_outside_rim_max)),
            vanish_outside_extra_frames=int(pl.get("vanish_outside_extra_frames",
                                                   d.vanish_outside_extra_frames)),
            vanish_hand_frames=int(pl.get("vanish_hand_frames", d.vanish_hand_frames)),
            orphan_prompt=bool(pl.get("orphan_prompt", d.orphan_prompt)),
            orphan_need_drop=bool(pl.get("orphan_need_drop", d.orphan_need_drop)),
            visible_count_gate=_env_bool("RECOG_VISIBLE_COUNT",
                                         bool(pl.get("visible_count_gate", d.visible_count_gate))),
            covisible_frames=int(pl.get("covisible_frames", d.covisible_frames)),
            covisible_overlap=float(pl.get("covisible_overlap", d.covisible_overlap)),
            count_release_trusted=bool(pl.get("count_release_trusted", d.count_release_trusted)),
            removal_left_delay_frames=int(pl.get("removal_left_delay_frames",
                                                 d.removal_left_delay_frames)),
            reappear_check_appearance=bool(pl.get("reappear_check_appearance",
                                                  d.reappear_check_appearance)),
            reappear_wait_frames=int(pl.get("reappear_wait_frames", d.reappear_wait_frames)),
            manual_keep_on_change=bool(pl.get("manual_keep_on_change", d.manual_keep_on_change)),
            left_check_now_visible=bool(pl.get("left_check_now_visible", d.left_check_now_visible)),
            left_wait_voting_frames=int(pl.get("left_wait_voting_frames", d.left_wait_voting_frames)),
            vanish_outside_inherited=bool(pl.get("vanish_outside_inherited", d.vanish_outside_inherited)),
            vanish_occluded_cover=float(pl.get("vanish_occluded_cover", d.vanish_occluded_cover)),
            removal_recheck_frames=int(pl.get("removal_recheck_frames", d.removal_recheck_frames)),
            removal_recheck_hits=int(pl.get("removal_recheck_hits", d.removal_recheck_hits)),
            manual_recent_absorb_frames=int(pl.get("manual_recent_absorb_frames",
                                                   d.manual_recent_absorb_frames)),
            manual_recent_groups=tuple(tuple(str(x) for x in g)
                                       for g in (pl.get("manual_recent_groups") or ())),
            vanish_need_drop=bool(pl.get("vanish_need_drop", d.vanish_need_drop)),
        )
        for name in ("vanish_occluded_cover", "vanish_outside_rim_max", "covisible_overlap", "removal_reappear_iou", "rim_inside_min", "contact_dilate_frac", "contact_min", "still_frac",
                     "floor_inside_min", "occlusion_max"):
            v = getattr(placement, name)
            if not 0.0 <= v <= 1.0:
                raise ConfigError(f"placement.{name} 必須在 0–1 之間，收到 {v}")
        if placement.removal_grace_frames < 1:
            raise ConfigError(f"placement.removal_grace_frames 必須 ≥ 1，收到 {placement.removal_grace_frames}")
        if placement.removal_contact_frames < 1:
            raise ConfigError(f"placement.removal_contact_frames 必須 ≥ 1，收到 {placement.removal_contact_frames}")
        if placement.placed_leave_contact_frames < 0:
            raise ConfigError("placement.placed_leave_contact_frames 必須 ≥ 0（0＝關閉），"
                              f"收到 {placement.placed_leave_contact_frames}")
        if placement.removal_left_delay_frames < 0:
            raise ConfigError("placement.removal_left_delay_frames 必須 ≥ 0（0＝立刻提示），"
                              f"收到 {placement.removal_left_delay_frames}")
        if placement.vanish_outside_extra_frames < 0:
            raise ConfigError("placement.vanish_outside_extra_frames 必須 ≥ 0，"
                              f"收到 {placement.vanish_outside_extra_frames}")
        if placement.vanish_hand_frames < 0:
            raise ConfigError("placement.vanish_hand_frames 必須 ≥ 0（0＝關閉），"
                              f"收到 {placement.vanish_hand_frames}")
        if placement.release_frames < 1:
            raise ConfigError(f"placement.release_frames 必須 ≥ 1，收到 {placement.release_frames}")

        cam = raw.get("camera") or {}
        if not isinstance(cam, dict):
            raise ConfigError(f"camera 必須是 mapping，收到 {cam!r}")
        dc = Camera()
        camera = Camera(
            width=int(cam.get("width", dc.width)),
            height=int(cam.get("height", dc.height)),
            fps=int(cam.get("fps", dc.fps)),
        )
        for name in ("width", "height", "fps"):
            if getattr(camera, name) < 1:
                raise ConfigError(f"camera.{name} 必須 ≥ 1，收到 {getattr(camera, name)}")

        pc = raw.get("pair_color") or {}
        dpc = PairColor()
        pair_color = PairColor(
            enabled=_env_bool("RECOG_PAIR_COLOR", bool(pc.get("enabled", dpc.enabled))),
            warm=str(pc.get("warm", dpc.warm)),
            cool=str(pc.get("cool", dpc.cool)),
            hue_range=tuple(int(v) for v in pc.get("hue_range", dpc.hue_range)),
            sat_min=int(pc.get("sat_min", dpc.sat_min)),
            val_min=int(pc.get("val_min", dpc.val_min)),
            warm_min=float(pc.get("warm_min", dpc.warm_min)),
            cool_max=float(pc.get("cool_max", dpc.cool_max)),
            min_pixels=int(pc.get("min_pixels", dpc.min_pixels)),
        )
        if not 0.0 <= pair_color.cool_max < pair_color.warm_min <= 1.0:
            raise ConfigError("pair_color 必須 0 ≤ cool_max < warm_min ≤ 1，收到 "
                              f"{pair_color.cool_max}／{pair_color.warm_min}")
        if len(pair_color.hue_range) != 2 or not 0 <= pair_color.hue_range[0] <= pair_color.hue_range[1] <= 179:
            raise ConfigError(f"pair_color.hue_range 必須是 [低, 高]、0–179，收到 {pair_color.hue_range}")

        return cls(
            paths=paths,
            backbone=backbone,
            embed_head_version=str(head.get("version", "none")),
            preprocess=preprocess,
            retrieval=retrieval,
            evaluate=evaluate,
            detect=detect,
            basket_roi=basket_roi,
            placement=placement,
            camera=camera,
            source_path=Path(source_path) if source_path else None,
            pair_color=pair_color,
        )

    # ── 指紋 ────────────────────────────────────────────────────────────────

    def fingerprint(self) -> Dict[str, Any]:
        """建庫與查詢必須一致的那些設定。

        只放「會改變向量數值」的項目。top_k 與門檻不在裡面——那些是檢索時的
        決策參數，換了不需要重建特徵庫。
        """
        return {
            "backbone": self.backbone.name,
            "backbone_size": self.backbone.size,
            "onnx_name": Path(self.backbone.onnx).name,
            "input_size": self.backbone.input_size,
            "embed_head": self.embed_head_version,
            "preprocess": {
                "pad_to_square": self.preprocess.pad_to_square,
                "pad_color": list(self.preprocess.pad_color),
                "alpha_background": self.preprocess.alpha_background,
                "clahe": self.preprocess.clahe,
                "clahe_clip_limit": self.preprocess.clahe_clip_limit,
                "clahe_tile_grid": self.preprocess.clahe_tile_grid,
                "patch_mean": self.preprocess.patch_mean,
            },
        }

    def fingerprint_diff(self, other: Dict[str, Any]) -> List[str]:
        """回傳不一致的欄位路徑；空 list 代表相容。"""
        return _diff(self.fingerprint(), other or {}, prefix="")

    def with_preprocess(self, **kwargs: Any) -> "Config":
        """給實驗腳本用：換掉幾個前處理設定，其餘不動。"""
        return replace(self, preprocess=replace(self.preprocess, **kwargs))

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return _stringify_paths(d)


def _diff(want: Dict[str, Any], got: Dict[str, Any], prefix: str) -> List[str]:
    out: List[str] = []
    for key in sorted(set(want) | set(got)):
        path = f"{prefix}{key}"
        a, b = want.get(key, "<缺>"), got.get(key, "<缺>")
        if isinstance(a, dict) and isinstance(b, dict):
            out.extend(_diff(a, b, prefix=f"{path}."))
        elif _normalise(a) != _normalise(b):
            out.append(f"{path}: 目前={a!r} 特徵庫={b!r}")
    return out


def _normalise(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_normalise(v) for v in value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _stringify_paths(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _stringify_paths(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_stringify_paths(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj
