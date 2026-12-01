"""Central configuration for the follow pipeline.

Every value is overridable by environment variable so the same image can be
retuned on the cart without a rebuild. Read once into a frozen Config; modules
take a Config instance rather than importing globals, which keeps tests free to
construct their own.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Optional


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def _env_opt_float(name: str) -> Optional[float]:
    """沒設定或空字串是 None（功能關閉）。"""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    return _env_float(name, 0.0)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    text = raw.strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (1/0/true/false), got {raw!r}")


@dataclass(frozen=True)
class Config:
    # --- ReID ---------------------------------------------------------------
    # 0.75 / 0.80 were checked against D435 recordings from the car.
    reid_verify_th: float = field(default_factory=lambda: _env_float("REID_VERIFY_TH", 0.75))
    reid_reacquire_th: float = field(default_factory=lambda: _env_float("REID_REACQUIRE_TH", 0.80))
    gallery_max_samples: int = field(default_factory=lambda: _env_int("GALLERY_MAX_SAMPLES", 20))
    # 實驗性。"fifo" 是既有行為：單一 deque，自動補入的樣本會擠掉綁定時的樣本。
    # "anchored" 把 gallery 分成錨點區與短期區，見 follow/reid.py 的 AnchoredScorer。
    # 預設 "fifo"，行為與加入這個設定之前逐位元相同。
    gallery_mode: str = field(
        default_factory=lambda: os.environ.get("GALLERY_MODE", "fifo").strip().lower() or "fifo"
    )
    # 只有 gallery_mode == "anchored" 時才有作用。
    anchor_max_samples: int = field(default_factory=lambda: _env_int("ANCHOR_MAX_SAMPLES", 20))
    rolling_max_samples: int = field(default_factory=lambda: _env_int("ROLLING_MAX_SAMPLES", 10))

    # --- Timing -------------------------------------------------------------
    verify_interval_s: float = field(default_factory=lambda: _env_float("VERIFY_INTERVAL_S", 1.5))
    # 規則 Q：輪到 verify 時，若目標的 crop 截斷或朝向判不出來，就延後比對而不是
    # 拿這種畫面決定要不要放掉目標。
    # 關掉時行為與加入這個閘之前逐位元相同。
    verify_quality_gate: bool = field(
        default_factory=lambda: _env_bool("VERIFY_QUALITY_GATE", True)
    )
    # 從第一次延後起算能撐多久；超過就視為核對失敗。2.0 是暫定值。
    verify_quality_max_defer_s: float = field(
        default_factory=lambda: _env_float("VERIFY_QUALITY_MAX_DEFER_S", 2.0)
    )
    # 延後核對逾時那一幀怎麼處理（提案，預設關閉）。
    # "lost"（預設）：照舊以 VERIFY_DEFERRED_TIMEOUT 進 LOST，行為與加入這個設定之前逐位元相同。
    # "strict_score"：逾時那一幀用與 reacquire 相同的條件就地核對一次（同一個計分函式、
    # reid_reacquire_th、目標必須是所有非可疑候選裡分數最高的）；通過就留在原狀態並重設
    # 核對計時，不把這張裁切收進 gallery；未通過或算不出分數就照舊進 LOST。延後窗不變。
    verify_defer_timeout_action: str = field(
        default_factory=lambda: os.environ.get("VERIFY_DEFER_TIMEOUT_ACTION", "lost").strip().lower()
        or "lost"
    )
    lost_timeout_s: float = field(default_factory=lambda: _env_float("LOST_TIMEOUT_S", 10.0))
    # 尋回歧義拒絕（預設關閉；關閉時行為與加入之前逐位元相同）。尋回時 ≥2 個非可疑候選同時
    # 過 reid_reacquire_th、且第一名減第二名 < margin，就這一幀不尋回、維持 LOST；連續模糊
    # ≥ hold_s 就轉 IDLE（清掉舊目標，等重新舉手）。身分正確優先於跟隨連續。
    reacquire_ambiguity: bool = field(default_factory=lambda: _env_bool("REACQUIRE_AMBIGUITY", False))
    reacquire_ambiguity_margin: float = field(
        default_factory=lambda: _env_float("REACQUIRE_AMBIGUITY_MARGIN", 0.05))
    reacquire_ambiguity_hold_s: float = field(
        default_factory=lambda: _env_float("REACQUIRE_AMBIGUITY_HOLD_S", 2.0))
    # 遇障礙尋人（follow/search.py，預設關閉；關閉時行為與加入之前逐位元相同）。
    # 護欄（/cmd_vel_guard/status）回報前進被擋 ≥ search_block_s 算一次障礙事件；事件期間或結束後
    # search_timeout_s 內進 LOST 就改為尋人模式：保留綁定與 gallery、不在 lost_timeout_s 後回 IDLE，
    # 目標看不到時分段原地轉向找人；找回一律套用 a–d 條件（門檻、次佳差距、距離與深度、連續幀數）。
    # 只在 runner --ros2 且收得到護欄狀態時才會動作；狀態超過 search_status_max_age_s 沒更新視為未知。
    follow_search: bool = field(default_factory=lambda: _env_bool("FOLLOW_SEARCH", False))
    search_block_s: float = field(default_factory=lambda: _env_float("SEARCH_BLOCK_S", 2.0))
    search_timeout_s: float = field(default_factory=lambda: _env_float("SEARCH_TIMEOUT_S", 60.0))
    search_step_deg: float = field(default_factory=lambda: _env_float("SEARCH_STEP_DEG", 30.0))
    search_omega: float = field(default_factory=lambda: _env_float("SEARCH_OMEGA", 0.4))
    search_dwell_s: float = field(default_factory=lambda: _env_float("SEARCH_DWELL_S", 0.8))
    search_max_deg: float = field(default_factory=lambda: _env_float("SEARCH_MAX_DEG", 360.0))
    search_status_max_age_s: float = field(default_factory=lambda: _env_float("SEARCH_STATUS_MAX_AGE_S", 1.0))
    # 護欄 slow 但實際前進上限（scale × max_linear_ms）低於這個值也算前進被擋
    search_slow_block_mps: float = field(default_factory=lambda: _env_float("SEARCH_SLOW_BLOCK_MPS", 0.02))
    search_odom_max_age_s: float = field(default_factory=lambda: _env_float("SEARCH_ODOM_MAX_AGE_S", 0.5))
    # 轉向中里程計角度這麼久沒有前進：當成這個方向轉不動（被卡住或里程計不動）
    search_stall_s: float = field(default_factory=lambda: _env_float("SEARCH_STALL_S", 2.0))
    search_reacq_min_m: float = field(default_factory=lambda: _env_float("SEARCH_REACQ_MIN_M", 0.6))
    search_reacq_max_m: float = field(default_factory=lambda: _env_float("SEARCH_REACQ_MAX_M", 4.0))
    search_reacq_frames: int = field(default_factory=lambda: _env_int("SEARCH_REACQ_FRAMES", 3))
    # 近距離截斷不判跟丟（預設關閉）：目標 < close_trunc_dist_m、bbox 碰畫面上緣而延後核對時，
    # 同一個 track 連續、物理檢查通過，延後逾時不轉 LOST；截斷解除後立刻照常核對。
    close_trunc_tolerant: bool = field(default_factory=lambda: _env_bool("CLOSE_TRUNC_TOLERANT", False))
    close_trunc_dist_m: float = field(default_factory=lambda: _env_float("CLOSE_TRUNC_DIST_M", 1.2))
    # 選配（預設不設定＝不啟用）：LOST 時原 track 從遺失前到現在連續可見，原 track 可用這個較低門檻找回；
    # 仍須是最高分、通過次佳差距（reacquire_ambiguity_margin）與物理一致性檢查。
    reacq_same_track_thresh: Optional[float] = field(
        default_factory=lambda: _env_opt_float("REACQ_SAME_TRACK_THRESH"))
    watchdog_ms: float = field(default_factory=lambda: _env_float("WATCHDOG_MS", 300.0))

    # --- Distance keeping ---------------------------------------------------
    target_dist_m: float = field(default_factory=lambda: _env_float("TARGET_DIST_M", 1.5))
    wait_enter_dist_m: float = field(default_factory=lambda: _env_float("WAIT_ENTER_DIST_M", 0.8))
    # Strictly greater than wait_enter_dist_m: hysteresis, see state_machine.
    wait_exit_dist_m: float = field(default_factory=lambda: _env_float("WAIT_EXIT_DIST_M", 1.0))

    # --- Binding gesture ----------------------------------------------------
    # "r3"：手腕高過鼻子（鼻子信心不足時用眼睛）且同一隻手的手肘高過同側肩膀，
    #       連續成立 bind_hold_s 秒（依據見 docs/g06_findings.md）。
    # "r0"：舊規則，同側手腕高過肩膀連續 bind_frames 幀；保留給舊紀錄重現用。
    bind_rule: str = field(
        default_factory=lambda: os.environ.get("BIND_RULE", "r3").strip().lower() or "r3"
    )
    bind_hold_s: float = field(default_factory=lambda: _env_float("BIND_HOLD_S", 1.0))
    # r0 專用
    bind_frames: int = field(default_factory=lambda: _env_int("BIND_FRAMES", 8))
    # 兩種規則共用的關鍵點信心門檻
    bind_keypoint_conf: float = field(default_factory=lambda: _env_float("BIND_KEYPOINT_CONF", 0.5))

    # --- 綁定後建檔期 ENROLLING---------------------------------------
    # 綁定後車不動，顧客原地慢轉一圈；期間不做 verify／reacquire、不讀手勢，
    # 每 enroll_sample_interval_s 取一張（品質判定同規則 Q）。收齊正面與背面、
    # 而且至少 enroll_min_s 秒才進 FOLLOWING；到 enroll_max_s 收不齊也進 FOLLOWING。
    # 目標消失超過 enroll_max_gap_s、別人的 bbox 和目標 IoU > enroll_abort_iou、
    # 或 guard 判定可疑，就放棄、清空 gallery、回 IDLE。關掉時與加入之前逐位元相同。
    enroll_phase: bool = field(default_factory=lambda: _env_bool("ENROLL_PHASE", True))
    enroll_sample_interval_s: float = field(
        default_factory=lambda: _env_float("ENROLL_SAMPLE_INTERVAL_S", 0.5)
    )
    enroll_min_s: float = field(default_factory=lambda: _env_float("ENROLL_MIN_S", 6.0))
    enroll_max_s: float = field(default_factory=lambda: _env_float("ENROLL_MAX_S", 12.0))
    enroll_min_front: int = field(default_factory=lambda: _env_int("ENROLL_MIN_FRONT", 2))
    enroll_min_back: int = field(default_factory=lambda: _env_int("ENROLL_MIN_BACK", 2))
    enroll_max_gap_s: float = field(default_factory=lambda: _env_float("ENROLL_MAX_GAP_S", 0.5))
    enroll_abort_iou: float = field(default_factory=lambda: _env_float("ENROLL_ABORT_IOU", 0.05))

    # --- Physical consistency guard ----------------------------------------
    max_human_speed_ms: float = field(default_factory=lambda: _env_float("MAX_HUMAN_SPEED_MS", 4.0))
    # Lateral jump budget, in fractions of frame width per second.
    max_lateral_frac_per_s: float = field(
        default_factory=lambda: _env_float("MAX_LATERAL_FRAC_PER_S", 1.5)
    )
    # Bbox area may legitimately change fast when someone turns; keep loose.
    max_area_ratio_per_s: float = field(
        default_factory=lambda: _env_float("MAX_AREA_RATIO_PER_S", 6.0)
    )

    # --- Control ------------------------------------------------------------
    # 0.22 是車體上限往下留的餘裕：TurtleBot3 Waffle Pi 規格的最高直線速度是
    # 0.26 m/s（ROBOTIS e-Manual），留約 15%。在此之前的 0.6 超過硬體上限
    # 2.3 倍，重播時線速度有 39% 的幀貼在上限上（docs/b0_findings.md 第 9 節）。
    max_linear_ms: float = field(default_factory=lambda: _env_float("MAX_LINEAR_MS", 0.22))
    # 1.2 已經低於 Waffle Pi 規格的 1.82 rad/s，不動。
    max_angular_rads: float = field(default_factory=lambda: _env_float("MAX_ANGULAR_RADS", 1.2))
    max_linear_accel_ms2: float = field(default_factory=lambda: _env_float("MAX_LINEAR_ACCEL_MS2", 0.8))
    max_angular_accel_rads2: float = field(
        default_factory=lambda: _env_float("MAX_ANGULAR_ACCEL_RADS2", 2.5)
    )
    # "direct"（預設）：線速度看人的距離、角速度看人的方位角。
    # "breadcrumb"：線速度一樣看人的距離；方向朝「第一個離車超過 lookahead_m、
    # 而且在車前方的 breadcrumb」，沒有就朝人。
    control_mode: str = field(
        default_factory=lambda: os.environ.get("CONTROL_MODE", "direct").strip().lower() or "direct"
    )
    lookahead_m: float = field(default_factory=lambda: _env_float("LOOKAHEAD_M", 0.6))
    kp_linear: float = field(default_factory=lambda: _env_float("KP_LINEAR", 0.8))
    kp_angular: float = field(default_factory=lambda: _env_float("KP_ANGULAR", 1.6))
    breadcrumb_max: int = field(default_factory=lambda: _env_int("BREADCRUMB_MAX", 40))
    # Do not lay a new crumb unless the target moved at least this far.
    breadcrumb_min_spacing_m: float = field(
        default_factory=lambda: _env_float("BREADCRUMB_MIN_SPACING_M", 0.25)
    )
    # Waypoints closer than this are considered reached and dropped.
    waypoint_reached_m: float = field(default_factory=lambda: _env_float("WAYPOINT_REACHED_M", 0.35))
    # breadcrumb 上實車前的補強（預設關閉，只在 control_mode ==
    # "breadcrumb" 時有作用）。關掉時行為與加入之前逐位元相同。開啟時：
    #   - 只在身分已確認的幀放 crumb：FOLLOWING／WAITING、目標看得到且有距離、不在 verify 延後中
    #   - 里程計超過 breadcrumb_odom_max_age_s 沒更新（或從未收到）：不放 crumb、線速度歸零
    #   - 里程計位姿兩拍之間跳動超過門檻（例如 bringup 重啟、odom 歸零）：清空 crumb、這拍線速度歸零
    #   - LOST 時保留已確認的 crumb（不再新增），找回後沿用；回到 IDLE／ENROLLING 時清空
    breadcrumb_strict: bool = field(default_factory=lambda: _env_bool("BREADCRUMB_STRICT", False))
    # 紀錄邊跑邊落盤（follow/persist.py，預設關閉）；只影響怎麼寫檔，最後的 per_frame.csv 內容相同。
    persist_logs: bool = field(default_factory=lambda: _env_bool("PERSIST_LOGS", False))
    # web link：給網頁與 tools/follow_ctl.py 的狀態／指令服務（follow/web_link.py、docs/web_link.md；
    # 預設關閉：關閉時不 import、不開執行緒、不開埠）。綁定位址逗號分隔，只綁內部位址，不對區網開放。
    follow_web_link: bool = field(default_factory=lambda: _env_bool("FOLLOW_WEB_LINK", False))
    follow_web_port: int = field(default_factory=lambda: _env_int("FOLLOW_WEB_PORT", 8765))
    follow_web_bind: str = field(
        default_factory=lambda: os.environ.get("FOLLOW_WEB_BIND", "127.0.0.1").strip() or "127.0.0.1")
    follow_web_token_file: str = field(
        default_factory=lambda: os.environ.get("FOLLOW_WEB_TOKEN_FILE", "~/.config/follow/web_token").strip()
        or "~/.config/follow/web_token")
    # 直線可通行就直接追人（follow/los.py，預設關閉）：只在 control_mode == "breadcrumb" 且有 /scan 時有作用。
    # 關掉時不訂閱 /scan、per_frame.csv 不多欄位，行為與加入之前逐位元相同。
    breadcrumb_los: bool = field(default_factory=lambda: _env_bool("BREADCRUMB_LOS", False))
    los_block_margin_m: float = field(default_factory=lambda: _env_float("LOS_BLOCK_MARGIN_M", 0.3))
    los_half_width_m: float = field(default_factory=lambda: _env_float("LOS_HALF_WIDTH_M", 0.21))
    los_min_points: int = field(default_factory=lambda: _env_int("LOS_MIN_POINTS", 2))
    los_lidar_x_m: float = field(default_factory=lambda: _env_float("LOS_LIDAR_X_M", -0.025))
    los_skip_near_m: float = field(default_factory=lambda: _env_float("LOS_SKIP_NEAR_M", 0.15))
    los_scan_max_age_s: float = field(default_factory=lambda: _env_float("LOS_SCAN_MAX_AGE_S", 0.5))
    los_block_hold_s: float = field(default_factory=lambda: _env_float("LOS_BLOCK_HOLD_S", 0.2))
    los_clear_hold_s: float = field(default_factory=lambda: _env_float("LOS_CLEAR_HOLD_S", 1.0))
    # 門檻由實車紀錄算出：人框碰到畫面邊，左邊從 +20° 起、右邊從 −30° 起（相機在右側 11 cm）
    los_fov_left_deg: float = field(default_factory=lambda: _env_float("LOS_FOV_LEFT_DEG", 18.0))
    los_fov_right_deg: float = field(default_factory=lambda: _env_float("LOS_FOV_RIGHT_DEG", 25.0))
    los_fov_release_deg: float = field(default_factory=lambda: _env_float("LOS_FOV_RELEASE_DEG", 5.0))
    # 直線被擋時視野保護放寬多少度（繞障要先轉開，人才會偏到畫面邊），以及這時只轉向不前進
    los_fov_blocked_extra_deg: float = field(default_factory=lambda: _env_float("LOS_FOV_BLOCKED_EXTRA_DEG", 8.0))
    los_fov_blocked_no_linear: bool = field(default_factory=lambda: _env_bool("LOS_FOV_BLOCKED_NO_LINEAR", True))
    # 混合模式第二版（follow/los.py，預設關閉；關閉時第一版行為完全不變）
    breadcrumb_los_v2: bool = field(default_factory=lambda: _env_bool("BREADCRUMB_LOS_V2", False))
    los_v2_body_half_m: float = field(default_factory=lambda: _env_float("LOS_V2_BODY_HALF_M", 0.16))
    los_v2_safety_m: float = field(default_factory=lambda: _env_float("LOS_V2_SAFETY_M", 0.15))
    los_v2_min_travel_m: float = field(default_factory=lambda: _env_float("LOS_V2_MIN_TRAVEL_M", 0.5))
    los_v2_clear_s: float = field(default_factory=lambda: _env_float("LOS_V2_CLEAR_S", 1.0))
    los_v2_min_crumb_m: float = field(default_factory=lambda: _env_float("LOS_V2_MIN_CRUMB_M", 0.25))
    # 光達接手追蹤（follow/lidar_track.py，預設關閉）：不碰身分門檻，回到畫面仍要通過 reid_reacquire_th
    lidar_handoff: bool = field(default_factory=lambda: _env_bool("LIDAR_HANDOFF", False))
    handoff_max_linear_ms: float = field(default_factory=lambda: _env_float("HANDOFF_MAX_LINEAR_MS", 0.10))
    handoff_max_s: float = field(default_factory=lambda: _env_float("HANDOFF_MAX_S", 8.0))
    handoff_max_travel_m: float = field(default_factory=lambda: _env_float("HANDOFF_MAX_TRAVEL_M", 3.0))
    handoff_second_person_m: float = field(default_factory=lambda: _env_float("HANDOFF_SECOND_PERSON_M", 1.0))
    handoff_edge_deg: float = field(default_factory=lambda: _env_float("HANDOFF_EDGE_DEG", 25.0))
    handoff_min_score: float = field(default_factory=lambda: _env_float("HANDOFF_MIN_SCORE", 0.75))
    handoff_last_seen_max_s: float = field(default_factory=lambda: _env_float("HANDOFF_LAST_SEEN_MAX_S", 1.5))
    # 相機方位 − 光達方位（度）。目前量到 +4.8；相機移回中線後要重量，預設 0
    handoff_bearing_offset_deg: float = field(default_factory=lambda: _env_float("HANDOFF_BEARING_OFFSET_DEG", 0.0))
    handoff_return_deg: float = field(default_factory=lambda: _env_float("HANDOFF_RETURN_DEG", 15.0))
    handoff_return_m: float = field(default_factory=lambda: _env_float("HANDOFF_RETURN_M", 0.8))
    # 考慮相機視野的局部規劃（follow/local_planner.py， 提案，預設關閉）：只在 FOLLOWING 介入，
    # 需要 runner --ros2 才收得到 /scan。關閉時不訂閱 /scan、per_frame.csv 不多欄位，行為與加入之前相同。
    follow_avoid: bool = field(default_factory=lambda: _env_bool("FOLLOW_AVOID", False))
    avoid_scan_max_age_s: float = field(default_factory=lambda: _env_float("AVOID_SCAN_MAX_AGE_S", 0.3))
    avoid_engage_clear_m: float = field(default_factory=lambda: _env_float("AVOID_ENGAGE_CLEAR_M", 1.5))
    avoid_horizon_s: float = field(default_factory=lambda: _env_float("AVOID_HORIZON_S", 1.5))
    avoid_target_mask_m: float = field(default_factory=lambda: _env_float("AVOID_TARGET_MASK_M", 0.35))
    avoid_fov_margin_deg: float = field(default_factory=lambda: _env_float("AVOID_FOV_MARGIN_DEG", 5.0))
    avoid_w_heading: float = field(default_factory=lambda: _env_float("AVOID_W_HEADING", 1.0))
    avoid_w_clear: float = field(default_factory=lambda: _env_float("AVOID_W_CLEAR", 1.5))
    avoid_w_speed: float = field(default_factory=lambda: _env_float("AVOID_W_SPEED", 0.3))
    avoid_w_dev: float = field(default_factory=lambda: _env_float("AVOID_W_DEV", 0.3))
    avoid_w_switch: float = field(default_factory=lambda: _env_float("AVOID_W_SWITCH", 0.3))
    # 介入時線速度上限比例（1.0 = 不另外限制）與可行條件餘裕（0 = 剛好不被護欄減速就算可行）
    avoid_v_cap_ratio: float = field(default_factory=lambda: _env_float("AVOID_V_CAP_RATIO", 1.0))
    avoid_clear_margin_m: float = field(default_factory=lambda: _env_float("AVOID_CLEAR_MARGIN_M", 0.0))
    # 規劃器算路徑淨空用的車體外圈，對應 deploy_guard.sh 的 --swept-margin-m／--side-margin-m（部署值 0.15）
    avoid_path_margin_m: float = field(default_factory=lambda: _env_float("AVOID_PATH_MARGIN_M", 0.15))
    # 避障時左右搖擺的對策：避障承諾（AVOID_COMMIT＝要求弧線連續幾拍淨空才退出，0 = 關閉）與承諾上限秒數；
    # 遮擋扇區單點過濾（AVOID_SPECKLE_SECTOR，光達座標 "起:迄" 度，空字串 = 關閉；只影響規劃器，護欄不變）。
    avoid_commit: int = field(default_factory=lambda: _env_int("AVOID_COMMIT", 0))
    avoid_commit_max_s: float = field(default_factory=lambda: _env_float("AVOID_COMMIT_MAX_S", 6.0))
    avoid_speckle_sector: str = field(default_factory=lambda: os.environ.get("AVOID_SPECKLE_SECTOR", "").strip())
    # 第二層：盲繞（follow/blind.py， 提案，預設關閉；需要 FOLLOW_AVOID=1）。視野內沒有可行弧線、放寬視野就有時，
    # 允許短暫看不到人：狀態轉 LOST（保留綁定與 gallery，比照尋人模式），用里程計推估的人位置繞行，之後轉回置中確認。
    follow_avoid_blind: bool = field(default_factory=lambda: _env_bool("FOLLOW_AVOID_BLIND", False))
    avoid_blind_max_s: float = field(default_factory=lambda: _env_float("AVOID_BLIND_MAX_S", 3.0))
    avoid_blind_max_turn_deg: float = field(default_factory=lambda: _env_float("AVOID_BLIND_MAX_TURN_DEG", 60.0))
    avoid_w_trail: float = field(default_factory=lambda: _env_float("AVOID_W_TRAIL", 0.5))
    avoid_trail_s: float = field(default_factory=lambda: _env_float("AVOID_TRAIL_S", 5.0))
    avoid_blind_max_speed_ms: float = field(default_factory=lambda: _env_float("AVOID_BLIND_MAX_SPEED_MS", 1.0))
    avoid_blind_passed_m: float = field(default_factory=lambda: _env_float("AVOID_BLIND_PASSED_M", 1.5))
    avoid_blind_center_deg: float = field(default_factory=lambda: _env_float("AVOID_BLIND_CENTER_DEG", 8.0))
    avoid_blind_dwell_s: float = field(default_factory=lambda: _env_float("AVOID_BLIND_DWELL_S", 1.0))
    avoid_blind_turn_omega: float = field(default_factory=lambda: _env_float("AVOID_BLIND_TURN_OMEGA", 0.6))
    # 盲繞評分：弧線終點朝推估人位置的直線（外圈內）已經通，加這個分數（0 = 不用）
    avoid_blind_w_los: float = field(default_factory=lambda: _env_float("AVOID_BLIND_W_LOS", 1.0))
    # 盲繞推估過時與迴圈的修正，皆預設關閉。
    # AVOID_BLIND_SWEEP：推估速度不可靠（沒有或 < AVOID_BLIND_VEL_MIN_MS）時，轉回置中停留後沒找回，再以推估方位為中心
    # ±AVOID_BLIND_SWEEP_DEG 掃一遍（先往盲繞時車繞的那一側）；盲繞沒找回後尋人的第一個方向用繞行側。
    avoid_blind_sweep: bool = field(default_factory=lambda: _env_bool("AVOID_BLIND_SWEEP", False))
    avoid_blind_sweep_deg: float = field(default_factory=lambda: _env_float("AVOID_BLIND_SWEEP_DEG", 45.0))
    avoid_blind_vel_min_ms: float = field(default_factory=lambda: _env_float("AVOID_BLIND_VEL_MIN_MS", 0.15))
    # AVOID_BLIND_UPDATE：盲繞期間任何一幀看到候選人（本人 track，或尋人分數 ≥ SEARCH_CENTER_MIN_SCORE 的最高分），
    # 就用那一幀的位置更新推估（只影響往哪裡看，找回條件不變）。
    avoid_blind_update: bool = field(default_factory=lambda: _env_bool("AVOID_BLIND_UPDATE", False))
    # AVOID_BLIND_CONTINUE：同一次障礙事件（AVOID_BLIND_EVENT_S 內、還沒越過）找回後規劃器又 no_admissible，
    # 不從頭盲繞：沿原繞行側繼續（只選那一側的弧線），直到越過或 AVOID_BLIND_CONT_MAX_S；要求弧線連續
    # max(1, AVOID_COMMIT) 拍淨空即視為越過、事件結束。
    avoid_blind_continue: bool = field(default_factory=lambda: _env_bool("AVOID_BLIND_CONTINUE", False))
    avoid_blind_event_s: float = field(default_factory=lambda: _env_float("AVOID_BLIND_EVENT_S", 15.0))
    avoid_blind_cont_max_s: float = field(default_factory=lambda: _env_float("AVOID_BLIND_CONT_MAX_S", 6.0))
    # 條件 B 影子模式（follow/tierb.py， 提案，預設關閉）：找回本人「外觀＋位置」只計算、寫進 per_frame 的
    # tierb_* 欄位，不改變任何狀態轉換或控制。條件 A 與所有門檻不變。
    tierb_shadow: bool = field(default_factory=lambda: _env_bool("TIERB_SHADOW", False))
    tierb_window_s: float = field(default_factory=lambda: _env_float("TIERB_WINDOW_S", 5.0))
    tierb_score: float = field(default_factory=lambda: _env_float("TIERB_SCORE", 0.75))
    tierb_r0: float = field(default_factory=lambda: _env_float("TIERB_R0", 0.4))
    tierb_vmax: float = field(default_factory=lambda: _env_float("TIERB_VMAX", 1.0))
    tierb_rmax: float = field(default_factory=lambda: _env_float("TIERB_RMAX", 1.2))
    tierb_frames: int = field(default_factory=lambda: _env_int("TIERB_FRAMES", 5))
    tierb_excl_margin_m: float = field(default_factory=lambda: _env_float("TIERB_EXCL_MARGIN_M", 0.5))
    # 找回與綁定修正（follow/reacq_guard.py；皆預設關閉，
    # 關閉時所有決策與輸出和原本相同）。
    # F1 REACQ_EVIDENCE：一般跟丟的找回（_try_reacquire）除了原本的分數門檻，還要同一個 track 的分數證據
    # （REACQ_EVIDENCE_MODE＝consec：最近 K 次都 ≥ 門檻；mean：最近 K 次平均 ≥ 門檻且最後一次 ≥ 門檻）、
    # 距離有效且在 SEARCH_REACQ_MIN_M–REACQ_MAX_M、與次高候選差距 ≥ reacquire_ambiguity_margin（只有一人視為成立）。
    reacq_evidence: bool = field(default_factory=lambda: _env_bool("REACQ_EVIDENCE", False))
    reacq_evidence_mode: str = field(default_factory=lambda: os.environ.get("REACQ_EVIDENCE_MODE", "consec"))
    reacq_evidence_k: int = field(default_factory=lambda: _env_int("REACQ_EVIDENCE_K", 3))
    reacq_max_m: float = field(default_factory=lambda: _env_float("REACQ_MAX_M", 4.0))
    # F2 CROSS_GUARD：目標在和別人的框水平重疊時消失 → 保護期（不找回、車停），直到畫面上有 ≥ 2 人且互不重疊再加
    # CROSS_GUARD_HOLD_S；之後只准找回離本人等速推估位置最近的人（與次近差 < 0.5 m 就繼續停）。從跟丟算起
    # CROSS_GUARD_MAX_S 之後回到一般 LOST。需要相機外參（方位）與里程計才能算位置。
    cross_guard: bool = field(default_factory=lambda: _env_bool("CROSS_GUARD", False))
    cross_guard_hold_s: float = field(default_factory=lambda: _env_float("CROSS_GUARD_HOLD_S", 1.5))
    cross_guard_max_s: float = field(default_factory=lambda: _env_float("CROSS_GUARD_MAX_S", 5.0))
    # F4 COVISIBLE_EXCLUDE：跟隨中和本人同一幀同時可見、而且不是本人重複框（IoU ≥ 0.7 且深度差 < 0.3 m 才算重複框）的
    # track 記成「已知不是本人」，之後的找回（一般與尋人模式）跳過它們。重新綁定或回到 IDLE 時清空。
    covisible_exclude: bool = field(default_factory=lambda: _env_bool("COVISIBLE_EXCLUDE", False))
    # F4 修補 COVISIBLE_RESET_ON_VERIFY_FAIL（需要 COVISIBLE_EXCLUDE）：週期核對失敗（VERIFY_FAILED）轉 LOST 時，把
    # 「上一次確認身分之後才加入」的 track 從排除名單移除。確認身分＝週期核對通過、延後逾時的就地核對通過、綁定、找回。
    # 用途：跟錯人之後本人走進畫面會被記成「非本人」；核對失敗代表正在跟的可能不是本人，這段期間記下的名單不可信。
    # 其他跟丟原因（看不到、護欄可疑、延後逾時）不動名單。
    covisible_reset_on_verify_fail: bool = field(
        default_factory=lambda: _env_bool("COVISIBLE_RESET_ON_VERIFY_FAIL", False))
    # F2／F4 共用的重複框判斷補充（預設 0＝只看 IoU ≥ 0.7）：DUP_CONTAIN_RATIO > 0 時，小框有這個比例以上落在大框裡
    # 且深度差 < 0.3 m 也算同一人。
    dup_contain_ratio: float = field(default_factory=lambda: _env_float("DUP_CONTAIN_RATIO", 0.0))
    # F3 BIND_TOLERANT：綁定規則 r3 改為最近 BIND_WINDOW_S 內 R2 成立累計 ≥ bind_hold_s，且單次中斷 ≤ BIND_MAX_GAP_S。
    bind_tolerant: bool = field(default_factory=lambda: _env_bool("BIND_TOLERANT", False))
    bind_window_s: float = field(default_factory=lambda: _env_float("BIND_WINDOW_S", 1.5))
    bind_max_gap_s: float = field(default_factory=lambda: _env_float("BIND_MAX_GAP_S", 0.3))
    # 先置中再判斷（SEARCH_CENTER，預設關閉）：尋人原地轉時看到候選人（最高分 ≥ SEARCH_CENTER_MIN_SCORE）先停轉、
    # 轉到相機中央 ±SEARCH_CENTER_DEG 內，停最多 SEARCH_CENTER_DWELL_S 讓找回條件判斷；找回門檻與四條件不變。
    search_center: bool = field(default_factory=lambda: _env_bool("SEARCH_CENTER", False))
    search_center_min_score: float = field(default_factory=lambda: _env_float("SEARCH_CENTER_MIN_SCORE", 0.60))
    search_center_deg: float = field(default_factory=lambda: _env_float("SEARCH_CENTER_DEG", 8.0))
    search_center_dwell_s: float = field(default_factory=lambda: _env_float("SEARCH_CENTER_DWELL_S", 1.5))
    search_center_skip_s: float = field(default_factory=lambda: _env_float("SEARCH_CENTER_SKIP_S", 5.0))
    search_center_lost_s: float = field(default_factory=lambda: _env_float("SEARCH_CENTER_LOST_S", 0.5))
    # 死結解除（follow/unstick.py，預設關閉）：只在 control_mode == "breadcrumb" 有作用
    breadcrumb_unstick: bool = field(default_factory=lambda: _env_bool("BREADCRUMB_UNSTICK", False))
    unstick_v_eps: float = field(default_factory=lambda: _env_float("UNSTICK_V_EPS", 0.02))
    unstick_w_eps: float = field(default_factory=lambda: _env_float("UNSTICK_W_EPS", 0.05))
    unstick_hold_s: float = field(default_factory=lambda: _env_float("UNSTICK_HOLD_S", 1.0))
    unstick_enter_deg: float = field(default_factory=lambda: _env_float("UNSTICK_ENTER_DEG", 15.0))
    unstick_exit_deg: float = field(default_factory=lambda: _env_float("UNSTICK_EXIT_DEG", 8.0))
    unstick_near_margin_m: float = field(default_factory=lambda: _env_float("UNSTICK_NEAR_MARGIN_M", 0.15))
    unstick_crumb_bearing_deg: float = field(default_factory=lambda: _env_float("UNSTICK_CRUMB_BEARING_DEG", 30.0))
    breadcrumb_odom_max_age_s: float = field(
        default_factory=lambda: _env_float("BREADCRUMB_ODOM_MAX_AGE_S", 0.5))
    # 兩拍之間允許的位移／轉角 = 這個值 + 2 × 速度上限 × 間隔
    breadcrumb_odom_jump_m: float = field(
        default_factory=lambda: _env_float("BREADCRUMB_ODOM_JUMP_M", 0.3))
    breadcrumb_odom_jump_rad: float = field(
        default_factory=lambda: _env_float("BREADCRUMB_ODOM_JUMP_RAD", 0.6))
    # ⚠️ 跟丟後沿已確認路徑續行（obstacle_r1 項目 E，；提案，預設關閉）。讓「身分未確認時
    # 車子移動」由 0 變成有上限的非 0，條件見 follow/lost_continue.py。需要 control_mode=breadcrumb
    # 且 breadcrumb_strict，並且只在 runner --ros2 收到新鮮的 /cmd_vel_guard/status 時才會動。
    lost_continue_trail: bool = field(default_factory=lambda: _env_bool("LOST_CONTINUE_TRAIL", False))
    lost_continue_max_linear_ms: float = field(
        default_factory=lambda: _env_float("LOST_CONTINUE_MAX_LINEAR_MS", 0.10))
    lost_continue_max_s: float = field(default_factory=lambda: _env_float("LOST_CONTINUE_MAX_S", 3.0))
    lost_continue_max_m: float = field(default_factory=lambda: _env_float("LOST_CONTINUE_MAX_M", 1.5))
    lost_continue_status_max_age_s: float = field(
        default_factory=lambda: _env_float("LOST_CONTINUE_STATUS_MAX_AGE_S", 0.5))
    # 續行停車後朝人最後的行進方向原地轉（只轉不前進；另一個旗標，預設關閉）
    lost_search_rotate: bool = field(default_factory=lambda: _env_bool("LOST_SEARCH_ROTATE", False))
    lost_search_angular_rads: float = field(
        default_factory=lambda: _env_float("LOST_SEARCH_ANGULAR_RADS", 0.4))
    lost_search_max_s: float = field(default_factory=lambda: _env_float("LOST_SEARCH_MAX_S", 4.0))

    # --- Camera extrinsics（相機相對車體的安裝）----------------------------------
    # 四個都是 0（預設）時走舊路徑：深度 Z 直接當距離、方位角由 bbox 算，輸出和
    # 加入這組參數之前逐位元相同。任何一個不是 0，就把深度 ROI 中心反投影、依仰角
    # 轉成地面座標、再平移到 base_footprint，用那組距離與方位角（follow.geometry.
    # camera_point_to_body）。height 只用來記錄與檢查合理性。
    camera_pitch_deg: float = field(default_factory=lambda: _env_float("CAMERA_PITCH_DEG", 0.0))
    camera_height_m: float = field(default_factory=lambda: _env_float("CAMERA_HEIGHT_M", 0.0))
    camera_forward_m: float = field(default_factory=lambda: _env_float("CAMERA_FORWARD_M", 0.0))
    camera_lateral_m: float = field(default_factory=lambda: _env_float("CAMERA_LATERAL_M", 0.0))
    # 鏡頭水平偏航（度）：從上往下看，鏡頭往左轉（逆時針）為正，REP-103。
    # 機器人座標的方位角 = 相機座標的方位角 + yaw。
    camera_yaw_deg: float = field(default_factory=lambda: _env_float("CAMERA_YAW_DEG", 0.0))

    # --- Camera geometry (for bearing from bbox) ---------------------------
    frame_width: int = field(default_factory=lambda: _env_int("FRAME_WIDTH", 1280))
    frame_height: int = field(default_factory=lambda: _env_int("FRAME_HEIGHT", 720))
    horizontal_fov_deg: float = field(default_factory=lambda: _env_float("HORIZONTAL_FOV_DEG", 69.4))

    # --- Depth sampling (RealSense) ----------------------------------------
    # Side of the square ROI sampled around the body anchor, in pixels. Wide
    # enough to survive a few dropped pixels, narrow enough to stay on the torso.
    depth_roi_size_px: int = field(
        default_factory=lambda: _env_int("REALSENSE_DEPTH_ROI_SIZE", 40)
    )
    # Both hips must clear this before the hip anchor is trusted; otherwise the
    # bbox torso fallback is used.
    hip_confidence_th: float = field(
        default_factory=lambda: _env_float("HIP_CONFIDENCE_THRESHOLD", 0.5)
    )
    depth_ema_alpha: float = field(default_factory=lambda: _env_float("DEPTH_EMA_ALPHA", 0.4))
    # Fraction of the ROI that must carry usable depth. Below it the median is
    # backed by too little evidence to publish.
    min_valid_depth_ratio: float = field(
        default_factory=lambda: _env_float("MIN_VALID_DEPTH_RATIO", 0.25)
    )
    # D435 usable range. Readings outside it are sensor artefacts, not people.
    depth_min_valid_m: float = field(default_factory=lambda: _env_float("DEPTH_MIN_VALID_M", 0.2))
    depth_max_valid_m: float = field(default_factory=lambda: _env_float("DEPTH_MAX_VALID_M", 10.0))
    # Spread within the ROI that betrays a patch straddling person and
    # background. Set to 0 or less to disable the check.
    depth_max_stddev_m: float = field(
        default_factory=lambda: _env_float("DEPTH_MAX_STDDEV_M", 0.5)
    )
    # Absence after which the temporal filter restarts rather than blending a
    # fresh reading into a stale one.
    depth_ema_reset_gap_s: float = field(
        default_factory=lambda: _env_float("DEPTH_EMA_RESET_GAP_S", 1.0)
    )
    depth_frame_timeout_ms: int = field(
        default_factory=lambda: _env_int("DEPTH_FRAME_TIMEOUT_MS", 1000)
    )
    realsense_fps: int = field(default_factory=lambda: _env_int("REALSENSE_FPS", 30))

    # --- Diagnostics ---------------------------------------------------------
    # LOG_REID_DEBUG=1（預設關閉）：per_frame 多記這一幀 ReID 實際算過的分數裡最高、次高與次佳差距是否成立
    # （follow.state_machine.REID_DEBUG_FIELDS）。只記錄已經算的分數，不多算；不影響任何決策。
    log_reid_debug: bool = field(default_factory=lambda: _env_bool("LOG_REID_DEBUG", False))
    # OFF by default: existing callers (tests, the demo) see byte-identical
    # stdout unless they opt in. See follow.diagnostics.
    log_level: str = field(
        default_factory=lambda: os.environ.get("LOG_LEVEL", "OFF").strip().upper() or "OFF"
    )
    # JSON Lines path; unset means no file export, only the in-memory buffer.
    diagnostics_export_path: str = field(
        default_factory=lambda: os.environ.get("DIAGNOSTICS_EXPORT_PATH", "").strip()
    )
    diagnostics_buffer_size: int = field(
        default_factory=lambda: _env_int("DIAGNOSTICS_BUFFER_SIZE", 500)
    )

    def __post_init__(self):
        if self.wait_exit_dist_m <= self.wait_enter_dist_m:
            raise ValueError(
                "WAIT_EXIT_DIST_M must exceed WAIT_ENTER_DIST_M or WAITING will chatter"
            )
        if self.reid_reacquire_th < self.reid_verify_th:
            raise ValueError("REID_REACQUIRE_TH should be at least REID_VERIFY_TH")
        if not 0 <= self.follow_web_port <= 65535:
            raise ValueError("FOLLOW_WEB_PORT must be in [0, 65535]")
        if not 0.0 <= self.reacquire_ambiguity_margin <= 1.0 or self.reacquire_ambiguity_hold_s <= 0:
            raise ValueError("REACQUIRE_AMBIGUITY_MARGIN must be in [0, 1], "
                             "REACQUIRE_AMBIGUITY_HOLD_S positive")
        if self.gallery_mode not in ("fifo", "anchored"):
            raise ValueError(
                f"GALLERY_MODE must be one of fifo/anchored, got {self.gallery_mode!r}"
            )
        if self.bind_rule not in ("r3", "r0"):
            raise ValueError(f"BIND_RULE must be one of r3/r0, got {self.bind_rule!r}")
        if self.bind_hold_s <= 0:
            raise ValueError("BIND_HOLD_S must be positive")
        if self.enroll_sample_interval_s <= 0:
            raise ValueError("ENROLL_SAMPLE_INTERVAL_S must be positive")
        if self.enroll_min_s <= 0 or self.enroll_max_s <= 0:
            raise ValueError("ENROLL_MIN_S and ENROLL_MAX_S must be positive")
        if self.enroll_min_s > self.enroll_max_s:
            raise ValueError("ENROLL_MIN_S must not exceed ENROLL_MAX_S")
        if self.enroll_max_gap_s <= 0:
            raise ValueError("ENROLL_MAX_GAP_S must be positive")
        if self.enroll_min_front < 0 or self.enroll_min_back < 0:
            raise ValueError("ENROLL_MIN_FRONT and ENROLL_MIN_BACK must not be negative")
        if not 0.0 <= self.enroll_abort_iou <= 1.0:
            raise ValueError("ENROLL_ABORT_IOU must be in [0, 1]")
        if not -60.0 <= self.camera_pitch_deg <= 60.0:
            raise ValueError("CAMERA_PITCH_DEG must be within [-60, 60] degrees")
        if not -45.0 <= self.camera_yaw_deg <= 45.0:
            raise ValueError("CAMERA_YAW_DEG must be within [-45, 45] degrees")
        if not 0.0 <= self.camera_height_m <= 2.0:
            raise ValueError("CAMERA_HEIGHT_M must be within [0, 2] metres")
        if abs(self.camera_forward_m) > 1.0 or abs(self.camera_lateral_m) > 1.0:
            raise ValueError("CAMERA_FORWARD_M / CAMERA_LATERAL_M must be within ±1 metre")
        if self.control_mode not in ("direct", "breadcrumb"):
            raise ValueError(
                f"CONTROL_MODE must be one of direct/breadcrumb, got {self.control_mode!r}")
        if self.lookahead_m < 0:
            raise ValueError("LOOKAHEAD_M must not be negative")
        if self.breadcrumb_odom_max_age_s <= 0:
            raise ValueError("BREADCRUMB_ODOM_MAX_AGE_S must be positive")
        if (self.los_block_margin_m < 0 or self.los_half_width_m <= 0 or self.los_min_points < 1
                or self.los_scan_max_age_s <= 0 or self.los_block_hold_s < 0 or self.los_clear_hold_s < 0):
            raise ValueError("LOS_* must be positive (LOS_MIN_POINTS >= 1)")
        if not 0.0 < self.handoff_max_linear_ms <= self.max_linear_ms or self.handoff_max_s <= 0 or self.handoff_max_travel_m <= 0:
            raise ValueError("HANDOFF_MAX_LINEAR_MS must be in (0, MAX_LINEAR_MS]; HANDOFF_MAX_S, _MAX_TRAVEL_M positive")
        if self.handoff_min_score < self.reid_verify_th:
            raise ValueError("HANDOFF_MIN_SCORE must not be below REID_VERIFY_TH")
        if self.unstick_exit_deg >= self.unstick_enter_deg or self.unstick_hold_s < 0:
            raise ValueError("UNSTICK_EXIT_DEG must be below UNSTICK_ENTER_DEG, UNSTICK_HOLD_S not negative")
        if self.los_v2_body_half_m <= 0 or self.los_v2_safety_m < 0 or self.los_v2_min_travel_m < 0 or self.los_v2_clear_s < 0:
            raise ValueError("LOS_V2_* out of range")
        if not 0.0 <= self.los_fov_release_deg < min(self.los_fov_left_deg, self.los_fov_right_deg):
            raise ValueError("LOS_FOV_RELEASE_DEG must be in [0, min(LOS_FOV_LEFT_DEG, LOS_FOV_RIGHT_DEG))")
        if self.breadcrumb_odom_jump_m <= 0 or self.breadcrumb_odom_jump_rad <= 0:
            raise ValueError("BREADCRUMB_ODOM_JUMP_M / BREADCRUMB_ODOM_JUMP_RAD must be positive")
        if not 0.0 < self.lost_continue_max_linear_ms <= self.max_linear_ms:
            raise ValueError("LOST_CONTINUE_MAX_LINEAR_MS must be in (0, MAX_LINEAR_MS]")
        if (self.lost_continue_max_s <= 0 or self.lost_continue_max_m <= 0
                or self.lost_continue_status_max_age_s <= 0):
            raise ValueError("LOST_CONTINUE_MAX_S / _MAX_M / _STATUS_MAX_AGE_S must be positive")
        if not 0.0 < self.lost_search_angular_rads <= self.max_angular_rads or self.lost_search_max_s <= 0:
            raise ValueError("LOST_SEARCH_ANGULAR_RADS must be in (0, MAX_ANGULAR_RADS], "
                             "LOST_SEARCH_MAX_S positive")
        if (self.search_block_s < 0 or self.search_timeout_s <= 0 or self.search_step_deg <= 0
                or self.search_dwell_s < 0 or self.search_max_deg <= 0 or self.search_status_max_age_s <= 0
                or self.search_odom_max_age_s <= 0 or self.search_stall_s <= 0 or self.search_slow_block_mps < 0):
            raise ValueError("SEARCH_* out of range (BLOCK_S/DWELL_S >= 0, others positive)")
        if not 0.0 < self.search_omega <= self.max_angular_rads:
            raise ValueError("SEARCH_OMEGA must be in (0, MAX_ANGULAR_RADS]")
        if not 0.0 <= self.search_reacq_min_m < self.search_reacq_max_m or self.search_reacq_frames < 1:
            raise ValueError("SEARCH_REACQ_MIN_M < SEARCH_REACQ_MAX_M, SEARCH_REACQ_FRAMES >= 1")
        if self.close_trunc_dist_m <= 0:
            raise ValueError("CLOSE_TRUNC_DIST_M must be positive")
        if self.reacq_evidence_mode not in ("consec", "mean") or self.reacq_evidence_k < 1:
            raise ValueError("REACQ_EVIDENCE_MODE must be consec/mean, REACQ_EVIDENCE_K >= 1")
        if self.reacq_max_m <= self.search_reacq_min_m:
            raise ValueError("REACQ_MAX_M must exceed SEARCH_REACQ_MIN_M")
        if self.cross_guard_hold_s < 0 or self.cross_guard_max_s <= 0:
            raise ValueError("CROSS_GUARD_HOLD_S >= 0, CROSS_GUARD_MAX_S positive")
        if not 0.0 <= self.dup_contain_ratio <= 1.0:
            raise ValueError("DUP_CONTAIN_RATIO must be in [0, 1]")
        if self.bind_window_s < self.bind_hold_s or self.bind_max_gap_s < 0:
            raise ValueError("BIND_WINDOW_S must be at least BIND_HOLD_S, BIND_MAX_GAP_S >= 0")
        if self.reacq_same_track_thresh is not None and not (
                self.reid_verify_th <= self.reacq_same_track_thresh <= self.reid_reacquire_th):
            raise ValueError("REACQ_SAME_TRACK_THRESH must be within [REID_VERIFY_TH, REID_REACQUIRE_TH]")
        if self.anchor_max_samples < 1:
            raise ValueError("ANCHOR_MAX_SAMPLES must be at least 1")
        if self.rolling_max_samples < 1:
            raise ValueError("ROLLING_MAX_SAMPLES must be at least 1")
        if self.verify_defer_timeout_action not in ("lost", "strict_score"):
            raise ValueError(
                "VERIFY_DEFER_TIMEOUT_ACTION must be one of lost/strict_score, "
                f"got {self.verify_defer_timeout_action!r}")
        if self.verify_quality_max_defer_s <= 0:
            raise ValueError("VERIFY_QUALITY_MAX_DEFER_S must be positive")
        if self.watchdog_ms <= 0:
            raise ValueError("WATCHDOG_MS must be positive")
        if self.depth_roi_size_px < 1:
            raise ValueError("REALSENSE_DEPTH_ROI_SIZE must be at least 1 pixel")
        if not 0.0 < self.depth_ema_alpha <= 1.0:
            raise ValueError("DEPTH_EMA_ALPHA must be in (0, 1]; 1.0 disables smoothing")
        if not 0.0 <= self.min_valid_depth_ratio <= 1.0:
            raise ValueError("MIN_VALID_DEPTH_RATIO must be a fraction in [0, 1]")
        if self.depth_max_valid_m <= self.depth_min_valid_m:
            raise ValueError("DEPTH_MAX_VALID_M must exceed DEPTH_MIN_VALID_M")
        if self.depth_frame_timeout_ms <= 0:
            raise ValueError("DEPTH_FRAME_TIMEOUT_MS must be positive")
        if self.realsense_fps <= 0:
            raise ValueError("REALSENSE_FPS must be positive")
        if self.log_level not in ("OFF", "ERROR", "INFO", "DEBUG"):
            raise ValueError(
                f"LOG_LEVEL must be one of OFF/ERROR/INFO/DEBUG, got {self.log_level!r}"
            )
        if self.diagnostics_buffer_size < 1:
            raise ValueError("DIAGNOSTICS_BUFFER_SIZE must be at least 1")

    @property
    def watchdog_s(self) -> float:
        return self.watchdog_ms / 1000.0

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def load_config() -> Config:
    return Config()
