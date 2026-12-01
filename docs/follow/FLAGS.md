# 跟隨模組的環境變數（FLAGS）

`follow/config.py` 的 `Config` 共 **201** 個欄位，每個都可以用環境變數覆寫；未設時用預設值。下表的預設值與展演值由程式讀出（展演設定檔 `demo_avoid6_slow`）。

**先看這裡**：展演設定檔只明確設定 **21** 個（粗體）；其餘都是預設值。布林開關 28 個，其中預設關 25、預設開 3。

狀態：**使用中**＝展演設定檔或 car.env 明確設定；**使用中（預設值）**＝功能有在用，值是預設；**實驗中未開**＝有程式與測試，展演不開；**已廢棄（程式保留）**＝確定不再使用，展演路徑不會走到；**工具／紀錄**＝不影響行為。


## 1. 身分核對與外觀庫（ReID）

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| `REID_VERIFY_TH` | 跟隨中定期核對的門檻，低於就判跟丟 | 0.75 | 0.75 | 使用中（預設值） |
| `REID_REACQUIRE_TH` | 跟丟後找回的門檻（比核對嚴） | 0.8 | 0.8 | 使用中（預設值） |
| `GALLERY_MAX_SAMPLES` | 外觀庫最多幾張（先進先出） | 20 | 20 | 使用中（預設值） |
| `GALLERY_MODE` | 外觀庫模式：fifo／anchored（錨點不被擠掉） | fifo | fifo | 使用中（預設值） |
| `ANCHOR_MAX_SAMPLES` | anchored 模式的錨點張數 | 20 | 20 | 實驗中未開 |
| `ROLLING_MAX_SAMPLES` | anchored 模式的短期張數 | 10 | 10 | 實驗中未開 |
| `VERIFY_INTERVAL_S` | 多久核對一次 | 1.5 | 1.5 | 使用中（預設值） |
| `VERIFY_QUALITY_GATE` | 畫面截斷或看不出朝向時先不核對（規則 Q） | 1 | 1 | 使用中（預設值） |
| `VERIFY_QUALITY_MAX_DEFER_S` | 規則 Q 最多延後多久，超過視為核對失敗 | 2 | 2 | 使用中（預設值） |
| `VERIFY_DEFER_TIMEOUT_ACTION` | 延後逾時怎麼辦：lost 直接跟丟／strict_score 用找回門檻就地核對 | lost | lost | 使用中（預設值）；strict_score 未開 |

## 2. 跟丟與找回

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| `LOST_TIMEOUT_S` | 一般跟丟多久沒找回就解除綁定 | 10 | 10 | 使用中（預設值） |
| **`REACQ_EVIDENCE`** | F1：要累積分數證據才認回（不是單幀過門檻就算） | 0 | **1** | 使用中 |
| **`REACQ_EVIDENCE_MODE`** | F1 證據型式：consec 連續 K 次／mean 平均 | consec | **consec** | 使用中 |
| **`REACQ_EVIDENCE_K`** | F1 的 K | 3 | **2** | 使用中 |
| **`REACQ_MAX_M`** | F1 找回的最遠距離；99 等於不設上限 | 4 | **99** | 使用中 |
| **`COVISIBLE_EXCLUDE`** | F4：跟隨中和本人同時出現過的人，不能被認成本人 | 0 | **1** | 使用中 |
| **`DUP_CONTAIN_RATIO`** | 同一人的重複框判斷：小框有這個比例落在大框裡就算同一人 | 0 | **0.9** | 使用中 |
| `COVISIBLE_RESET_ON_VERIFY_FAIL` | F4 修補：核對失敗時移除上次確認後才記下的排除名單 | 0 | 0 | 實驗中未開 |
| `CROSS_GUARD` | F2：和別人重疊時消失，先停車並只認離推估位置最近的人 | 0 | 0 | 實驗中未開 |
| `CROSS_GUARD_HOLD_S` | F2：分開後再等多久 | 1.5 | 1.5 | 實驗中未開 |
| `CROSS_GUARD_MAX_S` | F2：保護期上限 | 5 | 5 | 實驗中未開 |
| `REACQUIRE_AMBIGUITY` | 一般找回：兩人都過門檻且分不開就不認 | 0 | 0 | 實驗中未開 |
| `REACQUIRE_AMBIGUITY_MARGIN` | 第一名和第二名的最小差距（F1 與尋人找回也用這個值） | 0.05 | 0.05 | 使用中（預設值） |
| `REACQUIRE_AMBIGUITY_HOLD_S` | 連續分不開多久就放棄綁定 | 2 | 2 | 實驗中未開 |
| `REACQ_SAME_TRACK_THRESH` | 原追蹤編號一直可見時，可用較低門檻找回（未設＝不啟用） | （未設） | （未設） | 實驗中未開 |
| **`CLOSE_TRUNC_TOLERANT`** | 太近被切到頭時，同一編號不判跟丟 | 0 | **1** | 使用中 |
| `CLOSE_TRUNC_DIST_M` | 上一列適用的距離 | 1.2 | 1.2 | 使用中（預設值） |
| `TIERB_SHADOW` | 條件 B（外觀＋位置）影子模式：只記錄、不影響決策 | 0 | 0 | 實驗中未開 |
| `TIERB_WINDOW_S` | 條件 B 影子參數：時間窗 | 5 | 5 | 實驗中未開 |
| `TIERB_SCORE` | 條件 B 影子參數：分數門檻 | 0.75 | 0.75 | 實驗中未開 |
| `TIERB_R0` | 條件 B 影子參數：起始半徑 | 0.4 | 0.4 | 實驗中未開 |
| `TIERB_VMAX` | 條件 B 影子參數：半徑隨時間放大的速度 | 1 | 1 | 實驗中未開 |
| `TIERB_RMAX` | 條件 B 影子參數：半徑上限 | 1.2 | 1.2 | 實驗中未開 |
| `TIERB_FRAMES` | 條件 B 影子參數：連續幀數 | 5 | 5 | 實驗中未開 |
| `TIERB_EXCL_MARGIN_M` | 條件 B 影子參數：和其他人的最小間隔 | 0.5 | 0.5 | 實驗中未開 |

## 3. 綁定與建檔

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| `BIND_RULE` | 綁定手勢：r3 手腕高過鼻子且手肘高過肩／r0 舊規則 | r3 | r3 | 使用中（預設值） |
| `BIND_HOLD_S` | r3 要維持多久 | 1 | 1 | 使用中（預設值） |
| `BIND_FRAMES` | r0 要連續幾幀（只為重現舊基準） | 8 | 8 | 已廢棄（程式保留） |
| `BIND_KEYPOINT_CONF` | 關鍵點信心門檻 | 0.5 | 0.5 | 使用中（預設值） |
| **`BIND_TOLERANT`** | F3：容許手勢短暫中斷，累計時間夠就算 | 0 | **1** | 使用中 |
| `BIND_WINDOW_S` | F3 累計視窗 | 1.5 | 1.5 | 使用中（預設值） |
| `BIND_MAX_GAP_S` | F3 單次中斷上限 | 0.3 | 0.3 | 使用中（預設值） |
| `ENROLL_PHASE` | 綁定後先原地建檔再跟 | 1 | 1 | 使用中（預設值） |
| `ENROLL_SAMPLE_INTERVAL_S` | 建檔取樣間隔 | 0.5 | 0.5 | 使用中（預設值） |
| `ENROLL_MIN_S` | 建檔最短時間 | 6 | 6 | 使用中（預設值） |
| `ENROLL_MAX_S` | 建檔最長時間 | 12 | 12 | 使用中（預設值） |
| `ENROLL_MIN_FRONT` | 至少幾張正面 | 2 | 2 | 使用中（預設值） |
| `ENROLL_MIN_BACK` | 至少幾張背面 | 2 | 2 | 使用中（預設值） |
| `ENROLL_MAX_GAP_S` | 目標消失多久就放棄建檔 | 0.5 | 0.5 | 使用中（預設值） |
| `ENROLL_ABORT_IOU` | 別人的框重疊超過多少就放棄建檔 | 0.05 | 0.05 | 使用中（預設值） |

## 4. 物理一致性檢查

看起來不像人在走的位移視為可疑，跟隨中就判跟丟。

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| `MAX_HUMAN_SPEED_MS` | 深度變化率上限 | 4 | 4 | 使用中（預設值） |
| `MAX_LATERAL_FRAC_PER_S` | 橫移上限（畫面寬／秒） | 1.5 | 1.5 | 使用中（預設值） |
| `MAX_AREA_RATIO_PER_S` | 框面積變化上限（倍／秒） | 6 | 6 | 使用中（預設值） |

## 5. 距離與速度

`--max-linear 0.10 --max-angular 1.0`（PROFILE_ARGS）會把上限再壓低，實際最高 0.10 m/s、1.0 rad/s。

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| **`TARGET_DIST_M`** | 跟隨距離 | 1.5 | **1.2** | 使用中 |
| `WAIT_ENTER_DIST_M` | 小於這個距離就原地等待 | 0.8 | 0.8 | 使用中（預設值） |
| `WAIT_EXIT_DIST_M` | 大於這個距離才離開等待（遲滯） | 1 | 1 | 使用中（預設值） |
| `MAX_LINEAR_MS` | 線速度上限（設定層） | 0.22 | 0.22 | 使用中（預設值） |
| `MAX_ANGULAR_RADS` | 角速度上限（設定層） | 1.2 | 1.2 | 使用中（預設值） |
| `MAX_LINEAR_ACCEL_MS2` | 線加速度上限 | 0.8 | 0.8 | 使用中（預設值） |
| `MAX_ANGULAR_ACCEL_RADS2` | 角加速度上限 | 2.5 | 2.5 | 使用中（預設值） |
| `KP_LINEAR` | 距離誤差增益 | 0.8 | 0.8 | 使用中（預設值） |
| `KP_ANGULAR` | 方位誤差增益 | 1.6 | 1.6 | 使用中（預設值） |
| `CONTROL_MODE` | direct 直接朝人／breadcrumb 沿路徑點（由 car.env 設 direct） | direct | direct | 使用中 |
| `WATCHDOG_MS` | 感知多久沒結果就送零 | 300 | 300 | 使用中（預設值） |

## 6. 避障第一層：考慮相機視野的局部規劃

需要 /scan；沒有或過期時原樣輸出，由樹莓派護欄保護。

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| **`FOLLOW_AVOID`** | 開啟第一層 | 0 | **1** | 使用中 |
| `AVOID_SCAN_MAX_AGE_S` | 光達資料最舊多久還能用 | 0.3 | 0.3 | 使用中（預設值） |
| `AVOID_ENGAGE_CLEAR_M` | 前方淨空小於多少才介入 | 1.5 | 1.5 | 使用中（預設值） |
| `AVOID_HORIZON_S` | 往前預測幾秒 | 1.5 | 1.5 | 使用中（預設值） |
| `AVOID_TARGET_MASK_M` | 把本人周圍多遠的點當作本人 | 0.35 | 0.35 | 使用中（預設值） |
| `AVOID_FOV_MARGIN_DEG` | 本人離畫面邊至少留幾度 | 5 | 5 | 使用中（預設值） |
| `AVOID_W_HEADING` | 評分權重：朝向人 | 1 | 1 | 使用中（預設值） |
| `AVOID_W_CLEAR` | 評分權重：淨空 | 1.5 | 1.5 | 使用中（預設值） |
| `AVOID_W_SPEED` | 評分權重：速度 | 0.3 | 0.3 | 使用中（預設值） |
| `AVOID_W_DEV` | 評分權重：偏離要求 | 0.3 | 0.3 | 使用中（預設值） |
| `AVOID_W_SWITCH` | 評分權重：換邊 | 0.3 | 0.3 | 使用中（預設值） |
| `AVOID_V_CAP_RATIO` | 介入時線速度上限比例 | 1 | 1 | 使用中（預設值） |
| `AVOID_CLEAR_MARGIN_M` | 可行條件額外餘裕 | 0 | 0 | 使用中（預設值） |
| `AVOID_PATH_MARGIN_M` | 車體外圈，需和護欄部署值一致 | 0.15 | 0.15 | 使用中（預設值） |
| **`AVOID_COMMIT`** | 連續幾拍淨空才算繞完（防左右搖擺） | 0 | **12** | 使用中 |
| **`AVOID_COMMIT_MAX_S`** | 上一列的時間上限 | 6 | **6** | 使用中 |
| **`AVOID_SPECKLE_SECTOR`** | 光達遮擋扇區的單點雜訊過濾（只影響規劃器） | （空） | **9:52** | 使用中 |

## 7. 避障第二層：允許短暫看不到人

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| **`FOLLOW_AVOID_BLIND`** | 開啟第二層（盲繞） | 0 | **1** | 使用中 |
| **`AVOID_BLIND_SWEEP`** | 推估不可靠時左右掃一遍找人 | 0 | **1** | 使用中 |
| **`AVOID_BLIND_UPDATE`** | 盲繞中看到候選人就更新推估位置 | 0 | **1** | 使用中 |
| **`AVOID_BLIND_CONTINUE`** | 同一障礙再觸發時繼續繞同一側 | 0 | **1** | 使用中 |
| **`AVOID_W_TRAIL`** | 偏好沿本人走過的路（權重） | 0.5 | **0.5** | 使用中 |
| `AVOID_BLIND_MAX_S` | 盲繞前進最多幾秒 | 3 | 3 | 使用中（預設值） |
| `AVOID_BLIND_MAX_TURN_DEG` | 盲繞最多轉幾度 | 60 | 60 | 使用中（預設值） |
| `AVOID_TRAIL_S` | 參考本人最近幾秒的路徑 | 5 | 5 | 使用中（預設值） |
| `AVOID_BLIND_MAX_SPEED_MS` | 推估本人速度上限 | 1 | 1 | 使用中（預設值） |
| `AVOID_BLIND_PASSED_M` | 前方淨空多少算越過 | 1.5 | 1.5 | 使用中（預設值） |
| `AVOID_BLIND_CENTER_DEG` | 轉回時視為置中的角度 | 8 | 8 | 使用中（預設值） |
| `AVOID_BLIND_DWELL_S` | 轉回後停留多久 | 1 | 1 | 使用中（預設值） |
| `AVOID_BLIND_TURN_OMEGA` | 轉回角速度 | 0.6 | 0.6 | 使用中（預設值） |
| `AVOID_BLIND_W_LOS` | 弧線終點看得到推估位置的加分 | 1 | 1 | 使用中（預設值） |
| `AVOID_BLIND_SWEEP_DEG` | 掃描角度 | 45 | 45 | 使用中（預設值） |
| `AVOID_BLIND_VEL_MIN_MS` | 推估速度低於多少視為不可靠 | 0.15 | 0.15 | 使用中（預設值） |
| `AVOID_BLIND_EVENT_S` | 多久內算同一次障礙事件 | 15 | 15 | 使用中（預設值） |
| `AVOID_BLIND_CONT_MAX_S` | 繼續繞的時間上限 | 6 | 6 | 使用中（預設值） |

## 8. 遇障礙尋人

需要收得到護欄狀態；收不到就維持停車。

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| **`FOLLOW_SEARCH`** | 被障礙擋住而跟丟時，保留綁定並原地分段轉身找人 | 0 | **1** | 使用中 |
| **`SEARCH_CENTER`** | 看到像的人先轉到畫面中央再判斷 | 0 | **1** | 使用中 |
| `SEARCH_BLOCK_S` | 被擋多久算障礙事件 | 2 | 2 | 使用中（預設值） |
| `SEARCH_TIMEOUT_S` | 尋人最多幾秒 | 60 | 60 | 使用中（預設值） |
| `SEARCH_STEP_DEG` | 每段轉幾度 | 30 | 30 | 使用中（預設值） |
| `SEARCH_OMEGA` | 轉身角速度 | 0.4 | 0.4 | 使用中（預設值） |
| `SEARCH_DWELL_S` | 每段停多久 | 0.8 | 0.8 | 使用中（預設值） |
| `SEARCH_MAX_DEG` | 總共最多轉幾度 | 360 | 360 | 使用中（預設值） |
| `SEARCH_STATUS_MAX_AGE_S` | 護欄狀態最舊多久 | 1 | 1 | 使用中（預設值） |
| `SEARCH_SLOW_BLOCK_MPS` | 護欄減速到多慢也算被擋 | 0.02 | 0.02 | 使用中（預設值） |
| `SEARCH_ODOM_MAX_AGE_S` | 里程計最舊多久 | 0.5 | 0.5 | 使用中（預設值） |
| `SEARCH_STALL_S` | 轉不動多久就換方向 | 2 | 2 | 使用中（預設值） |
| `SEARCH_REACQ_MIN_M` | 找回的最近距離（F1 也用） | 0.6 | 0.6 | 使用中（預設值） |
| `SEARCH_REACQ_MAX_M` | 尋人找回的最遠距離 | 4 | 4 | 使用中（預設值） |
| `SEARCH_REACQ_FRAMES` | 候選要連續出現幾幀 | 3 | 3 | 使用中（預設值） |
| `SEARCH_CENTER_MIN_SCORE` | 分數多少才值得置中 | 0.6 | 0.6 | 使用中（預設值） |
| `SEARCH_CENTER_DEG` | 置中角度 | 8 | 8 | 使用中（預設值） |
| `SEARCH_CENTER_DWELL_S` | 置中後停多久 | 1.5 | 1.5 | 使用中（預設值） |
| `SEARCH_CENTER_SKIP_S` | 沒認回後略過多久 | 5 | 5 | 使用中（預設值） |
| `SEARCH_CENTER_LOST_S` | 置中途中看不到多久就放棄 | 0.5 | 0.5 | 使用中（預設值） |

## 9. 相機、深度

相機外參由本機 `tools/robot/car.env` 設定（現場量測，不進版控）。

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| `CAMERA_PITCH_DEG` | 俯仰，往上為正 | 0 | car.env | 使用中（值在 car.env） |
| `CAMERA_HEIGHT_M` | 鏡頭離地高（只記錄與檢查） | 0 | car.env | 使用中（值在 car.env） |
| `CAMERA_FORWARD_M` | 鏡頭在輪軸中心前方多遠 | 0 | car.env | 使用中（值在 car.env） |
| `CAMERA_LATERAL_M` | 鏡頭在中線左邊多遠 | 0 | car.env | 使用中（值在 car.env） |
| `CAMERA_YAW_DEG` | 偏航，往左為正 | 0 | car.env | 使用中（值在 car.env） |
| `FRAME_WIDTH` | 影像寬（固定 720p） | 1280 | 1280 | 使用中（預設值） |
| `FRAME_HEIGHT` | 影像高 | 720 | 720 | 使用中（預設值） |
| `HORIZONTAL_FOV_DEG` | 水平視角（沒有內參時的備用算法） | 69.4 | 69.4 | 使用中（預設值） |
| `REALSENSE_DEPTH_ROI_SIZE` | 取樣方塊邊長（像素） | 40 | 40 | 使用中（預設值） |
| `HIP_CONFIDENCE_THRESHOLD` | 髖部關鍵點信心，低於改用軀幹 | 0.5 | 0.5 | 使用中（預設值） |
| `DEPTH_EMA_ALPHA` | 深度平滑係數 | 0.4 | 0.4 | 使用中（預設值） |
| `MIN_VALID_DEPTH_RATIO` | 方塊內有效深度最低比例 | 0.25 | 0.25 | 使用中（預設值） |
| `DEPTH_MIN_VALID_M` | 有效深度下限 | 0.2 | 0.2 | 使用中（預設值） |
| `DEPTH_MAX_VALID_M` | 有效深度上限 | 10 | 10 | 使用中（預設值） |
| `DEPTH_MAX_STDDEV_M` | 方塊內標準差上限（跨到背景就不用） | 0.5 | 0.5 | 使用中（預設值） |
| `DEPTH_EMA_RESET_GAP_S` | 消失多久就重新平滑 | 1 | 1 | 使用中（預設值） |
| `DEPTH_FRAME_TIMEOUT_MS` | 等相機一幀的上限 | 1000 | 1000 | 使用中（預設值） |
| `REALSENSE_FPS` | 相機幀率 | 30 | 30 | 使用中（預設值） |

## 10. 已廢棄的方向：breadcrumb 路徑跟隨

實車測試後改為 direct 控制。`CONTROL_MODE=direct` 時這一節不影響任何輸出；程式與測試保留供對照。

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| `LOOKAHEAD_M` | 朝多遠以外的路徑點 | 0.6 | 0.6 | 已廢棄（程式保留） |
| `BREADCRUMB_MAX` | 最多幾個路徑點 | 40 | 40 | 已廢棄（程式保留） |
| `BREADCRUMB_MIN_SPACING_M` | 路徑點間距 | 0.25 | 0.25 | 已廢棄（程式保留） |
| `WAYPOINT_REACHED_M` | 多近算走到 | 0.35 | 0.35 | 已廢棄（程式保留） |
| `BREADCRUMB_STRICT` | 只在身分確認時放點、里程計跳動就清空 | 0 | 0 | 已廢棄（程式保留） |
| `BREADCRUMB_ODOM_MAX_AGE_S` | 里程計最舊多久 | 0.5 | 0.5 | 已廢棄（程式保留） |
| `BREADCRUMB_ODOM_JUMP_M` | 位移跳動門檻 | 0.3 | 0.3 | 已廢棄（程式保留） |
| `BREADCRUMB_ODOM_JUMP_RAD` | 轉角跳動門檻 | 0.6 | 0.6 | 已廢棄（程式保留） |
| `BREADCRUMB_LOS` | 直線通就直接追人 | 0 | 0 | 已廢棄（程式保留） |
| `BREADCRUMB_LOS_V2` | 上一項第二版 | 0 | 0 | 已廢棄（程式保留） |
| `BREADCRUMB_UNSTICK` | 死結解除 | 0 | 0 | 已廢棄（程式保留） |
| `LOS_BLOCK_MARGIN_M` | 直線可通行判斷參數 | 0.3 | 0.3 | 已廢棄（程式保留） |
| `LOS_HALF_WIDTH_M` | 直線可通行判斷參數 | 0.21 | 0.21 | 已廢棄（程式保留） |
| `LOS_MIN_POINTS` | 直線可通行判斷參數 | 2 | 2 | 已廢棄（程式保留） |
| `LOS_LIDAR_X_M` | 直線可通行判斷參數 | -0.025 | -0.025 | 已廢棄（程式保留） |
| `LOS_SKIP_NEAR_M` | 直線可通行判斷參數 | 0.15 | 0.15 | 已廢棄（程式保留） |
| `LOS_SCAN_MAX_AGE_S` | 直線可通行判斷參數 | 0.5 | 0.5 | 已廢棄（程式保留） |
| `LOS_BLOCK_HOLD_S` | 直線可通行判斷參數 | 0.2 | 0.2 | 已廢棄（程式保留） |
| `LOS_CLEAR_HOLD_S` | 直線可通行判斷參數 | 1 | 1 | 已廢棄（程式保留） |
| `LOS_FOV_LEFT_DEG` | 直線可通行判斷參數 | 18 | 18 | 已廢棄（程式保留） |
| `LOS_FOV_RIGHT_DEG` | 直線可通行判斷參數 | 25 | 25 | 已廢棄（程式保留） |
| `LOS_FOV_RELEASE_DEG` | 直線可通行判斷參數 | 5 | 5 | 已廢棄（程式保留） |
| `LOS_FOV_BLOCKED_EXTRA_DEG` | 直線可通行判斷參數 | 8 | 8 | 已廢棄（程式保留） |
| `LOS_FOV_BLOCKED_NO_LINEAR` | 直線可通行判斷參數 | 1 | 1 | 已廢棄（程式保留） |
| `LOS_V2_BODY_HALF_M` | 直線可通行判斷參數 | 0.16 | 0.16 | 已廢棄（程式保留） |
| `LOS_V2_SAFETY_M` | 直線可通行判斷參數 | 0.15 | 0.15 | 已廢棄（程式保留） |
| `LOS_V2_MIN_TRAVEL_M` | 直線可通行判斷參數 | 0.5 | 0.5 | 已廢棄（程式保留） |
| `LOS_V2_CLEAR_S` | 直線可通行判斷參數 | 1 | 1 | 已廢棄（程式保留） |
| `LOS_V2_MIN_CRUMB_M` | 直線可通行判斷參數 | 0.25 | 0.25 | 已廢棄（程式保留） |
| `UNSTICK_V_EPS` | 死結解除參數 | 0.02 | 0.02 | 已廢棄（程式保留） |
| `UNSTICK_W_EPS` | 死結解除參數 | 0.05 | 0.05 | 已廢棄（程式保留） |
| `UNSTICK_HOLD_S` | 死結解除參數 | 1 | 1 | 已廢棄（程式保留） |
| `UNSTICK_ENTER_DEG` | 死結解除參數 | 15 | 15 | 已廢棄（程式保留） |
| `UNSTICK_EXIT_DEG` | 死結解除參數 | 8 | 8 | 已廢棄（程式保留） |
| `UNSTICK_NEAR_MARGIN_M` | 死結解除參數 | 0.15 | 0.15 | 已廢棄（程式保留） |
| `UNSTICK_CRUMB_BEARING_DEG` | 死結解除參數 | 30 | 30 | 已廢棄（程式保留） |
| `LOST_CONTINUE_TRAIL` | 跟丟後沿已確認路徑續行（身分未確認仍會移動，風險最高） | 0 | 0 | 已廢棄（程式保留） |
| `LOST_CONTINUE_MAX_LINEAR_MS` | 續行／續行後轉向的參數 | 0.1 | 0.1 | 已廢棄（程式保留） |
| `LOST_CONTINUE_MAX_S` | 續行／續行後轉向的參數 | 3 | 3 | 已廢棄（程式保留） |
| `LOST_CONTINUE_MAX_M` | 續行／續行後轉向的參數 | 1.5 | 1.5 | 已廢棄（程式保留） |
| `LOST_CONTINUE_STATUS_MAX_AGE_S` | 續行／續行後轉向的參數 | 0.5 | 0.5 | 已廢棄（程式保留） |
| `LOST_SEARCH_ROTATE` | 續行停車後原地轉 | 0 | 0 | 已廢棄（程式保留） |
| `LOST_SEARCH_ANGULAR_RADS` | 續行後原地轉的參數 | 0.4 | 0.4 | 已廢棄（程式保留） |
| `LOST_SEARCH_MAX_S` | 續行後原地轉的參數 | 4 | 4 | 已廢棄（程式保留） |
| `LIDAR_HANDOFF` | 離開畫面時改用光達接手追位置 | 0 | 0 | 實驗中未開 |
| `HANDOFF_MAX_LINEAR_MS` | 光達接手參數 | 0.1 | 0.1 | 實驗中未開 |
| `HANDOFF_MAX_S` | 光達接手參數 | 8 | 8 | 實驗中未開 |
| `HANDOFF_MAX_TRAVEL_M` | 光達接手參數 | 3 | 3 | 實驗中未開 |
| `HANDOFF_SECOND_PERSON_M` | 光達接手參數 | 1 | 1 | 實驗中未開 |
| `HANDOFF_EDGE_DEG` | 光達接手參數 | 25 | 25 | 實驗中未開 |
| `HANDOFF_MIN_SCORE` | 光達接手參數 | 0.75 | 0.75 | 實驗中未開 |
| `HANDOFF_LAST_SEEN_MAX_S` | 光達接手參數 | 1.5 | 1.5 | 實驗中未開 |
| `HANDOFF_BEARING_OFFSET_DEG` | 光達接手參數 | 0 | 0 | 實驗中未開 |
| `HANDOFF_RETURN_DEG` | 光達接手參數 | 15 | 15 | 實驗中未開 |
| `HANDOFF_RETURN_M` | 光達接手參數 | 0.8 | 0.8 | 實驗中未開 |

## 11. 網頁連線、紀錄

| 環境變數 | 用途 | 預設 | 展演值 | 狀態 |
|---|---|---|---|---|
| `FOLLOW_WEB_LINK` | 狀態與 pause／resume／release 服務 | 0 | 0 | 實驗中未開（展演設定檔不開） |
| `FOLLOW_WEB_PORT` | 服務埠 | 8765 | 8765 | 實驗中未開 |
| `FOLLOW_WEB_BIND` | 綁定位址（預設只有本機） | 127.0.0.1 | 127.0.0.1 | 實驗中未開 |
| `FOLLOW_WEB_TOKEN_FILE` | token 檔位置（內容不進版控） | ~/.config/follow/web_token | ~/.config/follow/web_token | 實驗中未開 |
| `PERSIST_LOGS` | 紀錄邊跑邊寫檔（展演用 `--persist-logs` 開） | 0 | 0 | 使用中 |
| **`LOG_REID_DEBUG`** | 多記最高、次高分（不影響決策） | 0 | **1** | 使用中（只記錄） |
| `LOG_LEVEL` | 診斷輸出等級 | OFF | OFF | 工具／紀錄 |
| `DIAGNOSTICS_EXPORT_PATH` | 診斷 JSONL 輸出位置 | （空） | （空） | 工具／紀錄 |
| `DIAGNOSTICS_BUFFER_SIZE` | 診斷緩衝筆數 | 500 | 500 | 工具／紀錄 |

## 12. 不在 Config 裡的環境變數

| 環境變數 | 用途 | 預設 | 用在哪 |
|---|---|---|---|
| `FOLLOW_ASSETS` | 模型與測試資產目錄（不進版控） | 無；沒設時 ReID 相關測試會跳過並印原因 | `follow/runner.py`、`tests/` |
| `FOLLOW_STRICT` | 資產缺失時讓測試失敗而不是跳過 | 無（`verify.sh --strict` 會設） | `tests/test_reid.py` |
| `B0_REC` | 錄製輸出目錄 | `/home/user01/project/b0_recordings` | `tools/robot/`、`follow/runner.py` |
| `CAR_ENV` | 相機外參檔 | `tools/robot/car.env` | `run_follow_car.sh`、`preflight.sh` |
| `ROS_DOMAIN_ID` | ROS 網域；實車 30，測試用 77 | car.env 設 30 | 全部 |
| `RPI_HOST` | 樹莓派登入位址（部署護欄用） | 無 | `deploy_guard.sh`、`preflight.sh` |
| `RECORD_RAW` | 1＝錄原始串流（約 4 GB／分） | 0 | `run_profile.sh` |
| `FOLLOW_CAR_DRY_RUN` | 1＝只印指令不啟動 | 0 | `run_follow_car.sh` |
| `FIELD_TMUX` | 現場 tmux 名稱 | `field` | `session_start.sh`、`session_stop.sh` |
| `WIFI_IF` | 檢查省電的無線網卡 | `wlP1p1s0` | `session_start.sh`、`preflight.sh` |
| `WEB_LINK_NET_CHECK`、`WEB_NET_PROD`、`WEB_NET_TEST`、`DOCKER` | 網頁連線的網路預檢 | 見腳本 | `run_profile.sh`、`check_web_link_net.sh` |

樹莓派護欄（`tools/robot/cmd_vel_guard.py`）用命令列參數，不用環境變數；部署值在 `tools/robot/deploy_guard.sh`。
