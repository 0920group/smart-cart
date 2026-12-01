# 實車操作手冊（TurtleBot3 Waffle Pi）

> 目標：跟隨程式實際控制車子跟著人走，並拍成影片。
> 每一步都附指令與「看到什麼才算成功」。**前一步沒過，不要做下一步。**
>
> 架構：
>
>     AGX：tools/robot/run_follow_car.sh → runner --live --ros2 ──/follow/cmd_vel──▶
>     樹莓派：cmd_vel_guard.py ──/cmd_vel──▶ turtlebot3_node（bringup）──▶ OpenCR ──▶ 馬達
>
> AGX 上的指令都從 repo 根目錄執行，**一律在 tmux 裡**
> （SSH 斷線不會連帶殺掉 runner），並先設好：
>
>     tmux new -s car                      # 已經有就 tmux attach -t car
>     export B0_REC=/home/user01/project/b0_recordings
>     source /opt/ros/humble/setup.bash
>     export ROS_DOMAIN_ID=30
>
> **每次 AGX 開機後**都要關 WiFi 省電（不關的話 DDS 封包會延遲、掉包，設定重開機就消失）：
>
>     sudo iw dev wlP1p1s0 set power_save off
>     iw dev wlP1p1s0 get power_save       # 應印 Power save: off
>
> **runner 執行中不得開相機**：不要同時跑 `rs-enumerate-devices`、`realsense-viewer`、
> `b0_capture.py` 或另一個 runner。相機同時只能被一個程式打開，搶到的話 runner 會掉幀或直接報錯。
>
> 控制律用 direct。速度上限由命令列往下調（只能調低）：
> 吊輪 `--max-linear 0.10 --max-angular 0.5`、牽引 `0.10／0.6`、正式拍攝 `0.20／0.8`。

## 0. 電源

- **靜止測試**（第 3～6 步，車子不會在地上跑）：AGX 接**牆上電源**。
- **地面測試之前**（第 7 步以前）：AGX 改接行動電源，先**連續跑 5 分鐘**確認不會重開機：

      tools/robot/run_follow_car.sh --no-publish --max-seconds 300

  **判準**：跑滿 300 s、exit 0，期間 AGX 沒有重開機（`uptime` 比開始前長 5 分鐘以上）。
  中途重開機就是行動電源帶不動，不要上地面。

## 1. 硬體確認

1. **相機外參**：量下面的數字，填進 `tools/robot/car.env`。量的時候拍照，捲尺和量角器要一起入鏡。
   **車體座標原點是兩個驅動輪輪軸的中點**（base_footprint，在地面上的投影），所有距離都從這裡量起。

   | 變數 | 意思 | 怎麼量 |
   |---|---|---|
   | `CAMERA_PITCH_DEG` | 相機往上仰的角度（度） | 量角器貼在相機頂面，預期約 30 |
   | `CAMERA_HEIGHT_M` | 鏡頭光心離地（m） | 捲尺，預期約 0.25 |
   | `CAMERA_FORWARD_M` | 鏡頭光心在輪軸中點前方多遠（m，在後方填負數） | 從兩輪輪軸中點在地面的投影量到鏡頭正下方 |
   | `CAMERA_LATERAL_M` | 鏡頭光心在車體中線左邊多遠（m，右邊填負數） | 預期約 0（對齊中線） |
   | `CAMERA_YAW_DEG` | 鏡頭水平偏航（度，從上往下看往左轉為正） | **不用量**：第 5 步用 `--center-window` 校正。car.env 沒有這一行時視為 0 |

   **判準**：`FOLLOW_CAR_DRY_RUN=1 tools/robot/run_follow_car.sh` 印出五個數字而且
   exit 0。還有 `REPLACE_ME` 時會列出那幾行並 exit 2。

2. **相機接在 AGX 上**，並且是 USB3：由第 3 步的 `preflight.sh` 檢查（只讀 `lsusb` 與
   `/sys`，不開相機）。要看序號時才用 `rs-enumerate-devices -s`，而且**只能在 runner
   沒在跑的時候**。

3. **AGX 的電源模式**：`nvpmodel -q` 顯示 MAXN（preflight 也會印）。

4. **看得到車**（樹莓派 bringup 開了之後，見第 2 步）：由第 3 步的 preflight 檢查
   `/odom`、`/scan`、`/cmd_vel` 都在、`/odom` 約 20 Hz。看不到時：只看到
   `/parameter_events`、`/rosout` 代表 bringup 沒開，或 domain 不一樣，或不在同一個網路。
   要看 frame 名稱時：

       timeout 10 ros2 topic echo /odom --once | head -20

   **判準**：`header.frame_id: odom`、`child_frame_id: base_footprint`。

## 2. 樹莓派：bringup ＋ guard

在樹莓派上開兩個終端（SSH 或直接接螢幕），兩個都要先執行：

    source /opt/ros/humble/setup.bash
    source ~/turtlebot3_ws/install/setup.bash    # 樹莓派上 workspace 的實際路徑
    export ROS_DOMAIN_ID=30
    export TURTLEBOT3_MODEL=waffle_pi
    export LDS_MODEL=LDS-01

- 終端 1：`ros2 launch turtlebot3_bringup robot.launch.py`
- 終端 2：先複製 guard（在 AGX 上執行 `scp tools/robot/cmd_vel_guard.py ubuntu@<樹莓派 IP>:~/`），
  然後 `python3 ~/cmd_vel_guard.py`。**這樣啟動沒有光達近距離保護**（`--obstacle-guard` 預設關閉）；
  展演設定檔（demo_avoid6_slow）要先用 `tools/robot/deploy_guard.sh` 部署，再改用
  `~/rpi_start_guard.sh rotate` 啟動（帶 `--obstacle-guard` 與現場參數）

**判準**：終端 1 沒有報錯；終端 2 印出 `/follow/cmd_vel -> /cmd_vel，20 Hz，…`。

**鍵盤遙控（teleop）要關掉**：`/cmd_vel` 只能有 guard 一個發布者，第 3 步會檢查。
guard 從來沒收到過指令時，不會發布任何東西。

## 3. 開車前一鍵檢查（每次啟動 runner 之前）

    tools/robot/preflight.sh; echo "exit=$?"

唯讀：不發布 ROS 訊息、不開相機、不用 sudo。逐項印 PASS／WARN／FAIL：

| 項目 | PASS 的條件 | FAIL／WARN 時 |
|---|---|---|
| tmux | 在 tmux 裡 | WARN：`tmux new -s car` |
| WiFi 省電 | `Power save: off` | FAIL：照印出的 `sudo iw ...` 執行 |
| 相機 D435 | `lsusb` 有 `8086:0b07`、速度 5000M | FAIL：換線、換 USB3 孔 |
| 其他行程 | 沒有 `follow.runner`／`b0_capture` 在跑 | FAIL：先結束它們 |
| 錄影空間 | `$B0_REC` 可用 > 5 GB | WARN |
| car.env | 五個外參，沒有 `REPLACE_ME` | FAIL：回第 1 步 |
| nvpmodel、tegrastats | 印出模式與功耗 | WARN：只是讀不到 |
| ROS_DOMAIN_ID | 30 | FAIL：`export ROS_DOMAIN_ID=30` |
| topic list | `/odom`、`/scan`、`/cmd_vel` 都在 | FAIL：bringup 沒開或 domain／網路不對 |
| guard 訂閱 | `/follow/cmd_vel` 訂閱者 ≥ 1 | FAIL：guard 沒在跑 |
| `/cmd_vel` 發布者 | 剛好 1 | FAIL：> 1 代表 teleop 還開著 |
| `/odom` 頻率 | 15–25 Hz | FAIL |

**判準**：最後一行 `FAIL 0`、exit 0。只檢查本機（車還沒開）時用 `--skip-ros`。

## 4. 距離實測校正（`--no-publish`，車不會動）

站法：
- 人的**腳尖對準地面膠帶標記**、面對車子。
- 距離從**兩個驅動輪輪軸的中點**（車體座標原點，在地面的投影）量到標記。
- 在 1.0、1.5、2.0、2.5 m 各跑一次，每次 10 秒。

每次開頭先比**正式手勢**（一隻手舉直、高過頭頂，維持約 2 秒）綁定，然後手放下、
站著不動。綁定之後才有「目標距離」；綁定後進入建檔期，車子仍然不動。

    tools/robot/run_follow_car.sh --no-publish --max-seconds 10

跑完用這條算這一次的距離中位數。取綁定之後、手已經放下的時段，例如 4–10 s：

    python3 -c 'import csv,statistics,sys; a,b=float(sys.argv[2]),float(sys.argv[3]); rows=[r for r in csv.DictReader(open(sys.argv[1])) if r["distance_m"] and a <= float(r["t_rel_s"]) <= b]; print("%s–%s s：有目標的幀 %d，距離中位數 %s m，原始 Z 中位數 %s m" % (a, b, len(rows), round(statistics.median(float(r["distance_m"]) for r in rows), 3) if rows else None, round(statistics.median(float(r["depth_raw_m"]) for r in rows if r["depth_raw_m"]), 3) if rows else None))' "$B0_REC/car_<時間戳>/per_frame.csv" 4 10

四個距離都量完之後，把四個中位數依序（1.0、1.5、2.0、2.5 m）帶進這條檢查：

    python3 -c 'import sys; marks=[1.0,1.5,2.0,2.5]; d=[float(x) for x in sys.argv[1:5]]; off=[x-m for x,m in zip(d,marks)]; steps=[(d[i+1]-d[i])-(marks[i+1]-marks[i]) for i in range(3)]; print("偏移（量到 − 標記）", [round(o,3) for o in off]); print("相鄰差值誤差", [round(s,3) for s in steps]); ok_scale=all(abs(s)<=0.05 for s in steps); ok_spread=max(off)-min(off)<=0.08; ok_range=all(0.10<=o<=0.20 for o in off); bad=any(abs(o)>0.30 for o in off) or not ok_scale; print("比例（±0.05）", "過" if ok_scale else "不過", "｜偏移彼此相差", round(max(off)-min(off),3), "過" if ok_spread else "不過", "｜偏移在 +0.10～+0.20", "是" if ok_range else "否"); print("→ 停止後續測試，先檢查仰角與相機位置" if bad else "→ 可以繼續")' <1.0m 中位數> <1.5m> <2.0m> <2.5m>

**判準**：
- **比例**：每兩個相鄰距離之間，量到的差值和實際差值相差在 ±0.05 m 內。
- **偏移**：四個點的偏移（量到的中位數減標記）彼此相差 0.08 m 內，偏移本身預期在
  +0.10～+0.20 m。偏移是固定的原點差：腳尖踩標記，深度量到的是髖部前緣的身體表面。
  我們實測在 1.5 m 和 2.5 m 兩處都是 +0.13 m。
- **偏移超過 0.30 m，或比例不過**：停止後續測試，先檢查仰角（`CAMERA_PITCH_DEG`）與
  相機位置（`CAMERA_FORWARD_M`），改好再重量。

乾跑範例：1.64／2.63 是我們在 1.5／2.5 m 實際量到的中位數，1.13／2.13 是照同樣 +0.13 m 偏移**假設**的值。帶入 1.13 1.64 2.13 2.63 會印出：
`偏移 [0.13, 0.14, 0.13, 0.13]`、`相鄰差值誤差 [0.01, -0.01, 0.0]`、全部「過」。

## 5. 空跑：正負號、Ctrl+C、偏航校正（車不會動）

發布到一個**沒有人訂閱**的 topic，另開終端去看。guard 只訂閱 `/follow/cmd_vel`，
所以這些指令不會到達車子：

    # 終端 A（AGX，tmux）
    tools/robot/run_follow_car.sh --cmd-topic /follow/dry_cmd_vel --max-linear 0.10 --max-angular 0.5
    # 終端 B（AGX，tmux 另一個視窗；source ROS2、ROS_DOMAIN_ID=30 之後）
    ros2 topic echo /follow/dry_cmd_vel --csv | tee "$B0_REC/dry_echo.csv"

流程（另一個人看錶喊時間）：

1. 人在正前方 1.5 m 比正式手勢、原地慢慢轉一圈，等到建檔完成（約 6–12 s，這段時間全是零）。
2. 依序各站 **5 秒**：
   | 位置 | 預期（終端 B 與 per_frame.csv） |
   |---|---|
   | 正前方 2 m，**對準車身中線** | `linear.x` > 0、`angular.z` 接近 0（偏航校正用這一段） |
   | 2 m 偏**左**約 0.5 m | `angular.z` **> 0**（往左轉，REP-103 逆時針為正） |
   | 2 m 偏**右**約 0.5 m | `angular.z` **< 0** |
   | 正前方 1.2 m | `linear.x` = 0（不倒車），仍是 FOLLOWING |
   | 正前方 0.6 m | `linear.x` = 0，狀態 WAITING |
3. 人走出畫面，等 3 秒，終端 A 按 **Ctrl+C**；再停掉終端 B。

驗收：

    RUN=$(ls -d "$B0_REC"/car_* | tail -1)
    python3 tools/analysis/car_run_summary.py "$RUN" --timeline
    tail -5 "$B0_REC/dry_echo.csv"
    python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print("stop_signal", m.get("stop_signal"), "shutdown_errors", m.get("shutdown_errors"))' "$RUN/meta.json"

**判準**：
- summary 的第 1、3～7 項 PASS；第 8 項左右兩組 PASS（樣本不足時看 timeline 的方位角與 angular_z 同號）
- timeline 依序看得到五個站位：方位角約 0、正、負、0、0；`ang` 與方位角同號；1.2 m 與 0.6 m 兩段 `lin` 為 0，0.6 m 那段狀態是 WAITING
- **Ctrl+C**：終端 A exit 130；`dry_echo.csv` 最後 5 則全是 0；`stop_signal SIGINT`、`shutdown_errors []`

**偏航校正**：從 timeline 找出「正前方 2 m」那 5 秒，去掉頭尾各 1 秒，例如 31～34 s：

    python3 tools/analysis/car_run_summary.py "$RUN" --center-window 31 34

印出「建議 CAMERA_YAW_DEG = …」。`|建議值 − 本次值| < 2°` 時不用改；否則在 `car.env`
加上或修改 `export CAMERA_YAW_DEG=<建議值>`，**重跑一次第 5 步**確認中線那段的方位角
中位數落在 ±2° 內。四分位距大於 3° 代表那段人沒站穩或不在畫面裡，重錄那一段。

## 6. 吊輪測試（輪子離地）

把車架高，兩個驅動輪離地。guard 要在跑（第 2 步），preflight 要全過（第 3 步）。

    tools/robot/run_follow_car.sh --max-linear 0.10 --max-angular 0.5

| 測試 | 怎麼做 | 判準 |
|---|---|---|
| 轉向 | 綁定、轉一圈之後，人往左、往右移動 | 人在左：輪子讓車頭往左轉；人在右：往右 |
| 前進 | 人往後退到 2.5 m | 兩輪同向往前轉 |
| 靠近要停 | 人走近到 1.2 m 以內 | 輪子停 |
| Ctrl+C | 終端 A 按 Ctrl+C | **0.5 s 內**停（runner 送 5 次零），終端 A exit 130，`shutdown_errors` 為 `[]` |
| kill -9 | 重新啟動、進入跟隨後，另開終端 `pkill -9 -f "follow.runner"` | **1.5 s 內**停（guard 0.5 s 沒收到指令就送零）；guard 終端印 `forward -> zeroing` |
| AGX 斷網 | 重新啟動、進入跟隨後，**關掉無線路由器的電源**（或在 AGX 本機桌面、**不是透過 SSH**，執行 `nmcli radio wifi off`，測完 `nmcli radio wifi on`） | **1.5 s 內**停；guard 終端印 `forward -> zeroing` |

**任何一項不過就停下，不要進第 7 步。** AGX 斷網那一項，不要在 SSH 連線中關 AGX 的
WiFi：這台機器沒有接螢幕（CLAUDE.md 絕對禁止第 6 條）。

## 7. 牽引測試（地面，低速）

先做完第 0 步的行動電源 5 分鐘測試。輪子著地，在車頭綁一條繩子，由第二個人拉著，隨時可以拉住。

    tools/robot/run_follow_car.sh --max-linear 0.10 --max-angular 0.6

人以約 **0.1 m/s** 慢走（大約兩秒一小步）。依序做：直線慢走 3 m、停下、左轉、右轉、走近。
**判準**：
- 車子保持約 1.5–1.8 m 的距離跟著，不衝過頭。
- 人停下，車子在 3 秒內停。
- 牽繩的人完全不需要用力拉住。

## 8. 正式拍攝

    tools/robot/run_follow_car.sh --max-linear 0.20 --max-angular 0.8 --save-video

人以約 **0.2 m/s** 走，**邊走邊停**（走 3～4 步、停 2 秒，再走）。拍片腳本
（A 是被跟隨的人，B 是路人；另一個人手機錄影）：

| 順序 | 動作 | 畫面上要看到 |
|---|---|---|
| 1 | A 站在車前 1.5 m，比正式手勢 | 車不動 |
| 2 | A 原地慢慢轉一圈（約 8 秒） | 車不動（建檔期） |
| 3 | A 背對車子直線慢走，邊走邊停 | 車跟上，保持約 1.5–1.8 m；A 停車也停 |
| 4 | A 左轉（或繞過桌角） | 車跟著轉 |
| 5 | A 停下 | 車在 A 後方約 1.5 m 停住 |
| 6 | B 從 A 和車子**中間**橫向穿過 | 車停下，或繼續跟 A；**不能跟 B** |
| 7 | B 離開，A 繼續走 | 車繼續跟 A |

**判準**：第 6 步車子沒有跟 B 走。

結束一律按 Ctrl+C（runner 會送零），再關 guard，最後關 bringup。

看這一場的摘要：

    RUN=$(ls -d "$B0_REC"/car_* | tail -1)
    python3 tools/analysis/car_run_summary.py "$RUN" --timeline

## 9. runner 的 exit code

| exit | 意思 | 處理 |
|---|---|---|
| 0 | 正常結束（`--max-seconds` 到了或來源結束），收尾全部成功。**即時相機開始出幀之後若 2 s 收不到新幀，也當成來源結束、exit 0** | exit 0 但比預期早結束：看 per_frame.csv 最後一列的時間，檢查 USB 線 |
| 1 | `--ros2` 時主迴圈拋出未預期的例外：已送零、已寫檔 | 看終端的 traceback 與 meta.json 的 `error` |
| 2 | 參數錯誤（例如 `--max-linear` 超出範圍）、找不到 ReID 模型；`run_follow_car.sh` 的 car.env 錯誤也是 2 | 照錯誤訊息改 |
| 3 | 無法建立影像來源（相機沒認到、被別的程式占用） | 跑 preflight；確認沒有別的程式開著相機 |
| 4 | 相機串流開了，但第一幀在逾時內沒來（或錄影檔打不開） | 看錯誤訊息；跑 preflight，檢查 USB 線 |
| 5 | 彩色幀時間戳倒退 | 重新啟動；重複出現時記下來 |
| 6 | 無法建立 ROS2 node | 確認有 `source /opt/ros/humble/setup.bash` |
| 7 | 正常結束，但收尾有步驟失敗（例如送零失敗） | 看 meta.json 的 `shutdown_errors` |
| 130 | Ctrl+C（SIGINT）：已送 5 次零、已寫檔 | 正常的結束方式；`shutdown_errors` 應為 `[]` |
| 143 | SIGTERM（例如 `kill <pid>`）：與 Ctrl+C 相同的收尾 | 同上 |

被 Ctrl+C／SIGTERM 中斷時，即使收尾有步驟失敗也回 130／143，所以一律另外看 `shutdown_errors`。

## 10. 出問題時

| 狀況 | 先看哪裡 | 處理 |
|---|---|---|
| `run_follow_car.sh` exit 2，列出 `REPLACE_ME` | `tools/robot/car.env` | 照第 1 步量好填入 |
| preflight 有 FAIL | 該項的說明 | 照表處理，全過才啟動 runner |
| 車完全不動，meta.json 的 `ros2.stats.odom_gated` 很大 | `/odom` | 里程計過期時一律送零：`ros2 topic hz /odom` 確認 bringup 在跑 |
| 車完全不動，guard 終端一直是 `idle` | guard 有沒有收到 | `ros2 topic hz /follow/cmd_vel`；確認兩邊的 `ROS_DOMAIN_ID` 都是 30、在同一個網路 |
| echo 收到的則數遠少於 meta.json 的 `ros2.published` | WiFi | 確認 WiFi 省電已關（preflight 第 2 項）；在 AGX 本機 `ros2 topic hz` 對照 |
| 轉向相反 | 第 5 步的表 | 停止。檢查相機是否裝反，或 `CAMERA_LATERAL_M`／`CAMERA_YAW_DEG` 的正負號 |
| 人站在中線上車子還是一直往同一邊轉 | 第 5 步的偏航校正 | 用 `--center-window` 重估 `CAMERA_YAW_DEG` |
| 距離明顯偏差 | 第 4 步 | 重量仰角與相機位置 |
| 一直停在 ENROLLING | A 有沒有轉到背對相機 | 要收到 2 張背面才會提前完成；12 s 後會以 `ENROLL_INCOMPLETE` 進入跟隨 |
| 一直回到 IDLE | `per_frame.csv` 的 `events` 欄 | 看 `ENROLL_ABORT` 的原因（`target_missing`／`overlap`／`guard`） |
| AGX 在地面測試中重開機 | 電源 | 行動電源帶不動：回第 0 步 |
| 車子停不下來 | — | **直接抬起車子或拔 OpenCR 電源**，事後檢查 guard 是否在跑 |
