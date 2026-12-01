# tools/robot：實車用的程式

    AGX：run_follow_car.sh → runner --live --ros2 ──/follow/cmd_vel──▶
    樹莓派：cmd_vel_guard.py ──/cmd_vel──▶ turtlebot3_node（bringup）──▶ OpenCR ──▶ 馬達

runner 不直接發布 `/cmd_vel`，而是發布 `/follow/cmd_vel`，由車上的 guard 轉發。
原因是 turtlebot3_node 沒有 cmd_vel 逾時：AGX 當機、runner 被 `kill -9`、WiFi 斷線時，
車子會一直維持最後一道指令。guard 跑在車上、和馬達同一台機器，不受 WiFi 影響。
完整的實車步驟見 `docs/car_demo_runbook.md`。

## cmd_vel_guard.py（在樹莓派上執行）

行為：
- 訂閱 `/follow/cmd_vel`，以 20 Hz 轉發到 `/cmd_vel`。轉發前夾限：線速度 0.22 m/s、角速度 1.2 rad/s
- 超過 0.5 s 沒收到新指令：連續送 1 s 零速度，然後**停止發布**，所以鍵盤遙控仍然可以用
- 從來沒收到過指令時，不發布任何東西
- Ctrl+C（SIGINT）或 SIGTERM：先送 5 次零速度再結束

只依賴 `rclpy` 與 `geometry_msgs`（ROS2 Humble 內建），不需要這個 repo 的其他檔案。

複製到樹莓派（在 AGX 上執行；IP 換成樹莓派實際的位址）：

    scp tools/robot/cmd_vel_guard.py ubuntu@<樹莓派 IP>:~/cmd_vel_guard.py

在樹莓派上，**另開一個終端**（bringup 在第一個終端）：

    source /opt/ros/humble/setup.bash
    source ~/turtlebot3_ws/install/setup.bash     # 樹莓派上 workspace 的實際路徑
    export ROS_DOMAIN_ID=30
    python3 ~/cmd_vel_guard.py

看到 `/follow/cmd_vel -> /cmd_vel，20 Hz，…` 那行就是在等指令。狀態改變時會印
`idle -> forward`、`forward -> zeroing`、`zeroing -> idle`。

結束 guard 時（Ctrl+C 或 SIGTERM）會先送 5 次零速度再結束（obstacle_r1 項目 A 已修正）。不過 guard 結束之後
就沒有人送零了，所以**結束 guard 之前，先確認 runner 已經停下、車子已經靜止**。

### 可選參數（預設值與不帶參數時完全相同）

| 參數 | 預設 | 說明 |
|---|---|---|
| `--max-linear` | 0.22 | 轉發前的線速度上限（m/s） |
| `--max-angular` | 1.2 | 轉發前的角速度上限（rad/s） |
| `--timeout-s` | 0.5 | 多久沒收到指令就開始送零（送零 1 s 後放手，這段長度不變） |
| `--log-file` | 不寫 | 記錄檔路徑（附加寫入，每列寫完就 flush） |

記錄檔兩種列（第二欄是 monotonic 秒數，第三欄是牆上時間 epoch 秒，方便和 AGX 的
`cmd_log.csv`、`per_frame.csv` 對時）：

    T 15129.485 1791215174.991 idle -> forward gap=0.019
    S 15130.835 1791215176.340 rx=9 fwd=20 clamped=9 zeros=0

- `T`：狀態轉換；`gap` 是距上一筆收到的指令幾秒（從未收到是 `none`）。
  `forward -> zeroing` 的 gap 約等於 `--timeout-s`，代表 AGX 那邊停了多久才被發現
- `S`：每 1 s 一列，這 1 s 內收到幾筆（rx）、轉發幾拍（fwd）、收到的指令裡被夾限幾筆
  （clamped）、送零幾拍（zeros）

不帶任何新參數時，夾限、逾時、送零、放手與啟動訊息的內容都和改動前相同。

### 部署新版本到樹莓派（使用者自己做）

1. 先停掉樹莓派上正在跑的 guard（**車子靜止、runner 已結束時才做**）。
2. 在 AGX 上複製新版（IP 換成實際位址；會覆蓋舊檔，想保留就先在樹莓派上
   `cp ~/cmd_vel_guard.py ~/cmd_vel_guard.py.bak`）：

       scp tools/robot/cmd_vel_guard.py ubuntu@<樹莓派 IP>:~/cmd_vel_guard.py

3. 在樹莓派上確認參數有被認得（不需要 ROS 環境，不會發布任何東西）：

       python3 ~/cmd_vel_guard.py --help

4. 照原本的方式啟動，加上記錄檔（每次一個新檔名比較好對）：

       python3 ~/cmd_vel_guard.py --log-file ~/guard_$(date +%Y%m%d_%H%M%S).log

5. 收車後把記錄檔拿回 AGX 的場次目錄旁邊（例如 `$B0_REC/car_<時間戳>/guard.log`）。

## car.env 與 run_follow_car.sh（在 AGX 上執行）

1. 量好相機外參，填進 `tools/robot/car.env`（定義寫在檔案裡；`CAMERA_YAW_DEG` 沒有那一行時視為 0）。
   任何一個還是 `REPLACE_ME`，啟動腳本就拒絕執行（exit 2）。**不要把填好的值 commit**，
   除非組內確認這就是車上的安裝。
2. 啟動（其餘參數原樣交給 runner）：

       tools/robot/run_follow_car.sh --max-linear 0.10 --max-angular 0.5

   腳本會 source `/opt/ros/humble/setup.bash` 與 `car.env`（`ROS_DOMAIN_ID=30`、
   `CONTROL_MODE=direct`、`FOLLOW_ASSETS`），把 pyrealsense2 加進 `PYTHONPATH`，
   輸出寫到 `$B0_REC/car_<時間戳>/`。`FOLLOW_CAR_DRY_RUN=1` 只印出指令不執行。

## 三個階段的建議上限

`--max-linear`／`--max-angular` 只能比 config 的上限（0.22 m/s、1.2 rad/s）低。

| 階段 | 參數 | 目的 |
|---|---|---|
| 吊輪（輪子離地） | `--max-linear 0.10 --max-angular 0.5` | 確認轉向正負號、停止條件、各種斷線都會停 |
| 牽繩（人手拉著車） | `--max-linear 0.10 --max-angular 0.6` | 地面上低速跟隨，隨時可以拉住 |
| 完整情境 | `--max-linear 0.22 --max-angular 0.8` | 展示與拍片 |

每個階段都可以先加 `--no-publish` 空跑：照常收 `/odom`、照常計算並寫 `per_frame.csv`，
但完全不發布速度指令。

## 相機改裝校正工具（步驟見 `docs/camera_remount.md`）

- `python3 tools/analysis/camera_mount_check.py --height H --pitch P [--forward F --lateral L --yaw Y] [--from-env]`：純計算可視範圍、車上遮擋與外參敏感度，不開相機。
- `python3 tools/robot/mount_snapshot.py [--wall --wall-dist-m D] [--from-files DIR] [--frames N]`：拍一次檢查邊緣遮擋，對牆量俯仰、偏航與前後，只印不寫 car.env。
- `tools/robot/run_follow_car.sh --dry-cmd --cmd-log --save-video`：乾跑，速度指令改發到 `/follow/dry_cmd_vel`，不會送到底盤；開車前的檢查用 `tools/robot/preflight.sh --dry-cmd`。（`FOLLOW_CAR_DRY_RUN=1` 不同：只印指令，連 runner 都不啟動。）
- `python3 tools/analysis/camera_bearing_check.py RUN_DIR --expect "2.0,1.2,1.5L,1.5R,0.9"`：由乾跑場次切站定段，算偏航與左右修正、逐項判定。
- `python3 scan_mask_tool.py [--front-warn-deg 35]`（在樹莓派上）：多列持續無效區間；近距離遮罩或無效區間落在前方就警告。無效區間不併入 `--scan-mask`。
