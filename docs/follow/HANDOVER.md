# 跟隨模組：從開機到跑起來

> 架構與已知限制先看 [README.md](README.md)；全部參數看 [FLAGS.md](FLAGS.md)；
> 每一步的細節、判準與安全順序（空跑、吊輪、牽繩）看 [docs/car_demo_runbook.md](../car_demo_runbook.md)。
> 展演用的設定檔是 `demo_avoid6_slow`。

## 0. 先知道的三件事

1. **相機外參要自己量。** `tools/robot/car.env` 裡是 `REPLACE_ME`，沒填好 `run_follow_car.sh` 會拒絕啟動（exit 2）。
   檔尾附了我們車上的參考值，只能當量測時的對照。量法見 runbook 第 1、4、5 步與 [docs/camera_remount.md](../camera_remount.md)。
2. **ROS domain**：實車一律 `ROS_DOMAIN_ID=30`（樹莓派與 Jetson 相同）；跑測試一律 `ROS_DOMAIN_ID=77`，避免測試的訊息跑到車上。
3. **Jetson 提議、樹莓派否決**：Jetson 發 `/follow/cmd_vel`，樹莓派上的 `cmd_vel_guard.py` 決定要不要轉給馬達。
   護欄沒開，車就不會動；護欄只用 `python3 ~/cmd_vel_guard.py` 開時**沒有光達保護**，要用部署腳本產生的啟動腳本。

## 1. 開機到跑起來

### 1-1 電源
Jetson 一律接牆上插座。行動電源在尖峰電流時可能直接斷電；要用行動電源前先照 runbook 第 0 步跑 300 秒測試。

### 1-2 部署護欄到樹莓派（第一次，或護欄程式有更新時）
```bash
RPI_HOST=ubuntu@<樹莓派 IP> tools/robot/deploy_guard.sh --dry-run   # 先看會做什麼
RPI_HOST=ubuntu@<樹莓派 IP> tools/robot/deploy_guard.sh             # 備份舊版、複製新版、比對 sha256、產生 ~/rpi_start_guard.sh
```
確認樹莓派上的版本：在樹莓派執行 `sha256sum ~/cmd_vel_guard.py ~/scan_mask_tool.py`，和 Jetson 上
`sha256sum tools/robot/cmd_vel_guard.py tools/robot/scan_mask_tool.py` 相同就是目前版本。

### 1-3 樹莓派（兩個終端）
```bash
source /opt/ros/humble/setup.bash
source ~/turtlebot3_ws/install/setup.bash
export ROS_DOMAIN_ID=30 TURTLEBOT3_MODEL=waffle_pi LDS_MODEL=LDS-01
# 終端 1
ros2 launch turtlebot3_bringup robot.launch.py
# 終端 2（rotate：路徑預測＋原地轉向防撞）
~/rpi_start_guard.sh rotate
```
- 樹莓派重開後 Wi-Fi 省電會恢復，可能變成單向通：`iw dev <Wi-Fi 介面> get power_save`（介面名用 `iw dev` 查），是 on 就關掉。
- 樹莓派開機後系統自動更新可能吃滿 CPU：`top` 看一下再開始。

### 1-4 Jetson
```bash
cd <repo 根目錄>
export B0_REC=<錄影輸出目錄> FOLLOW_ASSETS=~/follow_pipeline
tools/robot/session_start.sh                 # 環境檢查＋開 tmux（0 操作、1 護欄狀態、2 bag、3 tegrastats）
tools/robot/preflight.sh; echo "exit=$?"     # 每場開跑前；最後一行要 FAIL 0
```

### 1-5 開跑（在 tmux 視窗 0）
```bash
# 預設速度（設定檔內建 0.10 m/s／1.0 rad/s）
tools/robot/run_profile.sh demo_avoid6_slow

# 提高速度：後面的參數覆寫設定檔的速度上限
tools/robot/run_profile.sh demo_avoid6_slow --max-linear 0.22 --max-angular 1.0

# 要錄原始串流（約 4.2 GB/分鐘；磁碟剩不到 30 GB 會被拒）
RECORD_RAW=1 tools/robot/run_profile.sh demo_avoid6_slow
```
- **0.22 m/s 的已知風險**：盲繞時的直行段固定 3 秒、不隨速度調整，速度快時避障後容易卡在障礙物旁。
  路線上有障礙物要繞時，0.10 比較穩。
- 把 `--dry-run` 放在設定檔名前面（`run_profile.sh --dry-run demo_avoid6_slow`）只印指令不啟動。
- 結束：視窗 0 按 **Ctrl+C**（runner 送 5 次零速度後結束，exit 130 是正常的），再關樹莓派護欄、最後關 bringup；收工跑 `tools/robot/session_stop.sh`。

### 1-6 現場操作
站在車前 2–3 m、舉手約 2 秒 → 終端機印「已綁定」→ 原地慢慢轉一圈（6–12 秒）→ 印「建檔完成」→ 開始走。
建檔時畫面裡不要有別人；不要在車子 0.7 m 以內停留太久（相機只看得到下半身，10 秒沒認回會解除綁定，要重新舉手）。

## 2. 現場檢查清單

開工一次：
- [ ] Jetson 接牆上插座；樹莓派電池滿電
- [ ] 光達的掃描平面上沒有線材、支架（搬動、換電池後要重看）
- [ ] 相機支架沒被碰過（碰過就重量外參，runbook 第 1、4、5 步）
- [ ] 樹莓派：bringup 沒報錯；護欄用 `~/rpi_start_guard.sh rotate` 開；Wi-Fi 省電 off；CPU 沒被更新吃滿
- [ ] Jetson：`session_start.sh` 跑完、tmux 四個視窗都在
- [ ] 沒有別的程式占用 GPU：`docker ps`、`tegrastats`。商品辨識同時開時，跟隨約 14–15 fps（單獨跑約 19–20）
- [ ] 錄影空間：`df -h $B0_REC`

每一場：
- [ ] `tools/robot/preflight.sh` 最後一行 `FAIL 0`（`/cmd_vel` 的發布者要剛好 1 個：teleop 要關）
- [ ] 車前 2 m 淨空、旁邊有人可以抬車或拔 OpenCR 電源
- [ ] 每場的紀錄在 `$B0_REC/car_<時間戳>/`；摘要 `python3 tools/analysis/car_run_summary.py <目錄> --timeline`

## 3. 常見問題

| 現象 | 先看 |
|---|---|
| 車完全不動、護欄一直 idle | `ros2 topic hz /follow/cmd_vel`；兩邊 domain 都是 30；樹莓派 Wi-Fi 省電（runbook 第 10 節） |
| 車不動或一頓一頓，護欄報 side／memory 停 | 光達掃描平面裡有線材，或車子貼著柱子 |
| 避障後卡在障礙物旁、`no_admissible` 很久 | 速度是不是開到 0.22；改回 0.10 |
| 綁不上 | 手要舉滿 1 秒以上（手腕高過鼻子、手肘高過肩膀）；終端機有沒有印「已綁定」 |
| 放東西時跟丟、10 秒後解除綁定 | 人離車不到 0.7 m 時相機只看得到下半身；退後讓車看到上半身 |
| 跟丟後很久才認回 | 認回要連續 2 次外觀分數 ≥ 0.80 |
| 跟錯人 | 穿相似衣服的人站到原位、快步切入是已知限制，只靠外觀擋不住（[README.md](README.md) 第 6 節） |
| Jetson 突然斷電／重開 | 電源；讀 `/var/log/syslog` |
| ReID 分數全部怪怪的 | 載入的是不是 `models/osnet_x0_25_reid.onnx`（和 `.onnx.data` 要放在一起） |
| runner 的 exit code | 0／2／3／4／130 的意思見 runbook 第 9 節 |
| 車停不下來 | **直接抬起車子或拔 OpenCR 電源**，事後檢查護欄 |

## 4. 驗證

```bash
ROS_DOMAIN_ID=77 FOLLOW_ASSETS=~/follow_pipeline ./scripts/verify.sh
```
