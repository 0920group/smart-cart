# 跟隨模組：10 分鐘看懂

購物車用一台往上看的深度相機認出「舉手的那個人」，記住他的樣子，然後跟在他後面；途中遇到障礙會繞，分不清是誰就停。
核心原則：**跟丟可以接受，跟錯人不行。**

展演設定檔是 `demo_avoid6_slow`。旗標說明見 [FLAGS.md](FLAGS.md)；從開機到跑起來見 [HANDOVER.md](HANDOVER.md)。

## 1. 系統架構

```mermaid
flowchart LR
  subgraph AGX["Jetson AGX Orin：python3 -m follow.runner --live --ros2"]
    CAM["RealSense D435<br/>720p 彩色＋深度"] --> PER["perception.py<br/>YOLO-pose＋BoT-SORT"]
    CAM --> DEP["depth.py<br/>每人距離"]
    PER --> PIPE["pipeline.py"]
    DEP --> PIPE
    PIPE --> SM["state_machine.py<br/>IDLE→ENROLLING→FOLLOWING⇄WAITING→LOST"]
    SM --- REID["reid.py<br/>外觀分數（OSNet）"]
    SM --- PG["guards.py<br/>物理一致性"]
    SM --- RG["reacq_guard.py<br/>找回與綁定修正"]
    PIPE --> CTRL["control.py<br/>P 控制＋加速度上限"]
    PIPE --> AV["local_planner.py／blind.py／search.py<br/>避障、盲繞、尋人"]
    CTRL --> BR["ros2/bridge.py<br/>夾限、看門狗、結束送零"]
    AV --> BR
  end
  subgraph RPI["樹莓派（車上）"]
    G["tools/robot/cmd_vel_guard.py<br/>逾時送零＋光達近距離保護"] --> TB["turtlebot3_node → 馬達"]
    L["/scan 光達"] --> G
  end
  BR -- "/follow/cmd_vel" --> G
  L -- "/scan" --> AV
  TB -- "/odom" --> PIPE
  G -- "/cmd_vel_guard/status" --> PIPE
```

**分層原則**：AGX 提議速度，樹莓派上的護欄有最後否決權。護欄和馬達在同一台機器，WiFi 斷線或 AGX 當機時由它送零
（turtlebot3_node 自己沒有逾時）。

## 2. 一幀資料怎麼走

1. 相機給對齊好的彩色＋深度；`perception.py` 找出每個人（框、17 個關鍵點、追蹤編號），`depth.py` 量每人距離，`runner.py` 用外參換成車體座標的距離與方位。
2. `guards.py` 檢查每個人的位移像不像人在走；跟隨對象可疑就判跟丟。
3. `state_machine.py` 決定狀態：
   - **IDLE**：等人舉手（手腕高過鼻子、手肘高過肩，累計 1 秒）。只有這個狀態讀手勢。
   - **ENROLLING**：車不動，本人原地轉一圈（6–12 秒），收正面與背面的外觀。
   - **FOLLOWING／WAITING**：跟隨／太近原地等待；每 1.5 秒核對一次外觀（門檻 0.75）。
   - **LOST**：停車。要連續 2 次 ≥ 0.80、和第二名差 ≥ 0.05、距離有效，而且不是「曾和本人同時出現過的人」才認回；10 秒沒認回就解除綁定。
4. `control.py` 算速度；`local_planner.py` 需要時改成繞行弧線，仍讓本人留在畫面裡；真的沒有路才進盲繞（短暫看不到人）。
5. `ros2/bridge.py` 夾限後發布到 `/follow/cmd_vel`；樹莓派護欄再檢查一次才轉給馬達。

## 3. 主要檔案

| 檔案 | 做什麼 |
|---|---|
| `follow/runner.py` | 執行入口：組裝、影像來源、紀錄、收尾（錄影檔與即時相機走同一條路） |
| `follow/pipeline.py` | 每幀的順序：狀態機 → 控制 → 避障／盲繞／尋人 |
| `follow/state_machine.py` | 狀態與身分決策（綁定、核對、跟丟、找回） |
| `follow/config.py` | 全部參數（見 FLAGS.md） |
| `follow/reid.py`、`reacq_guard.py` | 外觀分數與外觀庫；找回證據、同框排除、綁定容錯 |
| `follow/local_planner.py`、`blind.py`、`search.py`、`search_center.py`、`swept_geom.py` | 避障第一、二層與尋人；`swept_geom.py` 是護欄幾何的移植版，有測試比對兩邊一致 |
| `follow/ros2/` | `runner_link.py`（rclpy）、`bridge.py`（發布安全）；`node.py` 是早期版本，沒有部署 |
| `tools/robot/` | 實車腳本、設定檔、樹莓派護欄 |
| `tools/analysis/` | 實車紀錄摘要（`car_run_summary.py`）與相機外參檢查工具，不在車上執行 |
| `follow/los.py`、`lost_continue.py`、`unstick.py`、`lidar_track.py`、`tierb.py` | 不再使用或實驗中的功能，展演設定檔不開（程式保留，預設關閉） |

## 4. 怎麼跑 demo_avoid6_slow

需要：Jetson AGX Orin（JetPack 6）、ROS 2 Humble、D435、TurtleBot3 Waffle Pi。機器上實際的版本：Python 3.10、torch 2.11.0、ultralytics 8.4.49、onnxruntime 1.23.2、numpy 2.2.6、OpenCV 4.13.0、pyrealsense2 2.58.2（自行編譯）。跟隨模組目前**沒有**專屬的 requirements 檔；模型在 `FOLLOW_ASSETS`，不進版控。

```bash
# 樹莓派：終端 1 bringup、終端 2 護欄（部署見 tools/robot/deploy_guard.sh；rotate 才有原地轉防撞）
ros2 launch turtlebot3_bringup robot.launch.py
~/rpi_start_guard.sh rotate

# AGX（相機外參先填 tools/robot/car.env，量法見 docs/car_demo_runbook.md 第 1 步）
export B0_REC=<錄影目錄> FOLLOW_ASSETS=<資產目錄>
tools/robot/session_start.sh                 # preflight、開 tmux
tools/robot/run_profile.sh demo_avoid6_slow  # 加 RECORD_RAW=1 才錄原始串流
tools/robot/session_stop.sh
```
現場：站在車前 2–3 m、舉手滿 2 秒 → 終端機印「已綁定」→ 原地慢慢轉一圈 → 印「建檔完成」→ 開始走。建檔時畫面裡不要有別人。完整步驟與安全順序（先空跑、吊輪、牽繩）見 [docs/car_demo_runbook.md](../car_demo_runbook.md)。

不用車、只有錄影檔也能跑同一條管線：
```bash
python3 -m follow.runner --bag <raw.db3> --out-dir out/ --detector <yolo26n-pose.engine>
BIND_RULE=r0 ENROLL_PHASE=0 python3 -m follow.pipeline --demo  # 不需要相機、模型、ROS
```

## 5. 怎麼驗證

```bash
ROS_DOMAIN_ID=77 FOLLOW_ASSETS=<資產目錄> ./scripts/verify.sh
```
- 沒設 `FOLLOW_ASSETS` 時，4 個 ReID 測試會跳過並印出原因；`--strict` 會改成失敗。少數測試還需要 rclpy、GStreamer 或完整 git 歷史，缺了也會跳過並印原因。
- 覆蓋率：`follow/` 87%，`state_machine.py` 96%，`bridge.py` 96%。`perception.py` 25%（單元測試不載入真的模型）；`runner_link.py` 是在子行程裡測，工具量不到（顯示 0%）。

## 6. 已知限制

| 限制 | 現況 |
|---|---|
| 站位型 | 本人離開、穿相似衣服的人站到原位會跟錯；純外觀沒有解 |
| 追蹤編號轉移 | 快步貼近切入時編號會接到別人身上，和處理幀率有關 |
| 光達盲區 | 左前方約 9–52° 被配件遮住；車身後段看不到 |
| 近身 | 人在 0.7 m 內只剩下半身，會跟丟；滿 10 秒解除綁定 |
| 算力共用 | 和商品辨識同時開，跟隨 19–20 → 約 14.6 fps |
| 找回距離 | 展演設定檔沒有上限（`REACQ_MAX_M=99`），遠距誤認只有離線資料 |
| 指令檢查 | 夾限沒有檢查 NaN；光達整圈無效讀值會當成沒有障礙 |
| 樣本 | 實車主要是一位本人、一到兩位幫手，同一個場地 |
