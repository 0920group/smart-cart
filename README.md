# Smart Cart v1 — AI 智慧購物車：自動結帳＋自動跟隨

**中文** | [English](README.en.md)

> 一台會自己結帳、也會自己跟著你走的購物車。畢業專題的第一個可執行版本，在 NVIDIA Jetson AGX Orin 上執行。
>
> - **自動結帳**：放進籃子的商品由相機辨識，自動加入網頁上的購物車，顧客在網頁上直接結帳，不用收銀員。
> - **自動跟隨**：顧客舉手，購物車就記住他的樣子，跟在他身後走；途中遇到障礙會繞開，認不準是誰就寧可停下來。
>
> 兩項功能共用同一台 Jetson，各自獨立運作：第 1 部分是結帳，第 2 部分是跟隨。

| 內容 | 位置 |
|---|---|
| 程式、設定、文件、商品參考照 | 這個 repo |
| 模型權重（YOLO、DINOv2、OSNet）、商品特徵庫 | [Releases → v1.0](../../releases/tag/v1.0) 的附件 |

---

## 0. 需要的環境

下表是我們實際使用的環境。**版本不同時，TensorRT engine（`.engine`）一定要重新匯出**（見 1-7）；其他部分通常可以直接用。

| 項目 | 我們的版本 |
|---|---|
| 主機 | NVIDIA Jetson AGX Orin（aarch64） |
| 系統 | Ubuntu 22.04、JetPack 6（L4T R36.4.x）、TensorRT 10.3.0 |
| Docker | Docker Engine＋Docker Compose v2＋NVIDIA Container Runtime（JetPack 內附） |
| 結帳相機 | Logitech StreamCam（USB，1280×720@30 MJPG）。其他 UVC 相機也能用，但辨識參數是用這台校正的 |
| 跟隨 | Intel RealSense D435、TurtleBot3 Waffle Pi（樹莓派、LDS-01 光達）、ROS 2 Humble |

磁碟：clone 加上權重約 0.6 GB。第一次 `docker compose build` 會下載 vision 的 base image，大小在 10 GB 以上，建議放在 NVMe。

---

## 1. 結帳購物

### 1-1 架設相機和籃子

辨識參數和籃子範圍（ROI）都是在下面這個架設下校正的。**照著架設，結果才會接近我們量到的數字。**

- 相機斜著往下拍籃子：鏡頭離桌面 **34.2 cm**，到籃框近端的水平距離 **12 cm**，光軸和垂直方向夾 **50°**
- 鐵網籃，籃底墊一塊**白板**
- 參考畫面：[docs/setup/ref_basket_white.png](docs/setup/ref_basket_white.png)。籃框要完整入鏡、左右置中，近端籃框貼近畫面下緣
- 相機和籃子都用膠帶固定。**籃子一偏移，辨識結果就會跟著出錯**
- 光線：籃子上有反光亮點的區域會認不出來，加一盞檯燈打光通常就能解決

### 1-2 下載程式和權重

```bash
git clone https://github.com/0920group/smart-cart.git smart-cart
cd smart-cart

# 下載 Release 附件（沒有 gh 指令的話，到 Releases 頁面手動下載這兩個檔案，放到這個目錄）
gh release download v1.0 -p 'checkout_models_v1.tar' -p 'SHA256SUMS'
sha256sum -c SHA256SUMS --ignore-missing      # 要看到 checkout_models_v1.tar: OK

tar -xf checkout_models_v1.tar                # 會解到 models/ 和 artifacts/features/
```

解開後應該有這些檔案：

| 檔案 | 用途 |
|---|---|
| `models/pt/basket_seg_s_v4_resplit_best.engine` | 商品與手部的分割偵測（YOLO，TensorRT 10.3.0 FP16）。**實際執行用的是這個** |
| `models/pt/basket_seg_s_v4_resplit_best.pt`、`.onnx` | 同一個模型的來源檔，重新匯出 engine 時用 |
| `models/onnx/dinov2_base_head_run2_cap025_ep10.onnx` | 商品外觀特徵（DINOv2-base 加上我們訓練的特徵層） |
| `artifacts/features/features.pkl` | 商品特徵庫：19 類、338 張參考照，由 `products/` 建出來 |

### 1-3 設定 `.env`

```bash
cp .env.example .env
python3 -c "import secrets; print(secrets.token_hex(32))"   # 跑兩次，分別填進 SECRET_KEY 和 AI_TOKEN
ls -l /dev/v4l/by-id/                                      # 找結帳相機
nano .env
```

| 變數 | 填什麼 |
|---|---|
| `SECRET_KEY` | 一個隨機長字串（網頁登入用） |
| `AI_TOKEN` | 另一個隨機長字串。網頁對區網開放，沒設的話，區網裡任何人都能往購物車塞商品 |
| `CHECKOUT_CAMERA` | `/dev/v4l/by-id/` 底下結帳相機**結尾是 `-video-index0`** 的完整路徑。用 by-id 路徑，換插入順序或重開機都不會拿錯相機 |

### 1-4 啟動

```bash
docker compose up -d --build       # 第一次要建 image，比較久
docker compose ps                  # web 要顯示 healthy，vision 要顯示 running
docker compose logs -f vision      # 看到持續輸出、沒有錯誤就好（Ctrl+C 只離開 log，不會停止程式）
```

兩個容器都設了 `restart: unless-stopped`，Jetson 重開機後會自己起來。

| 網址 | 內容 |
|---|---|
| `http://<jetson-ip>:8090/` | 購物車網頁（登入、購物車、結帳） |
| `http://<jetson-ip>:8080/` | 辨識畫面（偵測框、辨識結果） |

`<jetson-ip>` 用 `hostname -I` 查。同一個區網裡的電腦、手機都能開。

### 1-5 使用購物車

1. 打開 `http://<jetson-ip>:8090/`，**註冊一個帳號**。資料庫裡**第一個註冊的帳號會自動成為管理員**，可以開 `/admin` 看商品、使用者和辨識紀錄
2. 登入後會進到購物車畫面，右邊的小視窗是即時辨識畫面
3. **一件一件**把商品放進籃子。手離開後大約 1 秒，商品會出現在購物車裡
4. 認不出來時會跳「無法辨識」提示，可以從清單手動選商品，或按「不是商品，忽略」
5. 把商品拿出籃子時會跳取出提示，確認後就從購物車移除
6. 按「結帳」完成訂單；不想買可以按「不購買，離開」

**操作規則（照著做比較不會出錯）：**

- 一次最多放 3 件。前一件出現在網頁上（或跳出提示）之後，才放下一件
- 不要疊放，也不要擋住其他商品；瓶裝水平躺著放
- 結帳後先把籃子裡的商品全部拿出來，**等 30 秒再讓下一位登入**。結帳後拿出商品時如果有誤認，那筆會留在重送佇列，30 秒後才過期，太早登入會被加進下一位的購物車
- 帳號留著沒結帳的購物車，下次登入會接回來。開放給別人使用前，先把這些購物車清空

商品名稱與價格在 `seed_products.py`，web 啟動時會補上資料庫裡缺少的商品。

**已知限制**：不是每一件都能自動認出來（認不出來時會跳提示讓顧客手動選）；商品庫以外的東西也有可能被誤加，結帳前請顧客確認購物車。

### 1-6 常用操作

```bash
docker compose restart vision       # 改了 config.yaml 之後重啟辨識（程式從 repo 目錄掛進容器，不用重建 image）
docker compose stop vision          # 停止辨識、讓出相機（對位、錄影前）
docker compose down                 # 全部停止；購物車資料存在 volume cart-data，不會消失
```

**相機對位**（籃子或相機移動過之後）：先停 vision，再開紅線預覽，把籃框對到紅線上。

```bash
docker compose stop vision
python3 tools/camera_align.py serve --ref docs/setup/ref_basket_white.png   # 瀏覽器開 http://<jetson-ip>:8092/
# 對好後按 Ctrl+C，再 docker compose start vision
```

宿主機要裝 `python3-opencv` 和 `numpy`。籃子和我們的不同，或架設差很多時，要重新校正籃子範圍：用 `tools/calibrate_roi.py`，步驟見 [docs/setup/CALIBRATION.md](docs/setup/CALIBRATION.md)。

### 1-7 JetPack／TensorRT 版本不同時：重新匯出 engine

`.engine` 綁定 TensorRT 版本和 GPU。如果 log 裡出現 engine 載入失敗，或你的 TensorRT 不是 10.3.0，就在 vision 容器裡從 `.pt` 重新匯出（約 5–10 分鐘）：

```bash
docker compose stop vision
cp models/pt/basket_seg_s_v4_resplit_best.engine models/pt/basket_seg_s_v4_resplit_best.engine.bak
docker compose run --rm --no-deps vision \
  yolo export model=models/pt/basket_seg_s_v4_resplit_best.pt format=engine half=True imgsz=640 device=0
docker compose start vision
```

vision 的 base image 是 `ultralytics/ultralytics:latest-jetson-jetpack6`，這是會變動的 tag。日後重建 image 時拿到的 TensorRT 版本可能不同，到時候也要重新匯出。

### 1-8 加新商品

1. 在 `products/<英文名稱>/` 放 15–30 張去背、白底的參考照（格式照現有的資料夾）
2. 在 `seed_products.py` 加上名稱和價格
3. 重建特徵庫：
   ```bash
   docker compose stop vision
   docker compose run --rm --no-deps vision python3 main.py --build-library \
     --weights models/pt/basket_seg_s_v4_resplit_best.engine --source 0 --no-show
   # 印出特徵庫建好、開始處理畫面之後，按 Ctrl+C
   ```
4. `docker compose up -d --build web`，再 `docker compose start vision`

**不要直接放帶籃子背景的現場照片。** 我們試過，這種照片會把其他商品「吸」過去，整體正確率反而下降。

### 1-9 不接相機試網頁

```bash
# simulate.py 不會帶 AI_TOKEN：只在自己的電腦上試時，先把 .env 的 AI_TOKEN 留空
docker compose up -d web
pip install "python-socketio[client]"
SMART_CART_SERVER=http://127.0.0.1:8090 python3 simulate.py   # 模擬辨識訊號，登入中的購物車會自己加商品
```

### 1-10 問題排除

| 狀況 | 先看 |
|---|---|
| `docker compose up` 顯示「請在 .env 設定 CHECKOUT_CAMERA」 | `.env` 沒設，或相機沒插上（by-id 路徑不存在） |
| vision 一直重啟 | `docker compose logs vision`：模型檔不在（沒解壓 Release 附件）、engine 版本不合（見 1-7）、相機被別的程式占用 |
| 網頁打得開，但商品不會加進購物車 | 有沒有先登入；辨識畫面（8080）有沒有出現框；`AI_TOKEN` 兩邊要相同（用同一個 `.env` 就會相同） |
| 一直認不出來、跳無法辨識 | 光線（反光、太暗）、籃子有沒有偏移（見 1-6 相機對位）、商品在不在商品庫裡 |
| 一登入購物車就有東西 | 上次沒結帳的購物車；或結帳後不到 30 秒就登入 |

---

## 2. 自動跟隨

顧客不用推車：舉手讓購物車認得你，它就會跟在你身後，你停它就停。

- **舉手綁定**：站在車前舉手約 2 秒，車子鎖定這個人；原地轉一圈，記下正面和背面的樣子
- **認人，不是認位置**：用外觀特徵（ReID）定期核對跟的還是不是同一個人；被擋住或走出畫面之後，要外觀夠像、而且和旁人分得開才會重新認回
- **避障**：用光達看前方，遇到障礙物會選一條繞得過去、又能繼續看到人的路線；真的沒路時短暫盲繞，再回頭找人
- **安全優先**：車上的樹莓派有獨立的護欄程式，Jetson 當機、網路斷線或前方太近時直接停車；分不清是誰時寧可停下，**跟丟可以接受，跟錯人不行**

硬體：Intel RealSense D435 深度相機＋TurtleBot3 Waffle Pi（樹莓派、LDS-01 光達），ROS 2 Humble。

跟隨管線直接在 Jetson 宿主機上跑，不用 Docker。速度指令經 ROS 2 送到車上的樹莓派，由樹莓派上的護欄決定要不要轉給馬達。**車子會動。上地面之前，先讀完 [docs/car_demo_runbook.md](docs/car_demo_runbook.md) 的安全步驟（空跑 → 吊輪 → 牽繩）。**

### 2-1 Jetson 宿主機環境

| 項目 | 我們的版本 |
|---|---|
| ROS 2 | Humble（`/opt/ros/humble`） |
| Python 套件 | torch 2.11.0、ultralytics 8.4.49、onnxruntime 1.23.2、numpy 2.2.6、OpenCV 4.13.0 |
| pyrealsense2 | 2.58.2，從 [librealsense](https://github.com/IntelRealSense/librealsense) `v2.58.2` 自行編譯：`-DBUILD_PYTHON_BINDINGS=ON -DFORCE_RSUSB_BACKEND=ON -DBUILD_WITH_CUDA=OFF -DCMAKE_BUILD_TYPE=Release`（在 ARM 上要編好幾個小時） |

### 2-2 下載跟隨用的模型

```bash
gh release download v1.0 -p 'follow_assets_v1.tar' -p 'SHA256SUMS'
sha256sum -c SHA256SUMS --ignore-missing
mkdir -p ~/follow_pipeline && tar -xf follow_assets_v1.tar -C ~/follow_pipeline
export FOLLOW_ASSETS=~/follow_pipeline
```

內容：
- `yolo26n-pose.engine`：人體關鍵點偵測（TensorRT 10.3.0），來源檔是 `yolo26n-pose.pt`
- `models/osnet_x0_25_reid.onnx`＋`.onnx.data`：ReID 外觀分數，**這兩個檔案要放在一起**

TensorRT 版本不同時重新匯出：`yolo export model=yolo26n-pose.pt format=engine half=True imgsz=640 device=0`。

### 2-3 設定與啟動

1. 量相機外參，填進 `tools/robot/car.env`。裡面還是 `REPLACE_ME` 時，啟動腳本會拒絕執行。檔尾附了我們車上的參考值，**不能直接照抄**。量法見 [docs/car_demo_runbook.md](docs/car_demo_runbook.md) 第 1、4、5 步和 [docs/camera_remount.md](docs/camera_remount.md)
2. 樹莓派：部署護欄（`tools/robot/deploy_guard.sh`，先加 `--dry-run` 看一次），再開 bringup 和護欄
3. Jetson：

```bash
export FOLLOW_ASSETS=~/follow_pipeline B0_REC=<錄影輸出目錄>
# 路徑和我們不同時，另外設：LIBREALSENSE_PY=<librealsense>/build/Release、FOLLOW_DETECTOR=<engine 路徑>
tools/robot/session_start.sh                    # 檢查環境、開 tmux
tools/robot/preflight.sh; echo "exit=$?"        # 最後一行要是 FAIL 0
tools/robot/run_profile.sh demo_avoid6_slow     # 展演用的設定（0.10 m/s）
```

4. 站在車前 2–3 m，舉手約 2 秒 → 終端機印「已綁定」→ 原地慢慢轉一圈 → 印「建檔完成」→ 開始走

延伸文件：
- 交接步驟、現場檢查清單、常見問題：[docs/follow/HANDOVER.md](docs/follow/HANDOVER.md)
- 架構與已知限制：[docs/follow/README.md](docs/follow/README.md)
- 全部參數：[docs/follow/FLAGS.md](docs/follow/FLAGS.md)

不接車也能試：`BIND_RULE=r0 ENROLL_PHASE=0 python3 -m follow.pipeline --demo`（不需要相機、模型或 ROS）。

**核心原則：跟丟可以接受，跟錯人不行。** 衣服相似的人站到原本的位置、或快步切入時，仍然可能跟錯人（見 [docs/follow/README.md](docs/follow/README.md) 第 6 節）。

---

## 3. 測試

```bash
./scripts/verify.sh                                     # 需要 pytest；要在 clone 下來的 git 目錄裡跑
FOLLOW_ASSETS=~/follow_pipeline ./scripts/verify.sh     # 加跑 ReID 測試
```

有些測試需要我們的錄影檔，或要比對舊版 commit。沒有這些檔案時會顯示 skipped，這是正常的。

## 4. 專案結構

```
app.py, db/, repositories/, templates/, static/   網頁後端與前端（Flask＋Socket.IO＋SQLite）
main.py, recognition/, config.yaml                 結帳辨識（YOLO 分割 → 追蹤 → 放置判斷 → DINOv2 特徵 → 特徵庫比對 → 投票）
products/, seed_products.py                        商品參考照、商品名稱與價格
follow/, tools/robot/, docs/follow/                跟隨管線、實車腳本、樹莓派護欄、文件
tools/, scripts/                                   對位、校正、環境檢查、測試入口
docker-compose.yml, Dockerfile.*, .env.example     部署
tests/                                             單元與流程測試
```

每個辨識參數的作用寫在 `config.yaml` 的註解裡；相機對位與籃子範圍校正見 [docs/setup/CALIBRATION.md](docs/setup/CALIBRATION.md)。

## 5. 授權與資料來源

Copyright © 2026 0920group

本專案採**分層授權**：

| 內容 | 授權 | 能不能商用 |
|---|---|---|
| 程式碼、YOLO 模型權重（`models/pt/`、跟隨用的 `yolo26n-pose`） | [AGPL-3.0](LICENSE) | AGPL 允許，但改過的版本（包括架成網路服務）必須公開原始碼 |
| 商品參考照（`products/`，我們自己拍攝）、文件、特徵層權重、商品特徵庫 | [CC BY-NC-SA 4.0](LICENSE-DATA.md) | **不行，只能用於學術、研究、教育** |

程式碼和 YOLO 權重建立在 Ultralytics（AGPL-3.0）之上，AGPL 不允許再加上非商業限制，所以這兩項維持 AGPL；
辨識真正依賴的商品參考照、特徵層權重和特徵庫，限非商業使用。詳見 [LICENSE-DATA.md](LICENSE-DATA.md)。

**模型與訓練資料的來源：**

| 項目 | 來源 | 授權／條款 |
|---|---|---|
| YOLO 商品與手部分割模型 | 我們自己拍攝、標註的照片，以 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 訓練 | AGPL-3.0 |
| DINOv2-base 主幹 | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 |
| 特徵層訓練資料 | [RPC](https://rpc-dataset.github.io)（194 類） | 學術用途免費，其他用途須聯絡原作者 |
| 〃 | [Fruits-360](https://github.com/fruits-360)（80 類） | CC BY-SA 4.0（舊版為 MIT） |
| 〃 | [AI City Challenge 2022 Track 4](https://www.aicitychallenge.org/)（116 類） | 依主辦單位的資料使用條款（研究用途） |
| 人體關鍵點 `yolo26n-pose` | Ultralytics 官方權重 | AGPL-3.0 |
| ReID `osnet_x0_25` | [deep-person-reid / torchreid](https://github.com/KaiyangZhou/deep-person-reid)，MSMT17 預訓練 | 程式 MIT；MSMT17 僅限研究用途 |
| pyrealsense2 | [librealsense](https://github.com/IntelRealSense/librealsense) | Apache-2.0 |

特徵層的訓練資料含「僅限學術用途」的資料集，這也是特徵層權重限非商業使用的原因之一。

商品包裝、商標與品牌名稱屬於各品牌所有者；照片只用於辨識研究，不代表任何品牌授權或背書。
網頁介面的商品小圖（`static/images/`）版權屬於原權利人，不在上述授權範圍內。
