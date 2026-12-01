# 相機對位與籃子範圍（ROI）校正

## 相機對位

籃子或相機移動過之後，用 `tools/camera_align.py` 對位。它把參考畫面的邊緣畫成紅線，疊在即時畫面上，
用瀏覽器邊看邊調，調到籃子和紅線的籃框重合為止。

```bash
docker compose stop vision            # 對位工具要用相機，先停辨識
python3 tools/camera_align.py serve --ref docs/setup/ref_basket_white.png
```

- 瀏覽器開 `http://<jetson-ip>:8092/`。上方連結切換 `edge`（紅線，預設）、`blend`（半透明疊圖）、`raw`（只有參考線）。
- 參考線：**紅線**＝參考畫面的邊緣；**綠線**＝畫面中心；**橘線**＝左右建議邊界（`--margin`，預設 150 px）；
  **紫線**＝參考畫面的近端籃框高度（`--near-rim-y`，不給就不畫）。
- **以籃框為準**。背景物常被挪動，背景對不上不代表相機歪了。
- `--ref` 可以是圖片，也可以是影片（取第一幀）。
- **執行期間占著相機**：前景執行按 Ctrl+C 停止；背景執行用 `kill <pid>`（背景執行時 SIGINT 會被 shell 忽略）。
- 對位完成、確定之後不再動，可以拍一張當下一次的參考：
  `python3 tools/camera_align.py snap --out <路徑>/ref_<日期>.png`。拍之前再看一次紅線，擺放其他東西時很容易碰歪籃子。
- 畫面對上之後，仍要用尺確認架設數字：鏡頭離桌面 34.2 cm、到籃框近端水平 12 cm、正對籃子長邊中點。

完成後 `docker compose start vision`。

## 籃子範圍（ROI）校正

放置判斷要知道畫面上哪裡是**籃框**、哪裡是**籃底**。用 `tools/calibrate_roi.py` 點 8 個點，
結果寫進 `config.yaml` 的 `basket_roi`。**籃子和我們的不同，或相機架設差很多時要重做。**

Jetson 沒有螢幕時分兩段：在 Jetson 上拍參考畫面，在有螢幕的電腦上點。

**1. 擷取參考畫面**（Jetson；籃子要空的、畫面裡不要有人）

```bash
docker compose stop vision
python3 tools/calibrate_roi.py capture \
  --device /dev/v4l/by-id/<結帳相機>-video-index0 \
  --out roi/ref_<日期>.png --stream-port 8091
```

- `--stream-port` 會開預覽，用瀏覽器看 `http://<jetson-ip>:8091/` 確認畫面，再回終端機按 Enter 拍照。
  8090 是購物車網頁，不要用。不開預覽的話，會等自動曝光收斂 3 秒後直接拍。
- 會另外寫一份同名的 `.json`（裝置、解析度、時間）。

**2. 點選**（任何有螢幕的電腦，把參考畫面複製過去）

```bash
python tools/calibrate_roi.py click --image ref_<日期>.png --config config.yaml
```

- 順序：**籃框**遠左 → 遠右 → 近右 → 近左，再來**籃底**同樣順序。遠＝離相機遠＝畫面上方，左右以畫面為準。
  終端機會提示目前要點哪一個角。
- 籃框點**上緣內側**；籃底點**籃壁鐵線折進籃底的地方**。斜俯拍時籃底近端兩角常被籃框擋住，
  沿著籃底左右兩條邊往近端延伸，估在近端籃壁鐵線的末端。
- 按鍵：左鍵點、`u` 復原上一點、`r` 全部重來、`Enter` 確認寫檔、`q` 放棄不寫檔。
- 點錯會被擋下來並說明原因。斜看時籃底近端落在籃框外是正常的，不會被擋。

**沒有螢幕可用時**：用任何看圖工具讀出 8 個像素座標，直接寫入：

```bash
python3 tools/calibrate_roi.py set --image roi/ref_<日期>.png \
  --rim "x,y; x,y; x,y; x,y" --floor "x,y; x,y; x,y; x,y"
```

**3. 確認**：`git diff config.yaml` 應該只有 `basket_roi` 區塊改變（`max_shift_px` 沿用原值）。
然後 `docker compose start vision`。
