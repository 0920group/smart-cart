# 資料與模型權重授權 / License for Data and Model Weights

Copyright © 2026 0920group

## 中文

下列內容以 **創用 CC 姓名標示－非商業性－相同方式分享 4.0 國際（CC BY-NC-SA 4.0）** 授權，
**只能用於學術、研究與教育等非商業用途**：

| 內容 | 位置 |
|---|---|
| 商品參考照（我們自己拍攝、去背） | `products/` |
| 文件與說明圖片 | `README.md`、`README.en.md`、`docs/` |
| 特徵層模型權重 | Release 附件 `models/onnx/dinov2_base_head_run2_cap025_ep10.onnx` |
| 商品特徵庫 | Release 附件 `artifacts/features/features.pkl` |

條文全文：<https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.zh-hant>

使用時請標示出處（0920group，Smart Cart），不得用於商業目的；改作後再散布，必須使用相同授權。

**不在這份授權範圍內的內容：**

- **程式碼**與 **YOLO 模型權重**（`models/pt/`、跟隨用的 `yolo26n-pose`）：以 [AGPL-3.0](LICENSE) 授權。
  這些內容建立在 Ultralytics（AGPL-3.0）之上，AGPL 不允許再加上非商業限制。
- **第三方模型與資料**：DINOv2 主幹（Apache-2.0）、OSNet ReID 權重（MSMT17 預訓練，僅限研究用途）
  照各自的授權。特徵層的訓練資料出處與條款見 README「授權與資料來源」一節。
- **商品包裝、商標與品牌名稱**屬於各品牌所有者。照片只用於辨識研究，不代表任何品牌授權或背書。
- **網頁介面的商品小圖**（`static/images/`）：版權屬於原權利人，不在本授權範圍內。

## English

The following are licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International (CC BY-NC-SA 4.0)** and **may be used for academic, research and educational
(non-commercial) purposes only**:

| Content | Location |
|---|---|
| Product reference photos (taken and background-removed by us) | `products/` |
| Documentation and figures | `README.md`, `README.en.md`, `docs/` |
| Feature head weights | Release attachment `models/onnx/dinov2_base_head_run2_cap025_ep10.onnx` |
| Product feature library | Release attachment `artifacts/features/features.pkl` |

Legal code: <https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode>

Give credit (0920group, Smart Cart), do not use for commercial purposes, and share adaptations
under the same license.

**Not covered by this license:**

- **Source code** and **YOLO model weights** (`models/pt/`, the follow pipeline's `yolo26n-pose`):
  licensed under [AGPL-3.0](LICENSE). They build on Ultralytics (AGPL-3.0), which does not permit
  adding a non-commercial restriction.
- **Third-party models and data**: the DINOv2 backbone (Apache-2.0) and the OSNet ReID weights
  (pretrained on MSMT17, research use only) follow their own licenses. Sources and terms of the
  feature head's training data are listed in the README's License section.
- **Product packaging, trademarks and brand names** belong to their respective owners. The photos
  are used for recognition research only and imply no license or endorsement from any brand.
- **Product thumbnails in the web UI** (`static/images/`): copyright remains with the original
  owners; not covered by this license.
