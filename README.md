# MeterDetection

用手機鏡頭讀取**五圓盤指針式電度表**的 Android App。
以 YOLO26 OBB（旋轉框）模型偵測錶盤、刻度數字與指針，再用幾何計算換算成 5 位數讀數，全程在手機上離線執行。

An offline Android app that reads 5-dial analog (pointer-type) electricity meters with a YOLO26 OBB model running on ONNX Runtime.

---

## 功能

- **即時預覽**：每秒辨識一次，畫面上標出錶盤、指針與讀數
- **拍照辨識**：按下快門以全解析度辨識，結果存到相簿（`Pictures/MeterDetection`）
- **一張圖多個電表**：每個電表各自讀數，依閱讀順序（由上而下、由左而右）標上 #1、#2…
- **兩階段偵測**：電表在畫面中太小時，自動裁切放大後再辨識一次
- **自動存檔**：所有電表都讀到且信心夠高時自動存圖，同一組讀數不重複存
- 閃光燈、縮放、信心門檻可調

## 讀數原理

模型只負責「找出東西在哪裡」，讀數完全由幾何計算得出：

1. **偵測**：模型輸出每個物件的旋轉框（面板、錶盤、刻度數字 0–9、指針）
2. **分組**：每個面板挑 5 個錶盤，由右到左對應個、十、百、千、萬位；刻度數字與指針只歸給最近的錶盤
3. **轉向**：錶盤順、逆時針交替排列，以 5 個錶盤的類別多數決決定
4. **找轉軸**：用刻度數字的位置擬合圓心（Kasa 最小平方法）
5. **找 0 刻度**：每個刻度數字各自推算 0 的角度，取圓形平均並剔除離群值，照片拍歪也不影響
6. **量指針**：細長的指針框用長軸方向，接近正方形的框用「轉軸 → 框中心」方向
7. **換算**：從 0 刻度沿錶盤轉向量到指針的角度 ÷ 36°，得到 0～10 的連續位置
8. **進位校正**：高位錶盤會隨低位連動，以下一位的讀數校正上一位，避免指針壓在數字交界時讀錯

## 準確度

| 測試資料 | 結果 |
|---|---|
| 驗證集 85 張（單電表） | 82 / 85（96.5%） |
| 街景實拍 30 張 | 30 / 30（100%） |

正確的判定標準：萬、千、百、十 4 位正確，或整體讀數差 1 以內（個位指針壓在刻度線上時，人工判讀也常有 ±1 的差異）。

驗證集比對時發現有 4 張是人工答案判讀錯誤、程式讀數才是對的，上表已更正。

已知較弱的情況：白色或淺色指針（訓練樣本少）、錶盤在照片中太小或模糊。

## 編譯與執行

需求：Android Studio、實體 Android 手機（需要相機）

1. Clone 本專案，用 Android Studio 開啟
2. 模型已包含在 `app/src/main/assets/best.onnx`
3. 連接手機，按 Run

主要相依套件：CameraX、ONNX Runtime for Android

## 程式結構

| 檔案 | 說明 |
|---|---|
| `Predictor.kt` | 模型推論、讀數演算法、兩階段偵測 |
| `MainActivity.kt` | 相機、拍照、存檔、設定 |
| `OverlayView.kt` | 即時預覽畫面上的框線與讀數 |
| `app/src/main/assets/best.onnx` | YOLO26 OBB 模型（輸入 960×960，end2end 輸出 `[1, 300, 7]`） |

## 模型

- 架構：Ultralytics YOLO26 OBB，輸入尺寸 960
- 類別（27 類）：`panel`、`clockwise`、`backward`、`pointer`、`digit_0`～`digit_9`、`meter_id`、`mn_0`～`mn_9`、`roller`、`screen`
- 類別名稱直接從 ONNX metadata 讀取
- 匯出方式（`nms=False` 才會輸出 end2end 格式）：

```python
from ultralytics import YOLO
model = YOLO("best.pt")
model.export(format="onnx", imgsz=960, simplify=True, opset=12, nms=False)
```

訓練用的照片不包含在本專案中。

## 授權

本專案以 **GNU Affero General Public License v3.0（AGPL-3.0）** 授權，詳見 [LICENSE](LICENSE)。

模型以 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 訓練，Ultralytics YOLO 及其訓練產出的模型採用 AGPL-3.0 授權。

第三方元件：

| 元件 | 授權 |
|---|---|
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT |
| [CameraX (AndroidX)](https://developer.android.com/jetpack/androidx/releases/camera) | Apache-2.0 |

Copyright (C) 2026 pandaguava
