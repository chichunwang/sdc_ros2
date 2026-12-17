# 追蹤後端、HOTA 評估器與合成測試（2026-12-10）

**解決什麼問題**：資料還沒公布前，先把「跟資料格式無關」的部分做好並驗證：評分怎麼算、提交檔怎麼寫、追蹤器怎麼在 world frame 做 ego-motion 補償與停放車輛過濾。資料一到，只要接上偵測與 3D 定位就能在 Dev set 算分。

**目前狀態**：已實作，並通過單元測試與合成場景檢查。**還沒有用真實資料驗證**，合成分數不代表 Kaggle 成績。

## 1. 模組

| 檔案 | 內容 |
| --- | --- |
| [`mot/geometry.py`](../mot/geometry.py) | ego／camera／world 轉換、投影、官方評估範圍（ROI x 0–80、y ±35、z −6–8 m；投影在 1440×928 內且深度 > 0.2 m） |
| [`mot/submission.py`](../mot/submission.py) | `Id,PredictionString` 讀寫；自我檢查（Id 完整唯一、每筆 5 欄、類別合法、同序列同 ID 不換類別） |
| [`mot/hota.py`](../mot/hota.py) | 自寫的 3D 中心 HOTA，已與官方 `metric.py` 對齊（2026-12-10，18 種情境分數與各 α 的 TP／FP／FN 完全相同，見 [doc/03](03_DATA_INVENTORY_20261210.md) 第 4 節） |
| [`mot/tracker.py`](../mot/tracker.py) | 嚴格線上的 world-frame 3D 追蹤器 |
| [`mot/synthetic.py`](../mot/synthetic.py) | 合成街景：移動車輛、暫停車輛（IGNORE）、停放車輛（EXCLUDED）、單目雜訊偵測 |
| [`scripts/run_synthetic.py`](../scripts/run_synthetic.py) | 合成基準測試，產生 run 目錄與圖表 |

> 12/16 核對後確認，合成場景將暫停設為 IGNORE 是舊測試假設。依[最新規則](01_COMPETITION_RULES_20261210.md)，參與交通的停等車應列 TRACK。

## 2. HOTA 評估器（已與官方 evaluator 對齊）

- 每個序列先用整段的軟共現次數算 global alignment score，再逐幀以「alignment × 相似度」做 Hungarian 配對，相似度 ≥ α 才算 TP。
- `DetA = TP / (TP + FN + FP)`，`AssA` = 每個 TP 所屬 ID 配對的 `TPA / (TPA + FNA + FPA)` 平均，`HOTA_α = √(DetA × AssA)`，最後對 19 個 α 取平均。
- **IGNORE 的處理（官方規則）**：每個 α 下，先以「配對數最多」為優先，讓預測和 TRACK 一對一配對（s ≥ α 才可配）；沒被保護的同類別預測，若在某個 IGNORE 物體 **2 m 以內**就一對一移除（半徑固定，不隨 α 變）。移除後的資料再跑原生 TrackEval HOTA，所以 global alignment 也是每個 α 各算一次。
- 評分前，預測的 track ID 會依內容重新編號（官方 V1.3 tie-break），只影響完全等距的平手情況。
- 之前的推測版本（IGNORE 用與 α 相同的門檻）在合成測試上分數幾乎一樣（27.01 → 27.02），在 M02 上加 1 m 雜訊的 oracle 差 0.15 分；差距主要來自 scope 過濾（官方投影含畸變）。
- 已用投影片的例子驗證：ID 中途換掉 → DetA 1、AssA 0.5、HOTA 0.7071。

## 3. 追蹤器（觀察 → 假說 → 模型）

| 觀察／規則 | 假說 | 做法 |
| --- | --- | --- |
| 單目 3D 的誤差主要在「沿著相機射線的深度」，而且越遠越大 | 等向性距離門檻會讓遠處配錯或配不上 | 每個偵測給**沿射線拉長、隨距離成長**的共變異數，關聯成本用 Mahalanobis 距離 d² + ln\|S\|，並設 χ² 門檻 |
| Track02 相機在動，ego 座標中的位置混入了自己的運動 | 在 world frame 追蹤才能用簡單的等速模型 | 用目前的官方 ego pose 把偵測轉到 world，以 CV Kalman 追蹤，輸出時再轉回目前 ego 座標 |
| 停放車輛不是 GT，輸出了就算 FP | 只輸出「確定在動」的車可以大幅減少 FP | **activity gate**：world 速度要 ≥ 1 m/s，且速度的 Mahalanobis 檢定 ≥ χ²(2, 99%)；一旦判定為活動就鎖住（之後停紅燈仍保留 ID；依 C4_0_FINAL，為交通停下的活動車輛整段都是 TRACK，所以停等時要繼續輸出） |
| 偵測分數低的框常常是真車被遮擋 | 只讓低分框接已確認的 track，可以延續 ID 又不會產生新的 FP | 兩階段關聯（類似 ByteTrack）：高分框先配，低分框只配給剩下的已確認 track |
| 規則要求整段同 ID、同類別，而且不能回修 | 類別只能在第一次輸出時決定 | 依分數加權投票決定類別，第一次輸出就固定，ID 也在第一次輸出時才配發 |
| 資料可能有重複影像 | 重複影像不帶新資訊，重複更新會讓濾波器過度自信 | `duplicate=True` 時只做預測、不更新（之後用影像雜湊判斷是否重複） |

線上性：`tests/test_tracker.py::test_online_prefix_property` 檢查「只跑前 50 幀」與「跑完整序列」時，前 50 幀的輸出完全相同。

## 4. 合成驗證結果（run `track00_test_2612100100`）

3 個情境 × 3 個 seed，每個 200 幀（10 Hz）：

| 情境 | D0 只用偵測（每幀新 ID） | T1 追蹤器、不過濾停放 | T2 追蹤器＋activity gate |
| --- | --- | --- | --- |
| static | 4.8 ± 0.4 | 30.7 ± 3.5 | **37.6 ± 3.3** |
| moving | 4.4 ± 0.7 | 27.3 ± 3.6 | **31.3 ± 4.8** |
| moving＋pose 雜訊 5 cm | 4.4 ± 0.6 | 27.0 ± 5.0 | **30.2 ± 5.8** |

- D0 分數極低：每幀都換 ID，AssA 幾乎為 0。這說明**關聯（ID 一致性）是 HOTA 的一半**。
- 加上 activity gate 後各情境都提升 3–7 分，輸出的 track 從 65 條減為 39 條（moving seed 0）。

## 5. 看到的問題（下一步假說，要等真實資料確認）

1. **停放車輛仍有漏網**：BEV 圖中 T2 仍輸出部分路邊停放車輛。合成偵測的深度誤差有時間相關性（AR(1)），Kalman 假設白雜訊，會把緩慢漂移的深度誤差當成速度。可能的改進：activity 檢定只看與射線垂直的方向、用較長時間窗的位移檢定，或在共變異數中考慮相關雜訊。
2. **對向車輛**：相對速度約 20 m/s，起始的速度不確定性大，需要較多幀才能確認為活動，前段會漏掉。可能的改進：用 2D 框在影像上的運動或地面平面幾何來初始化速度。
3. **HOTA 隨 α 下降很快**（α > 0.6，也就是誤差 < 1.6 m 的門檻）：3D 定位精度是另一半的瓶頸，接上真實資料後要先量化 Dev set 上「中心誤差對距離」的關係。

合成雜訊參數是假設值，**不要用合成分數調參**，只用來確認機制有照設計運作。

## 6. 指令

```bash
cd final && sg docker -c "scripts/dev.sh test"
```

```bash
cd final && sg docker -c "scripts/dev.sh exec python scripts/run_synthetic.py"
```
