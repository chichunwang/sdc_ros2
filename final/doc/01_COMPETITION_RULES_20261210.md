# Final 比賽規則整理（2026-12-10）

來源：[`docs/SDC Final Tracking.pdf`](../docs/SDC%20Final%20Tracking.pdf)（23 頁投影片）。本檔只整理投影片內容；資料包內的 README、starter、評估程式下載後再補第二份整理。

## 1. 任務：只用相機的線上 3D 多目標追蹤（Camera-based Online 3D MOT）

| Track | 權重 | 平台 | 測試影像 | 類別 | Ego pose |
| --- | --- | --- | --- | --- | --- |
| Track01 Static | 40% | 靜止或幾乎靜止 | 799 張 | Car／Scooter | 有提供 |
| Track02 Moving-Ego | 60% | 移動車輛 | 864 張 | Car／Scooter | 有提供 |

- 輸出：每個「活動中」的 Car／Scooter，給 **目前 ego 座標系** 的 3D box 幾何中心（公尺）＋類別＋持續不變的 track ID。
- 座標：x 前、y 左、z 上（公尺）。Scooter 的中心沿用既有標註慣例。
- 不需要另外輸出運動狀態。
- 提供資料：RGB、相機內外參、timestamp／序列資訊、官方 ego pose。ego pose 可能有定位誤差、重複影像、時間戳偏移；推論時只能用目前與過去的 pose。
- Development set：198 幀含 GT，**從 Track02 下載**，可做本機 HOTA 評估。
- Supporting files：Minimal Starter、Sample Submission、Submission Validator、Local Evaluator (Dev)。
- 參考流程（非強制）：影像 → 2D 偵測 Car／Scooter → 3D 定位（公尺尺度中心）→ 線上 MOT → `submission.csv`。

## 2. 提交格式

```text
Id,PredictionString
S01_00000,"[""a Car 12.5 0.4 -0.5 b Scooter 20 -2 -0.8""]"
S01_00001,"[""""]"
```

- 每個需要的 frame Id 恰好一列；沒有預測時 `[""]`。
- PredictionString 是 **只含一個字串的 JSON array**；字串內每 5 個欄位一筆：`track_id class x y z`。
- 同一物體整段序列保持相同 ID 與類別。上傳前一定要跑官方 submission validator。

## 3. 評分：3D 中心距離版 HOTA

- **評估範圍**（GT 與預測都要符合，範圍外不計分）：
  - ROI：x ∈ [0, 80] m、y ∈ [−35, +35] m、z ∈ [−6, +8] m。
  - FOV：3D 中心投影到 1440×928 影像內，相機深度 > 0.2 m。
- **TRACK（必須追到）**：ROI＋FOV 內、活動中的 Car／Scooter，中心可靠；是否「活動」以 ego-motion 補償後的運動判定。漏掉算 FN。
- **IGNORE**：被遮擋／定位不可靠、運動不確定、審核過的暫停（紅燈、排隊）；與 IGNORE 配對的預測不算 FP。TRACK 先配對。
- **EXCLUDED**：停在路邊的車不是 GT；範圍內沒配到的預測算 FP。→ **要過濾停放車輛**。
- 相似度：`s = max(0, 1 − d / 4 m)`，d 為 3D 中心歐氏距離；只同類別可配對。
- α ∈ {0.05, …, 0.95} 共 19 個門檻，`HOTA = mean_α sqrt(DetA_α × AssA_α)`。
- **Score = 100 × (HOTA(Car) + HOTA(Scooter)) / 2**，越高越好。
- ID 中途換掉會直接砍 AssA（例：一半換 ID → AssA 50%、HOTA 70.71%）。

## 4. 允許與禁止

| 允許 | 禁止 |
| --- | --- |
| 目前／過去的 RGB、標定、timestamp、序列資訊、官方 ego pose | 未來幀／pose、整段序列統計、離線 test-set adaptation |
| 公開預訓練模型與開源函式庫 | 離線全域關聯、backward smoothing、補填或回修過去輸出／ID |
| Development GT 用於訓練、除錯、調參、評估 | 未核准資料或物體 GT 當預測輸入 |
| AI coding 工具 | 手改結果、榜分探測（leaderboard probing） |
| 看影像分析失敗原因（但不能標答案） | 跨隊分享私有程式或提交 |

- **嚴格線上**：每個序列依時間順序處理，序列之間重置狀態；處理下一幀前，目前幀的輸出就要定案。TA 可能重跑程式檢查。
- 只調參數不算原創貢獻；test-time adaptation 等不確定的方法先到 E3 Final QA 討論區詢問。

## 5. 排名與評分

- Kaggle：Track01、Track02 各一個比賽（邀請連結在 PDF 第 18 頁）。隊名 `group_id`；每日 10 次；最多選 2 份最終提交，取較好的 Private；兩份都要可重現。Public 約 15–25% 測試資料，只供參考。
- **官方 baseline HOTA：Static 47.75、Moving-Ego 33.83**。沒贏 baseline 為 0 分。
- 排名分數（每 Track × r，Static r=0.4、Moving-Ego r=0.6）：第 1 名 56、第 2 名 52、第 3 名 48、前 50% 42、前 75% 36、其他贏 baseline 30、遲交且贏 baseline 22。
- 沒有原創改進（原系統不變、只調 config、重複執行）→ 不排名、貢獻 0 分。
- 總分：排名最高 56＋報告 30（TA）＋簡報 20。

## 6. 報告、簡報、E3

- 報告：Pipeline、Contributions、Problems and solutions（含實驗）、使用的系統／模型／函式庫與版本、**原始分數 → 每項修改後分數**、Workload（各成員工作與比例）。
- 簡報：4–6 分鐘，12/24 課堂；投影片 12/24 09:00 前寄 `neal516.en14@nycu.edu.tw`。
- 遲交：Private 還沒贏 baseline 的 Track 可繼續提交到 12/31 23:59；過 baseline 時把 Private 分數截圖放進報告，E3 zip 內的 submission 檔必須是同一份。
- E3：`<ID1>_<ID2>_tracking.zip` = 整份程式（不含資料）＋`submission_1.csv`（Static）＋`submission_2.csv`（Moving-Ego）＋`tracking_report_<ID1>_<ID2>.pdf`＋README（環境、模型權重來源、重現兩份提交的指令）。

## 7. 重要日期

| 時間 | 事項 |
| --- | --- |
| 12/11 15:00 | 分組登記截止（最多兩人，不可與 Competition 1、2 重複隊友） |
| 12/24 09:00 | Kaggle 截止、Private 榜公布、投影片截止 |
| 12/24 課堂 | 口頭報告 |
| 12/31 23:59 | E3 報告與程式、遲交提交截止 |
