# Final Tracking 工作區規則

本目錄是 SDC Final（Camera-based Online 3D MOT）的開發、測試與交付入口，位於 `final/main` 分支。開工先讀本檔、[README](README.md) 與 [比賽規則整理](doc/01_COMPETITION_RULES_20261210.md)。

根目錄 [AGENTS.md](../AGENTS.md) 的語言、資料保護、授權、subagent 與文件規則繼續適用；工作習慣沿用 [midterm02/AGENTS.md](../midterm02/AGENTS.md)。**下列條目與 Midterm01／02 規則衝突時，以本檔為準。**

## 與 Midterm02 的差異（必讀）

| 項目 | Midterm02 | Final（本檔） |
| --- | --- | --- |
| 任務 | Visual SLAM，輸出相機軌跡 | 只用相機的線上 3D 多目標追蹤：Car／Scooter 的 3D 中心＋持續 ID |
| 因果性 | 允許閉環與 pose graph 回修所有 pose | **嚴格線上**：依時間順序處理，序列間重置狀態；目前幀輸出定案後才能讀下一幀；禁止未來幀／pose、整段統計、回填、backward smoothing、離線全域關聯、回修過去輸出或 ID |
| 座標 | world frame 任意，Sim(3) 對齊後評分 | 輸出 **目前 ego 座標系**（x 前、y 左、z 上，公尺）；不做對齊，絕對位置直接評分 |
| 評分 | Sim(3) ATE RMSE（越低越好） | 3D 中心距離 HOTA，`100 × (HOTA(Car)+HOTA(Scooter))/2`（越高越好） |
| 結果格式 | `timestamp,m00..m33` | `Id,PredictionString`，字串為 `track_id class x y z` 的重複 |
| 外部資源 | 只能用 Kaggle 資料 | 公開預訓練模型與開源函式庫可用；Development GT 可用來訓練、除錯、調參、評估；Test GT 與物體 GT 不可作為預測輸入 |

## 競賽硬性規則（違反即失分）

- 每個需要的 frame Id 恰好一列，沒有物體時為 `[""]`；上傳前一定通過官方 submission validator。
- 只有贏過 Private baseline（Static 47.75、Moving-Ego 33.83）才有排名分；只跑現成系統、只調 config、重複執行挑最好 → 不排名、貢獻 0 分。報告要有「原始分數 → 每項修改後分數」。
- 最終選定的兩份提交都必須能用 E3 上傳的程式重現（TA 會重跑檢查線上性）：固定程式、固定參數、固定 seed，非確定性元件記錄變異範圍。
- 禁止手改預測／ID、用 Test GT、依榜分反推隱藏答案、跨隊分享。不確定的方法（例如 test-time adaptation）先到 E3 Final QA 討論區問。
- Kaggle 提交、選定最終提交、分組登記、E3 上傳與寄信由使用者執行；助理只準備檔案與檢查。

## 線上性實作規範

- 推論程式以「逐幀 generator」實作：每一步只拿得到第 t 幀與先前資料；輸出寫出後不再修改。不得一次載入整段序列的 pose／影像後做統計（平均、正規化、全域門檻）。
- 每個序列開頭建立新的 tracker 物件，不跨序列沿用狀態。
- 調參與訓練只用 Development set（含 GT）；在 Test set 上只做推論。

## 環境與資料

- **執行平台：Ubuntu 主機的專用 Docker**（Compose project `final_mot`，映像 `final_mot:cu128`，用 `scripts/dev.sh` 管理）。repo 唯讀掛載，只有 `outputs/` 可寫；模型權重快取在 `outputs/cache/`（hf、torch、ultralytics）。不改 Docker daemon，不動 midterm02 容器。
- 資料包原樣放 `data/_download/`，各自整包解壓到 `data/track01/`、`data/track02/`，唯讀，不改名、不重寫（架構見 `doc/03_DATA_INVENTORY_20261210.md`）。Dev set M02（含 GT 與官方評估器）在 `data/track02/dataset_track02/development/`；分數一律以官方 `metric.py` 為準。starter 原檔留在資料包內；修改一律在 `mot/` 的副本進行，並在 `mot/origin.json` 記錄來源檔與 SHA256。
- **資料授權**：資料（含 bundle 內 starter code）只供本課程比賽，不得散布、不得送進外部 AI 服務。`data/` 永不進 Git；`mot/` 只推到私人遠端。
- 新增套件或模型時，記錄名稱、版本、權重來源與授權到 `doc/` 與 run 紀錄（報告必填）。

## 輸出路徑、命名與保存（沿用 midterm02 格式）

所有 full、短段、研究及環境測試只放在 **`final/outputs/run/`**，用 `scripts/create_run.py --kind {full,test} --track {00,01,02}` 建立：

| 類型 | 命名 |
| --- | --- |
| Track01 Static | `track01_full_YYMMDDHHmm`／`track01_test_YYMMDDHHmm` |
| Track02 Moving-Ego（含 Dev 評估） | `track02_full_YYMMDDHHmm`／`track02_test_YYMMDDHHmm` |
| 跨 Track／環境測試 | `track00_test_YYMMDDHHmm` |

- 時間為 Asia/Taipei；同分鐘重名加 `_0002` 等序號。
- 每個 run 固定保存：`source/`＋`source_manifest.json`（程式快照與 SHA256）、`git_status.txt`、`uncommitted.patch`、`test_info.json`（版本、參數、seed、模型權重 SHA、輸入 SHA、frame 數、各階段耗時、狀態、失敗訊息、分數與分數來源）、`frame_manifest.csv`、`timings.csv`、`detections.csv`（每幀 2D／3D 偵測原始結果）、`tracks.csv`（每幀輸出的 track）、`submission_1.csv`／`submission_2.csv`。
- Dev set 評估的 HOTA（總分、Car、Scooter、DetA、AssA）寫進 `test_info.json` 的 `dev_hota`；使用者回報的 Kaggle 分數寫進 `public_score`、`reported_by`、`reported_at`。
- 既有 run 與已評分 CSV 原樣保留；新算法另開 run，不覆寫歷史證據。

## 結果圖表

每次成功 full 或 Dev 評估後，以 Matplotlib 產生唯讀圖表於該 run 的 `analysis/`：`01_bev_tracks`（BEV 軌跡＋ROI）、`02_detection_stats`（每幀偵測數、類別、距離分布）、`03_timing`、Dev 評估另加 `04_hota_breakdown`（各 α 的 DetA／AssA／HOTA、Car vs Scooter）與 `05_error_vs_range`（中心誤差對距離）；附 `manifest.json` 與 `README.md`。圖表失敗另記 `analysis_status.json`，不改預測結果。

## 學習目的與算法改進原則

- 依「觀察證據 → 假說 → 模型 → 實作 → 驗證」推進；每項改動單獨在 Dev set 驗證並記錄前後 HOTA，作為報告「貢獻」與消融實驗依據。
- Dev 只有 198 幀，容易過擬合；調參要說明物理／統計依據，不以 Public 榜分當主要判斷。
- 分清「已實作、合成檢查、Dev 評估、Test full、Kaggle 正式分數」。
