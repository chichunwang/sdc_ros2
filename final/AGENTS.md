# Final Tracking 工作區規則

本目錄是 SDC Final（Camera-based Online 3D MOT）的開發、測試與交付入口，位於 `final/main` 分支。開工先讀本檔、[README](README.md)、[比賽規則整理](doc/01_COMPETITION_RULES_20261210.md)，以及 [08｜工作日誌](doc/08_WORKLOG.md) 的「目前狀態」與最新幾筆日誌。

根目錄 [AGENTS.md](../AGENTS.md) 的語言、資料保護、授權、subagent 與文件規則繼續適用；工作習慣沿用 [midterm02/AGENTS.md](../midterm02/AGENTS.md)。**下列條目與 Midterm01／02 規則衝突時，以本檔為準。**

## Codex 與 Claude 分工（僅限本目錄及其子目錄）

自 2026-12-16 起，凡處理 `final/` 內的工作，所有 Codex 與 Claude 工作階段及其子代理都遵循以下分工。這裡的分工優先於上層的一般實作、執行與委派安排。其他目錄沿用原規則。

- **Codex 負責統整、規劃與審查**。閱讀現有程式、差異、規則、日誌與實驗結果，找出缺漏、風險及優先順序，提出具體修改方向與驗收條件。可做唯讀查核及維護規劃、審查、交接文件。發現問題時交由 Claude 實作，不自行或透過子代理改程式、設定、測試或腳本，也不另開實驗、產生提交檔或套用暫存修改。
- **Claude Code 負責實作與執行**。依使用者需求及交接內容修改程式、設定與測試，執行驗證、實驗、圖表分析及必要的打包。將改動、測試結果、run 路徑和未解事項記入工作日誌，供 Codex 複核。使用者已交辦的工作可繼續，不必等待 Codex 核准。
- **共用交接處**為 [08 工作日誌](doc/08_WORKLOG.md)。開工前先查目前狀態與最新紀錄，避免重複執行。Codex 寫明問題、依據與驗收條件，Claude 回填實作及驗證證據。競賽提交與對外操作仍依下方授權規則。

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
- 每軌 Private 勝過對應 baseline 才有排名分。47.75、33.83 是 Public baseline。僅跑現成系統、調設定或重複執行挑最好，不排名、貢獻 0 分，勝過 baseline 也只按遲交計分。報告列出逐項改動前後分數，以及 AI 工具、模型和各自用途。
- 參與交通的紅燈停等、排隊、起步車仍須追蹤。Car 包含部分小貨車與廂式貨車。不得用榜分推斷特定物體的 GT 或抽樣範圍。
- 每軌最終選定的提交（最多兩份）都必須能用 E3 上傳的程式重現（TA 可能重跑檢查線上性）：固定程式、固定參數、固定 seed，非確定性元件記錄變異範圍。
- 禁止手改預測／ID、用 Test GT、依榜分反推隱藏答案、跨隊分享。不確定的方法（例如 test-time adaptation）先到 E3 Final QA 討論區問。
- Kaggle 提交、選定最終提交、分組登記、E3 上傳與寄信由使用者執行；助理只準備檔案與檢查。

## 交接與工作日誌（Claude Code、Codex 都適用）

使用者會在 Claude Code 和 Codex 之間切換，對話也會被壓縮，所以進度一律寫在 [doc/08_WORKLOG.md](doc/08_WORKLOG.md)，不只留在對話裡。

- **開工**：讀 08 的「目前狀態」與最新 2–3 筆日誌；再看執行中的程序（`ps`、`docker top final_mot`）、`ls -t outputs/run | head`、`git status`。發現文件沒記錄的新 run，先弄清楚它是什麼再動手。
- **到一個段落就寫日誌**：一個 full run 分析完、做出採用／不採用的判斷、打包上傳檔、開始長時間 GPU 工作之前、使用者回報 Kaggle 分數後，以及連續工作約一小時。內容要寫細節：做了什麼、為什麼、run 目錄、變體設定、關鍵數字、診斷腳本路徑、判斷與理由、死路、下一步。
- **「目前狀態」直接覆寫**，保持一頁內；日誌新的寫在最上面，只增不改。
- **一次只讓一個 agent 改 `mot/` 的共用檔**（`lift.py`、`pipeline.py`、`tracker.py`、`vision.py` 等）；接手前先確認上一個 agent 已停止。

## 線上性實作規範

- 推論程式以「逐幀 generator」實作：每一步只拿得到第 t 幀與先前資料；輸出寫出後不再修改。不得一次載入整段序列的 pose／影像後做統計（平均、正規化、全域門檻）。
- 每個序列開頭建立新的 tracker 物件，不跨序列沿用狀態。
- 本專案目前只用 Development set（含 GT）調參與訓練，Test 只做推論。官方另允許與 Test 完全不重疊的公開資料集供訓練及微調。嚴禁用本次 Test 或歷屆課程、競賽中重疊的資料訓練或微調。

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

每次成功 full 或 Dev 評估後，用 `scripts/analyze_run.py` 以 Matplotlib 在該 run 的 `analysis/` 產生唯讀圖表：
- `01_bev_tracks`：世界座標 BEV 軌跡＋ROI
- `02_detection_stats`：每幀偵測數、類別、距離分布
- `03_timing`
- `06_track_timeline`
- `07_fan_bev`：扇形鳥瞰圖，每個序列一張
- Dev 評估另加 `04_hota_breakdown`（各 α 的 DetA／AssA／HOTA、Car vs Scooter）與 `05_error_vs_range`（中心誤差對距離）

另附 `manifest.json` 與 `README.md`。圖表失敗另記 `analysis_status.json`，不改預測結果。

**扇形鳥瞰圖是每次分析的必備圖（使用者 12/16 要求）**：
- **版面**：用標定把路面影像投影到地面，x 前方 0–80 m、y 左右 ±35 m，畫 35 m 參考線，汽車、機車左右分開。靜止相機畫軌跡；移動自車畫每幀當下的 ego 位置，並在標題註明。
- **研究、診斷與消融都要附**：凡是比較兩版輸出（新變體對基準、換模型、換參數），報告都要附 `scripts/fan_compare.py <基準 run> <變體 run> <該研究 run>/analysis --tag … --labels 基準,變體` 的對照圖，並嵌進 `analysis/README.md`。對照圖分四類：灰點兩版相同、黑箭頭位置移動、彩色只有變體有、紅叉只有基準有；Dev 加黃圈標出真值。
- **單一 run 的診斷**（例如誤差、遮擋）也要有對應序列的 `07_fan_bev`，或在其上疊加診斷的鳥瞰圖。
- **影像資料**：含影像背景的圖給使用者看。助理自己檢查時用 `--no-texture` 版本，不把影像送進外部服務。

## 學習目的與算法改進原則

- 依「觀察證據 → 假說 → 模型 → 實作 → 驗證」推進；每項改動單獨在 Dev set 驗證並記錄前後 HOTA，作為報告「貢獻」與消融實驗依據。
- Dev 只有 198 幀，容易過擬合；調參要說明物理／統計依據，不以 Public 榜分當主要判斷。
- 分清「已實作、合成檢查、Dev 評估、Test full、Kaggle 正式分數」。
