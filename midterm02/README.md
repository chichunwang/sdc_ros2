# Midterm02 Visual SLAM

用前鏡頭影像與官方 LoGeR 點雲，估計 Track01／Track02 每張影像的 camera-to-world pose，提交 Kaggle（Sim(3) 對齊後 ATE，越低越好）。規則重點見 [AGENTS.md](AGENTS.md)，官方規則完整整理見 [doc/01](doc/01_COMPETITION_RULES_20261113.md)。

## 最終成績（2026-11-26，Private 公布）

| Track | 選定提交（run） | Public | Private | 排名 |
| --- | --- | --- | --- | --- |
| Track1 | D2 `track01_full_2611161954` | 0.068 | **0.063**（所有 Track1 提交中最好） | **第 1 名** |
| Track2 | F1＋learned `track02_full_2611190611` | 0.152 | 0.547 | **第 2 名** |

- Track2 所有提交中 Private 最好的是**沒選到的** guided（`track02_full_2611230042`，Public 0.154 → **Private 0.419**），比選定的好 0.128 m。
  兩者 Public 只差 0.002；在 Public 以外的 90% 路線上兩條軌跡差 0.23–0.26 m，但當時的 MASt3R 裁判在沿線、橫向都分不出顯著差異，我們把「不顯著」讀成「沒增益」。
  檢討與教訓見 doc/03「Private 成績公布後的檢討」，圖 `outputs/run/track02_full_2611230042/analysis/10_private_postmortem.png`。
- 下一步：E3 報告（12/03 23:59）要放 Private 成績；若要把每個版本的 Private 放進消融表，需要使用者從 Kaggle 抄下各次提交的 Private 分數。

## 目前狀態（2026-11-22）

| Track | 目前最佳（Public） | 檔案 | baseline |
| --- | --- | --- | --- |
| Track1（1314 張，有 IMU） | **D2** 0.068：DROID-SLAM＋我們估出的畸變校正 | `outputs/run/track01_full_2611161954/result_1.csv` | 0.955 |
| Track2（4206 張、約 2.1 km，無 IMU） | **F1＋learned** 0.152：DROID＋閉環＋反向重訪約束＋全解析度 SIFT＋SuperPoint／LightGlue BA（`droid_ba-4`、E28） | `outputs/run/track02_full_2611190611/result_2.csv` | 0.658 |

- **分數演進**：Track1 0.369 → 0.144 → 0.085（自寫 gslam＋BA）→ 0.068（D2）；Track2 3.318（D2）→ 2.481（D6）→ 1.466（D8）→ 0.457（P1）→ 0.254（F1）→ 0.242（F1＋weak）→ **0.152（F1＋learned）**。
- **11/22 更正：學習式特徵（F1＋SuperPoint／LightGlue，`track02_full_2611190611`）Public 0.152，Track2 目前最佳**。
  11/19 跑完時依反向重訪的橫向／垂直一致性判成「變差」而沒上傳；這類局部、兩趟相對的指標和評分方向相反
  （評分對大範圍、沿線形狀敏感，學習式特徵帶來 5 倍的跨圈軌跡），**Track2 不再用局部指標決定取捨**。見 doc/03「學習式特徵被錯殺的教訓與下一步」。
- **11/22：沿線方向（最弱的自由度）找到有效的獨立量測**——路面鳥瞰圖（P3，`scripts/road_along.py`、`opposite_pgo.py --along-road`）。
  P 階段交叉驗證：留出配對沿線 RMS 0.787 → 0.300、橫向 0.198 → 0.167。但接上 BA（F3）後交叉驗證沒有比 F1＋weak 好
  （F4 還顯著變差），**不採用**。見 doc/03「沿線方向：路面鳥瞰圖量測（P3）」。
- **11/22 雙向交叉驗證（兩個 fold 輪流留出）**：**F1＋`--weak-odom`（`track02_full_2611200139`）沿線顯著優於 F1**、橫向垂直不變，
  **Public 0.242**（F1 0.254），四個採用條件全部通過，目前當 Track2 第二份提交。×0.03 沿線較差、不再建議。
- **11/22 其他 Track2 嘗試都不採用**：R1（BA 之後的路面沿線 pose graph，`scripts/road_pgo.py`）0.273、C1（分量融合，`scripts/component_fuse.py`）0.289。
  路面沿線量測能抓出 > 0.5 的大錯，但有隨距離的系統偏差，不夠準到做 0.2–0.4 的細修。
- **最終提交候選、SHA256 與所有未解決的問題**：見 [doc/03](doc/03_GSLAM_DESIGN_AND_STATUS_20261116.md) 文末「目前遇到的問題（2026-11-21）」與「你接下來要做的事（2026-11-22 更新）」；提交清單見 [deliverables/README.md](deliverables/README.md)。

## 文件導覽

| 文件 | 內容 |
| --- | --- |
| [doc/01](doc/01_COMPETITION_RULES_20261113.md)、[doc/02](doc/02_KAGGLE_RULES_TRACK01_20261113.md) | 官方規則、Kaggle 規則與資料原文 |
| [doc/03](doc/03_GSLAM_DESIGN_AND_STATUS_20261116.md) | gslam 設計、每個版本的做法與實驗數字（依日期）、目前問題、最終候選 |
| [doc/04](doc/04_HANDOFF_PROMPT_20261116.md) | 11/16 的交接說明（歷史；現況以 doc/03 為準） |
| [doc/05](doc/05_MANUAL_RUNS_20261118.md) | 手動跑各版本的命令（E、D、P1、F1 與變體）、RViz 重播、驗證腳本 |
| [doc/06](doc/06_TRACK2_LEARNING_JOURNEY_20261118.md) | Track2 從 3.318 到 0.152 的推理過程，以及之後失敗的嘗試 |
| [deliverables/README.md](deliverables/README.md) | 交付期限與內容 |
| [gaussian_splatting/README.md](gaussian_splatting/README.md) | 子專案：用最佳 pose 做 Gaussian splatting 場景重建（自己的程式、容器、輸入與輸出）；held-out PSNR Track1 29.85 dB、Track2（5 個空間分塊合併）28.21 dB |

## 下一步（使用者）

1. commit 目前的程式與文件（`road_along.py`、`road_pgo.py`、`component_fuse.py`、`opposite_pgo.py` opposite_pgo-4、`droid_ba.py` droid_ba-9、`bundle.py` 等尚未 commit）。
2. 11/26 09:00 前在 Kaggle 選定兩份最終提交、寄出簡報；12/03 前上傳 E3（見 [deliverables/README.md](deliverables/README.md)）。

## 開發歷程（2026-11-15～16）

- 已建立目錄架構、run 建立工具與提交格式檢查工具（含單元測試）。官方資料原樣放在 `data/data_VSLAM-T1/`、`data/data_VSLAM-T2/`；starter 工作副本在 `vslam/`，來源與 SHA256 見 [vslam/origin.json](vslam/origin.json)。
- 自寫的 GPU 視覺引導幾何 SLAM `vslam/gslam/`（入口 `vslam/run_slam.py`），參數集中在 `vslam/gslam/params.py` 的 `EXPERIMENTS`。gslam 第一版 Public 0.369、第二版（密集閉環＋尺度處理）0.144、第三版（BA）0.085。
- 另接 DROID-SLAM（`docker/droid/`、`scripts/run_droid.py`）、MASt3R-SLAM（`docker/mast3r/`）、VGGT（`docker/vggt/`）、深度模型評估（`docker/depth/`）；後處理 `scripts/opposite_pgo.py`（P1）、`scripts/droid_ba.py`（F1）。
- gslam 執行時用 `./scripts/dev.sh slam --track 0X` 會自動開 RViz；跑完的外部系統 run 用 `./scripts/dev.sh replay outputs/run/<run>` 重播（見 doc/03「用 RViz 觀看執行過程」、doc/05）。
- starter README 禁止「完整 SLAM／SfM 系統產生提交」，與 Kaggle 規則／投影片的文字不同；使用者 2026-11-16 依官方規則決定可直接使用公開預訓練模型與開源 SLAM 系統，報告須列出名稱、版本、授權與自己的改動（見 [AGENTS.md](AGENTS.md)）。

`data/`、`outputs/` 皆被 `.gitignore` 忽略，不進 Git、不會跨電腦同步。資料只供本課程使用，不得散布（見 [doc/02](doc/02_KAGGLE_RULES_TRACK01_20261113.md)）。

## 目錄

| 位置 | 用途 |
| --- | --- |
| `vslam/` | 我們的 SLAM 程式（從 starter 複製後修改）；參數集中在 Python 檔 |
| `gaussian_splatting/` | 獨立子專案：Gaussian splatting 場景重建（見其 README）；只讀 `data/`，輸出在自己的 `outputs/` |
| `Dockerfile`、`docker-compose.yml`、`scripts/dev.sh` | Ubuntu 專用容器 `midterm02_vslam` |
| `scripts/create_run.py` | 建立唯一 run 目錄並凍結程式快照、SHA、Git 差異 |
| `scripts/check_submission.py` | 檢查提交 CSV 格式與 timestamp 是否與 sample 完全一致 |
| `scripts/run_droid.py`、`scripts/opposite_pgo.py`、`scripts/droid_ba.py` | D 系列（DROID）、P1（反向重訪約束）、F1（DROID＋SIFT BA）；參數在各檔開頭或 `EXPERIMENTS` |
| `scripts/road_along.py`、`scripts/road_pgo.py`、`scripts/component_fuse.py` | 路面鳥瞰圖沿線量測（P3）、BA 之後的路面 pose graph（R1）、分量融合（C1）；都是研究用，正式結果不用 |
| `scripts/analyze_external_run.py`、`scripts/rviz_replay.py` | 外部系統 run 的 analysis 圖表；把跑完的 run 重播到 RViz |
| `docker/{droid,mast3r,vggt,depth}/` | 外部模型的一次性容器（`run.sh`） |
| `tests/` | 工具與算法的單元測試 |
| `doc/` | 規則、算法說明、實驗紀錄（編號＋日期命名） |
| `deliverables/` | 報告、簡報、E3 交付草稿 |
| `data/`（忽略） | 官方資料包原樣解壓（含 starter 原檔），唯讀 |
| `outputs/run/`（忽略） | 所有 run：`track01_full_YYMMDDHHmm` 等 |

## 環境（Ubuntu＋Docker）

執行一律在 Ubuntu 主機的專用容器 `midterm02_vslam`（映像 `midterm02_vslam:py39-gpu`，Python 3.9＋CUDA；學習式特徵要用 `./scripts/dev.sh build-learned`）內進行；DROID／MASt3R／VGGT 各有一次性容器（`docker/*/run.sh`）。Windows 只用於編輯。出現 `permission denied … docker.sock` 時，命令前加 `sg docker -c '…'`。

```bash
cd ~/sdc_ros2/midterm02          # 依你 Ubuntu 上的 repo 位置調整，需在 midterm02/main 分支
./scripts/dev.sh build
./scripts/dev.sh up
./scripts/dev.sh test             # 單元測試（tests/，49 項）
./scripts/dev.sh shell            # 進入容器
```

**手動跑各版本（E27、D8、P1、F1 與變體）、RViz 重播與驗證腳本**：見 [doc/05](doc/05_MANUAL_RUNS_20261118.md)。

## 常用命令（容器內）

```bash
python scripts/create_run.py --kind test --track 01
python scripts/check_submission.py outputs/run/<run>/result_1.csv data/data_VSLAM-T1/Track1/data/sample_submission.csv
python -m unittest discover -s tests
```
