# SDC Final：只用相機的線上 3D 多目標追蹤

**要解決的問題**：從車上相機影像，即時找出「正在移動」的汽車與機車，估計它們在目前車體座標系下的 3D 中心（公尺），並在整段影片中給每台車固定的 ID。Track01 相機幾乎靜止（佔 40%），Track02 相機跟著車移動（佔 60%）。評分是 3D 中心距離版的 HOTA，要贏過 baseline（Static 47.75、Moving-Ego 33.83）才有分。

**換電腦**：先看 [doc/06_MIGRATION_20261211.md](doc/06_MIGRATION_20261211.md)（`final/` 尚未進 Git、資料重新下載、快取重算、重現檢查）。

規則整理見 [doc/01_COMPETITION_RULES_20261210.md](doc/01_COMPETITION_RULES_20261210.md)，後端設計與合成驗證見 [doc/02_BACKEND_AND_SYNTHETIC_20261210.md](doc/02_BACKEND_AND_SYNTHETIC_20261210.md)，資料架構與盤點見 [doc/03_DATA_INVENTORY_20261210.md](doc/03_DATA_INVENTORY_20261210.md)，工作規則見 [AGENTS.md](AGENTS.md)。

## 目前狀態（2026-12-10）

**Kaggle Batch 1（v0.4 主線＋貨車＋停等車，各 3 份）已就緒，等待上傳**，清單見 [doc/05](doc/05_KAGGLE_LOG.md)。最新的 v0.5 的 Dev M02 官方 HOTA 是 **54.73**（Car 57.87／Scooter 51.59），full 也已完成，會放在 Batch 2。流程、每項改動的分數和負面結果見 [doc/04](doc/04_PIPELINE_AND_EXPERIMENTS_20261210.md)。

| 項目 | 狀態 |
| --- | --- |
| 規則、資料盤點 | 完成，見 [doc/01](doc/01_COMPETITION_RULES_20261210.md)、[doc/03](doc/03_DATA_INVENTORY_20261210.md) |
| 前端（偵測＋3D 定位） | YOLO11x＋三種深度線索融合（地面平面／車高／Depth Anything V2），常數用 Dev 校正 |
| 追蹤 | 影像平面 IoU 關聯＋世界座標卡爾曼濾波；活動判斷用速度、機車騎士線索與 55 m 輸出上限 |
| 線上性 | 真實資料前綴測試通過（`tests/test_pipeline_online.py`）；共 32 個測試 |
| RViz | `scripts/dev.sh replay outputs/run/<run>` 重播任何 run |

## 使用者下一步

1. 依 [doc/05](doc/05_KAGGLE_LOG.md) 上傳 Batch 1 的 6 份檔案（每個 Track 3 份），把 Public 分數告訴助理，助理會記進 run 的 `test_info.json`。
2. 12/11 15:00 前完成分組登記（PDF 第 23 頁）。

助理接著會處理最大的剩餘誤差：整段停著的排隊車輛（約 270 筆 FN）和啟動延遲。

## 環境

| 項目 | 版本 |
| --- | --- |
| 基底映像 | `nvidia/cuda:12.8.1-devel-ubuntu22.04`（Python 3.10，含 nvcc，Blackwell sm_120） |
| PyTorch | torch 2.7.1＋cu128、torchvision 0.22.1 |
| 2D 偵測 | ultralytics 8.3.40（YOLO，AGPL-3.0） |
| 深度／其他模型 | transformers 4.46.3、timm 1.0.11、huggingface-hub 0.26.5 |
| 追蹤工具 | lap 0.5.12、filterpy 1.4.5、scipy 1.13.1 |
| 其他 | numpy 1.26.4、pandas 2.2.3、opencv-python 4.10.0.84、matplotlib 3.9.4 |

完整套件清單在映像內 `/opt/pip_freeze.txt`。模型權重第一次使用時下載到 `outputs/cache/`。

```bash
cd final && sg docker -c "scripts/dev.sh build"
```

```bash
cd final && sg docker -c "scripts/dev.sh up"
```

```bash
cd final && sg docker -c "scripts/dev.sh gpu"
```

`scripts/dev.sh` 其他指令：`down`、`shell`、`exec 指令…`、`test`（單元測試）、`rviz`／`rviz-stop`（RViz 視窗）、`replay outputs/run/<run> [--tag dev_submission|submission_1|submission_2] [--fps 4]`（在 RViz 重播）。合成基準測試：`scripts/dev.sh exec python scripts/run_synthetic.py`；HOTA 官方比對：`scripts/dev.sh exec python scripts/check_hota_official.py`。容器內 repo 唯讀，只有 `final/outputs/` 可寫。

## 目錄

| 位置 | 用途 |
| --- | --- |
| `docs/` | 官方投影片 PDF（原檔） |
| `doc/` | 自己整理的規則、設計、實驗紀錄 |
| `data/` | 比賽資料（唯讀，不進 Git）：`_download/` 原始 zip、`track01/`、`track02/` 各自解壓內容 |
| `mot/` | 追蹤算法程式 |
| `scripts/` | `dev.sh`、`create_run.py`、`gpu_check.py` 等工具 |
| `tests/` | 單元測試 |
| `config/` | RViz 版面設定 `mot.rviz` |
| `outputs/run/` | 每次執行的 run 目錄（不進 Git） |
