# SDC Final：只用相機的線上 3D 多目標追蹤

從相機影像追蹤參與交通的汽車與機車，包含等紅燈、排隊、剛起步的車及部分商用車。逐幀估計目前車體座標系下的 3D 中心（公尺），同一物體維持固定 ID。Track01 靜止相機占 40%，Track02 移動相機占 60%。47.75、33.83 是 Public baseline，排名依 Private 成績決定。

**12/16 規則更新**　見[第 8 節合規檢查](doc/01_COMPETITION_RULES_20261210.md#8-專案檢查2026-12-16)。優先釐清整段快取及榜分解讀。12/24 09:00 前寄出 4–6 分鐘影片連結，課堂上台播放與問答。報告列出 AI 工具、模型及具體用途。

**換電腦時**請先看[搬移說明](doc/06_MIGRATION_20261211.md)。程式已納入 Git，尚未提交的修改、模型、資料與 `outputs/` 需另行確認。

規則整理見 [doc/01_COMPETITION_RULES_20261210.md](doc/01_COMPETITION_RULES_20261210.md)，後端設計與合成驗證見 [doc/02_BACKEND_AND_SYNTHETIC_20261210.md](doc/02_BACKEND_AND_SYNTHETIC_20261210.md)，資料架構與盤點見 [doc/03_DATA_INVENTORY_20261210.md](doc/03_DATA_INVENTORY_20261210.md)，工作規則見 [AGENTS.md](AGENTS.md)。

## 目前狀態（2026-12-16）

Track01 [遠距機車漏失檢視](outputs/run/track01_test_2612161306/analysis/inspect.html)可逐幀比較 122 筆開發集觀測，另有[扇形鳥瞰圖](outputs/run/track01_test_2612161306/analysis/focus.png)與[實驗報告](outputs/run/track01_test_2612161306/analysis/README.md)。32b 讓 S01 的 40 號機車提前約 1.5 秒出現，尚無充分證據替換 30e。後續標準分析會自動保存 `07_fan_bev_*.png` 與 PDF。

Track01 的[每車尺寸與距離實驗](outputs/run/track01_test_2612161110/analysis/README.md)已完成。[逐格頁](outputs/run/track01_test_2612161110/analysis/inspect.html)可檢查採用或拒絕修正的原因。[30d](outputs/upload/t1_batch34_2612161122/1_30d.csv) 以 21d 為底，[30e](outputs/upload/t1_batch34_2612161122/2_30e.csv) 使用 22b 基底並加入汽車低速朝向保持。Ricky 於 12/16 上午 11 點 29 分回報 Public 分數，30d 為 **61.308**，30e 為 **61.521**。

Track01 已完成 [3D 車身匹配實驗](outputs/run/track01_test_2612152343/analysis/README.md)與 [638 組實拍逐格比較](outputs/run/track01_test_2612152343/analysis/inspect.html)。[21d](outputs/upload/t1_batch32_2612152357/1_21d.csv) 與[對照 21b](outputs/upload/t1_batch32_2612152357/2_21b.csv) 均通過官方格式驗證。Ricky 於 12/16 上午 11 點 10 分回報 Public 分數分別為 **61.308** 與 **61.291**。21d 的朝向較穩定，絕對位置改善仍待確認。

Track01 已回報的 Kaggle 最高顯示分數為 **[30e](outputs/upload/t1_batch34_2612161122/2_30e.csv) 61.521**。[30d](outputs/upload/t1_batch34_2612161122/1_30d.csv) 與 [21d](outputs/upload/t1_batch32_2612152357/1_21d.csv) 同為 61.308，[21b](outputs/upload/t1_batch32_2612152357/2_21b.csv) 得 61.291。先前的 [19i](outputs/upload/t1_batch30_2612151948/2_19i.csv) 與 [20g](outputs/upload/t1_batch31_2612152027/2_20g.csv) 同為 61.232，[20f](outputs/upload/t1_batch31_2612152027/1_20f.csv) 得 61.225。保留 [18e](outputs/upload/t1_batch29_2612151826/1_18e.csv) 作為比較基準。詳見[第三十四批成績](doc/05_KAGGLE_LOG.md#track01-batch34)、[第三十二批成績](doc/05_KAGGLE_LOG.md#track01-batch32)、[汽車進出場分析](outputs/run/track01_test_2612151933/analysis/README.md)與[工作日誌](doc/08_WORKLOG.md)。

### 12 月 14 日的版本比較

**Track01 的 [10m](outputs/upload/t1_batch18_2612140002/1_10m.csv) 與 [10u](outputs/upload/t1_batch22_2612141214/2_10u.csv) 並列已回報 Public 最高分 58.924**，比 10f 高 1.466 分。10u 在 Dev M02 提高 2.339 分，但 Test S01 有重新配對風險。Private 尚未公布。詳見[分數比較圖](outputs/run/track01_test_2612141226/analysis/26_public.png)、[提交紀錄](doc/05_KAGGLE_LOG.md#track01-batch22)與[靜止相機分析](doc/07_TRACK01_STATIC_20261211.md#track01-batch22)。

| 版本 | 變更 | Dev M02 HOTA | Public |
| --- | --- | ---: | ---: |
| `t1_10f` | 上一批基準 | 55.108 | 57.458 |
| `t1_10g` | 10f 加入逐幀曝光時間 | 55.108 | 57.785 |
| `t1_10h` | 10g 在深度線索分歧時降低權重 | 55.399 | 58.075 |
| `t1_10i` | 10h 延續短暫漏偵的軌跡 | 55.399 | 58.668 |
| `t1_10j` | 10h 校準可靠偵測框的橫向權重 | 55.260 | 58.265 |
| `t1_10k` | 10i 合併 10j 的權重 | 55.260 | 58.875 |
| `t1_10l` | 10k 以歷史框寬估計車輛離開畫面時的中心 | 55.260 | 58.503 |
| `t1_10m` | 10i 以近期位移修正輸出濾波器的速度預測 | 55.435 | **58.924** |
| `t1_10n` | 10i 在分配前排除不合理配對 | 55.324 | Test 與 10i 相同，未重送 |
| `t1_10o` | 10n 加上長遮擋後的重新配對距離限制 | 57.747 | 58.620 |
| `t1_10p` | 10m 加入 10k 的橫向權重 | 55.265 | 待回報 |
| `t1_10s` | 10m 僅在新確認或漏偵時有殘缺框證據才限制下一步修正 | 55.435 | 58.899 |
| `t1_10t` | 10m 用語意前景取樣深度 | 55.502 | 58.874 |
| `t1_10u` | 10m 限制長遮擋後的配對，對方向一致的活躍軌跡保留例外 | **57.773** | **58.924** |
| `t1_10v` | 10m 漏偵時加入稀疏 3D 位移 | 55.435 | 58.827 |
| `t1_10w` | 10v 隨連續漏偵的新影像數提高點雲權重 | 55.435 | 58.891 |
| `t1_10x` | 10m 加入 DINOv2 外觀重配 | 55.966 | 未提交 |
| `t1_10y` | 10m 以 Mask R-CNN 補 YOLO 弱框與漏偵 | 55.549 | 未提交 |
| `t1_10z` | 10m 依實例遮罩取樣 MoGe-2 深度 | 55.555 | 未提交 |
| Track02 `T2-21` | 移動相機，獨立計分 | 58.680 | 72.179 |

### 12 月 14 日的提交建議與歷史對照

**本輪只建議試 [1_10z.csv](outputs/upload/t1_batch23_2612141240/1_10z.csv)**。10z 在同一段 Dev 的 19 組設定都高於 10m，保留 Test 的全部 68 條軌跡。10x、10y 與新測的 11a–11i 暫緩提交。11g 和 11i 的 Dev 都達 57.865，但影像與 RViz 分別顯示貨車漏追和遮擋後錯接風險。詳見[第 28 節](doc/07_TRACK01_STATIC_20261211.md#track01-batch24)、[壓力測試](outputs/run/track01_test_2612141953/analysis/31_stress.png)、[鳥瞰圖](outputs/run/track01_test_2612141953/analysis/32_bev.png)與 [RViz](outputs/run/track01_test_2612141953/analysis/33_rviz.png)。

保留 10m 作為基準，10u 作為長遮擋重配的對照。兩版在 S02 完全相同。S01 有 58 幀的類別與位置集合不同，詳見[同幀 RViz](outputs/run/track01_test_2612141226/analysis/27_rviz.png)和[分步重跑結果](outputs/run/track01_test_2612141226/ablation.json)。10p 尚待回報。

10w 比 10v 高 0.064 分，仍低於 10m 及 10u。暫不將點雲融合設為預設。另見[漏偵實驗](outputs/run/track01_test_2612141213/analysis/21_gap.png)、[鳥瞰圖](outputs/run/track01_test_2612141213/analysis/22_bev.png)和[方法比較](outputs/run/track01_test_2612141213/analysis/24_screen.png)。Kaggle 上傳及最終選定由使用者操作。

從儲存庫根目錄執行以下指令，可在 RViz 比較 10u 與 10m。觀察 S01 第 270、277 幀的汽車 #30。兩版的追蹤編號獨立，使用 `--overlay` 疊加 10m 的紫圈，`--stop` 不含指定幀。

```bash
cd final
scripts/dev.sh replay outputs/run/track01_full_2612141208_0002 --overlay outputs/run/track01_full_2612131935 --tag submission_1 --seq S01 --start 256 --stop 281 --fps 3
```

其餘對照包含 [10k](outputs/upload/t1_batch17_2612131915/1_10k.csv)、[10l](outputs/upload/t1_batch17_2612131915/2_10l.csv) 的[側邊離場比較](outputs/run/track01_full_2612131914_0002/analysis/12_combined_exit.png)及 [10m](outputs/upload/t1_batch18_2612140002/1_10m.csv) 的[速度與外推誤差](outputs/run/track01_full_2612131935/analysis/13_motion_forecast.png)。

其他診斷圖包含[時間與深度](outputs/run/track01_full_2612131423/analysis/07_time_and_depth.png)、[軌跡範例](outputs/run/track01_full_2612131423/analysis/08_track_examples.png)、[漏偵外推](outputs/run/track01_full_2612131435/analysis/09_short_gaps.png)與[橫向權重](outputs/run/track01_full_2612131443/analysis/10_bearing_tradeoff.png)。本機實驗圖表和候選檔位於 Git 忽略的 `outputs/`。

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

`scripts/dev.sh` 其他指令：`down`、`shell`、`exec 指令…`、`test`（單元測試）、`rviz`／`rviz-stop`（RViz 視窗）、`replay outputs/run/<run> [--tag dev_submission|submission_1|submission_2] [--seq S01] [--start 420] [--fps 3]`（在 RViz 重播）。合成基準測試：`scripts/dev.sh exec python scripts/run_synthetic.py`；HOTA 官方比對：`scripts/dev.sh exec python scripts/check_hota_official.py`。容器內 repo 唯讀，只有 `final/outputs/` 可寫。

## 目錄

| 位置 | 用途 |
| --- | --- |
| 官方投影片 | [SDC Final Tracking.pdf](doc/SDC%20Final%20Tracking.pdf) |
| `doc/` | 自己整理的規則、設計、實驗紀錄 |
| `data/` | 比賽資料（唯讀，不進 Git）：`_download/` 原始 zip、`track01/`、`track02/` 各自解壓內容 |
| `mot/` | 追蹤算法程式 |
| `scripts/` | `dev.sh`、`create_run.py`、`gpu_check.py` 等工具 |
| `tests/` | 單元測試 |
| `config/` | RViz 版面設定 `mot.rviz` |
| `outputs/run/` | 每次執行的 run 目錄（不進 Git） |
