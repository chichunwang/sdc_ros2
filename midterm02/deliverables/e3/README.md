# 112611054 Midterm02 Visual SLAM：重現說明

王祈淳（112611054，單人一組）。這個壓縮檔可以從官方資料重新產生兩份提交：`result_1.csv`（Track1）與 `result_2.csv`（Track2）。
方法、實驗與每項改動前後的分數見 `vslam_report_112611054.pdf`。

## 1. 壓縮檔內容

```text
112611054_vslam.zip
├── README.md                      本檔：環境、資料放置、命令、耗時、可重現性
├── vslam_report_112611054.pdf     報告
├── result_1.csv                   Track1 選定提交
├── result_2.csv                   Track2 選定提交
├── MANIFEST.json                  每個檔案的 SHA256 與大小
└── midterm02/                     程式（資料夾名稱要維持 midterm02，見第 3 節）
    ├── Dockerfile、docker-compose.yml、requirements.txt、requirements-learned.txt   主容器
    ├── docker/droid/              DROID-SLAM 容器（Dockerfile、run.sh）
    ├── vslam/
    │   ├── run_slam.py            gslam 入口（相機自校正、SIFT 特徵與匹配）
    │   └── gslam/                 自寫 gslam：GPU 點雲配準、視覺前端、尺度、pose graph、BA、自校正
    ├── scripts/
    │   ├── dev.sh                 主容器的建置、啟動與執行
    │   ├── run_droid.py           DROID-SLAM 包裝（去畸變、相機高度尺度、閉環粗修再細修）
    │   ├── droid_loops.py         閉環偵測與 PnP pose graph（run_droid.py、opposite_pgo.py 共用）
    │   ├── opposite_pgo.py        反向重訪約束 P1
    │   ├── road_along.py          opposite_pgo.py 匯入的共用函式
    │   ├── droid_ba.py            全解析度 BA（SIFT＋SuperPoint／LightGlue）
    │   ├── create_run.py          建立 run 目錄、凍結程式快照
    │   ├── check_submission.py    提交檔格式檢查
    │   └── analyze_external_run.py、lap_consistency.py   run 完成後的分析圖
    ├── outputs/cache/droid/droid.pth   DROID-SLAM 官方權重
    └── provenance/<run>/          7 個評分 run 執行當下的程式原樣（見下）
```

只放產生兩份提交實際用到的程式：從上面四個入口（`run_slam.py`、`run_droid.py`、`opposite_pgo.py`、`droid_ba.py`）追出的 import 與呼叫到的檔案。
`provenance/<run>/` 是兩份提交用到的 7 個 run 在執行當下凍結的程式快照，只取該 run 用到的檔案（`source/`，同樣由入口追 import），加上當時的 Dockerfile／requirements、`source_manifest.json`（整份快照每檔的 SHA256）與 `test_info.json`（參數、耗時、分數）。`midterm02/` 主程式是之後的新版，兩者的差異見第 7 節。
沒有放入：官方資料（`data/`）、執行輸出（`outputs/run/`）、文件、單元測試、報告產生程式，以及試過但沒用在提交上的程式（MASt3R、VGGT、路面約束等）。
資料只供本課程使用。

## 2. 兩份提交

| 檔案 | 來源 run | SHA256 | Public | Private |
| --- | --- | --- | --- | --- |
| `result_1.csv` | `track01_full_2611161954`（D2） | `450f0d338c2d30931e36b8d92d467fdcec7921cbf5f8fbc3c26b3abbd9a2d24b` | 0.068 | 0.063 |
| `result_2.csv` | `track02_full_2611190611`（F1＋learned） | `7011b7043a72ea93726c9433f9b19fbcbee6aa690588aba1c9b7cb4befdf43d9` | 0.152 | 0.547 |

產生它們的完整鏈（每一步都是獨立的 run，`provenance/` 內各有一份）：

| Track | 步驟 | run | 版本 |
| --- | --- | --- | --- |
| 1 | gslam E21（相機自校正） | `track01_full_2611161931` | gslam-0.9.0 |
| 1 | DROID-SLAM D2 → `result_1.csv` | `track01_full_2611161954` | droid-2dfd39f |
| 2 | gslam E21（D8 的相機校正與閉環候選） | `track02_full_2611171739` | gslam-0.10.0 |
| 2 | gslam E27（BA 的 SIFT 特徵與匹配） | `track02_full_2611172248` | gslam-0.11.0 |
| 2 | DROID-SLAM D8 | `track02_full_2611172006` | droid-2dfd39f |
| 2 | 反向重訪約束 P1 | `track02_full_2611172340` | opposite_pgo-2 |
| 2 | 全解析度 BA（SIFT＋SuperPoint／LightGlue）→ `result_2.csv` | `track02_full_2611190611` | droid_ba-4（E28） |

`provenance/` 的 `test_info.json` 保留當時寫下的紀錄，沒有事後修改。例如 `track02_full_2611190611` 的 note 寫著「不建議提交」：
那是 11/19 用局部一致性指標的判斷，11/22 上傳後才知道它是 Track2 最好的版本（報告 8.3 節與第 12 章）。

## 3. 環境

- Ubuntu（實測 Ubuntu 主機＋Docker）、NVIDIA 顯示卡與驅動、NVIDIA Container Toolkit。容器內是 CUDA 12.8；DROID-SLAM 的 CUDA 擴充編給 `sm_120`（Blackwell）。
  其他世代的顯示卡要把 `docker/droid/Dockerfile` 的 `TORCH_CUDA_ARCH_LIST` 與 lietorch 的 `-gencode` 改成自己的架構。
- 實測硬體：RTX PRO 6000（96 GB 顯存）、Ryzen 7 7700、64 GB RAM。Track2 的 DROID-SLAM D8 顯存峰值約 46 GB；學習式 BA 的 RAM 約 31 GB。
- 第一次使用學習式特徵時，SuperPoint／LightGlue 的權重會從網路下載（SuperPoint 權重為 Magic Leap 非商業研究授權，LightGlue 為 Apache-2.0）。

把壓縮檔解開後，**資料夾名稱要維持 `midterm02`**（容器把它的上一層掛成 `/workspace`，工作目錄是 `/workspace/midterm02`）。
官方 Kaggle 資料包原樣解壓到 `midterm02/data/`，得到：

```text
midterm02/data/data_VSLAM-T1/Track1/data/{images,raw_ply,camera_info.json,imu.csv,sample_submission.csv}
midterm02/data/data_VSLAM-T2/Track2/data/{images,raw_ply,camera_info.json,sample_submission.csv}
```

建置與啟動（在 `midterm02/` 下）：

```bash
./scripts/dev.sh build-learned
./scripts/dev.sh up
docker build -t midterm02_droid:cu128 docker/droid
```

`permission denied … docker.sock` 時，命令前加 `sg docker -c '…'`。

## 4. 重現 Track1（`result_1.csv`）

```bash
./scripts/dev.sh exec python vslam/run_slam.py --track 01 --experiment E21_selfcalib
docker/droid/run.sh python3 scripts/run_droid.py --track 01 \
    --experiment D2_droid_selfcalib --calib-from outputs/run/<E21>
```

第一個命令建立 `outputs/run/track01_full_<時間>/`（以下稱 `<E21>`），內含相機自校正結果；第二個命令建立新的 run，裡面的 `result_1.csv` 就是提交檔。

## 5. 重現 Track2（`result_2.csv`）

```bash
./scripts/dev.sh exec python vslam/run_slam.py --track 02 --experiment E21_selfcalib
./scripts/dev.sh exec python vslam/run_slam.py --track 02 --experiment E27_selfcalib_height
docker/droid/run.sh python3 scripts/run_droid.py --track 02 --buffer 2560 \
    --experiment D8_droid_selfcalib_depth_hnorm_loops_pgo --calib-from outputs/run/<E21>
./scripts/dev.sh exec python scripts/opposite_pgo.py --from outputs/run/<D8>
./scripts/dev.sh exec python scripts/droid_ba.py --from outputs/run/<P1> \
    --ba-input outputs/run/<E27> --experiment E28_selfcalib_height_learned
```

依序得到 `<E21>`、`<E27>`、`<D8>`、`<P1>` 四個 run，最後一個命令的 run 內有 `result_2.csv`。
跑兩次 gslam 是當時的時間先後造成的：D8 在 E27 修好前就用 E21 的校正跑完。改用 E27 當 D8 的 `--calib-from` 也可以，但會多 3 個起終點閉環，結果不會和評分版相同。

每個命令都會在 `outputs/run/` 建立新的 run 目錄，保存程式快照、參數、輸入 SHA256 與耗時；結果 CSV 產生後會自動用 `scripts/check_submission.py` 檢查
（列數與 timestamp 和 `sample_submission.csv` 完全一致、旋轉矩陣合法、最後一列 `0,0,0,1`）。格式通過不代表精度已驗證。

## 6. 耗時

| 步驟 | 耗時（實測） |
| --- | --- |
| gslam E21（Track1） | 約 3.5 分鐘（評分當時約 8.5 分鐘） |
| DROID-SLAM D2（Track1） | 約 1–2 分鐘 |
| gslam E21（Track2） | 評分當時約 80 分鐘（之後 gslam 0.10.1 只改速度） |
| gslam E27（Track2） | 約 56 分鐘 |
| DROID-SLAM D8（Track2） | 約 8–10 分鐘 |
| 反向重訪 P1 | 約 3 分鐘 |
| 學習式 BA | 約 39 分鐘（評分當時的程式要 7.8 小時；之後只改消去順序，結果差 ≤ 1.6×10⁻⁷） |

## 7. 可重現性

- P1 與 BA 是確定性的：同樣的輸入，輸出逐位元相同（評分時已實測）。
- 唯一的不確定來源是 DROID-SLAM 在 GPU 上的浮點運算順序。評分時實測整條 Track2 鏈（D8 → P1 → BA）重跑，與評分版的 Sim(3) RMS 差 0.011（最大 0.036），
  約是 Public 分數的 4%；因此助教重跑得到的分數，預期只在小數第三位以內不同。
- 目前的程式比評分當下的版本新：之後加入的選項都是預設關閉，另外有速度修正。評分當下用到的程式原樣放在 `provenance/<run>/source/`，可以逐檔對照；Track2 整條鏈還沒用新版程式重跑過（見下），若新版結果和評分版不同，以 `provenance/` 的版本為準。要用評分版重跑某一步，把該 run 的 `provenance/<run>/source/` 內的檔案依相同路徑覆蓋到 `midterm02/`，再執行第 4、5 節同一個命令。

### 2026-11-30：用這個壓縮檔的程式重跑 Track1

| 比較 | 結果 |
| --- | --- |
| gslam E21（新 run `track01_full_2611300129`）對評分時的 `track01_full_2611161931` | 自校正的 cx、cy、k1、k2 差在 10⁻¹⁰ 以下；輸出位置最大差 1.6×10⁻¹⁰（原始單位） |
| DROID-SLAM D2（新 run `track01_full_2611300132`）對評分的 `result_1.csv` | 不是逐位元相同（GPU 浮點）；Sim(3) 對齊後 RMS 0.0008 m、最大 0.024 m；任一 132 幀視窗的差中位數 0.0002 m、最大 0.0023 m |

公尺依官方路長 247 m 換算，只是近似值。和 Public 0.068 相比，這個差可以忽略。Track2 整條鏈（約 2.5 小時）這次沒有重跑。

## 8. 使用的現成系統與授權

DROID-SLAM（commit 2dfd39f，BSD-3-Clause，官方權重）、GTSAM 4.2、OpenCV 4.10.0.84、small_gicp 1.0.0、CuPy 13.6.0、PyTorch 2.8.0／2.7.1、
SuperPoint＋LightGlue（LightGlue commit 5a650c4）、Open3D 0.19.0，以及官方提供的 LoGeR 點雲。每一項的用途與我的改動見報告第 15 章。
