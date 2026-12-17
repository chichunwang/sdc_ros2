# 03｜資料盤點（2026-12-10）

**這份文件回答**：資料放在哪裡、每個序列是什麼、官方檔案有哪些、和投影片相比多了哪些新資訊、目前驗證到哪裡。

## 1. 資料位置與架構

兩個 zip 從 Google Drive 下載後原樣保存，各自解壓到自己的資料夾（兩包根目錄都有同名 `sample_submission.csv`，所以不能解壓到同一層）。整個 `data/` 已設成唯讀，不進 Git。

```text
final/data/
├── _download/                              原始 zip（唯讀）
│   ├── sdc2026-final-tracking-track01.zip  1,147,033,143 bytes
│   └── sdc2026-final-tracking-track02.zip  1,397,451,712 bytes
├── track01/                                Track01 Static（只有 Test）
│   ├── dataset_track01/
│   │   ├── frames.csv                      Id,sequence,frame,timestamp_ns,image,image_sha256,role,track
│   │   ├── calibration/S01.json, S02.json  K、畸變 D、T_camera_from_ego
│   │   ├── ego_pose/S01.json, S02.json     每幀 T_reference_from_ego
│   │   ├── rgb/S01/00000.png …             1440×928 PNG
│   │   ├── dataset_manifest.json
│   │   ├── README.md、TRACKING_TARGET_DEFINITION.md、submission_schema.md
│   │   ├── sample_submission.csv
│   │   └── validate_submission.py          官方格式檢查
│   ├── starter_track01/                    官方最小介面（讀資料＋寫提交檔，預設輸出空預測）
│   └── sample_submission.csv               與 dataset_track01 內的同一份
└── track02/                                Track02 Moving-Ego（Test＋Dev）
    ├── dataset_track02/
    │   ├── （同上：frames.csv、calibration/、ego_pose/、rgb/M01…M04、manifest、說明、validator）
    │   ├── development/
    │   │   ├── development_solution.csv    M02 的 GT（TRACK＋IGNORE）
    │   │   ├── evaluate_development.py     本地評估入口
    │   │   └── metric.py                   與 Kaggle 相同的評分程式
    │   └── development_sample_submission.csv
    ├── starter_track02/
    └── sample_submission.csv
```

SHA256：

| 檔案 | SHA256 |
| --- | --- |
| `sdc2026-final-tracking-track01.zip` | `cc8b2b0726d69e6604f0a3bb9c76278e5419109ddd5a9357f2361d764ee8caeb` |
| `sdc2026-final-tracking-track02.zip` | `408620476ccabaa17e0d6a2c4d0ddb0a18b200b818caf56318dd20f7a3eaec9f` |

兩個 zip 都通過 `unzip -t`；Track01 共 817 個檔案、Track02 共 1088 個檔案。

## 2. 序列一覽

| 序列 | Track | 用途 | 幀數 | ego 移動總長 | 備註 |
| --- | --- | --- | --- | --- | --- |
| S01 | Track01 | Test | 478 | 2.8 m | 相機「大致靜止」，pose 仍有小幅飄移，不能假設是單位矩陣 |
| S02 | Track01 | Test | 321 | 3.2 m | 同上 |
| M01 | Track02 | Test | 327 | 297 m | 有 32 個 pose 完全沒變的步（停車或 pose 未更新） |
| **M02** | Track02 | **Development（有 GT）** | 198 | 215 m | 兩個 Track 共用的 Dev set |
| M03 | Track02 | Test | 274 | 271 m | |
| M04 | Track02 | Test | 263 | 277 m | |

- 幀間隔都是 100 ms（10 Hz）。
- 重複影像（`image_sha256` 相同）：Track01 有 107 幀、Track02 有 82 幀。
- 所有序列用同一組內參：fx = 1040.18、fy = 1038.56、cx = 720.04、cy = 464.34。

## 3. 和投影片相比的新資訊（會影響設計）

1. **相機有畸變係數**：`D = [-0.0741, 0.0927, -0.0004, -0.0002, 0]`（plumb_bob 模型）。投影與反投影要先去畸變，不能只用 K。
2. **外參由官方提供**：`T_camera_from_ego` 接近投影片的 R_CAM_EGO_FORWARD，但有約 1.6° 的俯仰角，平移約 (0.08, −0.11, −0.09) m。我們合成場景用的 `cam_pos_ego` 只是假設值，要改用官方外參。
3. **pose 的意義**：`p_reference = T_reference_from_ego @ p_current_ego`。reference 是每個序列第一幀的 NDT pose，pose 是估計值（不是真值），且用「過去最近的一筆」補值（zero-order hold）。每幀另外給 `camera_timestamp_ns`、`source_pose_age_ms`，可以知道 pose 舊了多久。
4. **GT 版本 C4_0_FINAL（2026-12-09 更新）**：M02 有 1000 筆 TRACK、157 筆 IGNORE。
   - 被遮擋但主辦方能定位的活動車輛仍是 TRACK（遮擋缺口 ≤ 5 幀也算），所以遮擋時用預測位置繼續輸出可能有分。
   - 因為紅燈或排隊停下的活動車輛整段都是 TRACK，ID 要撐過停等。
   - 停放車及不參與交通的路邊臨停屬 EXCLUDED。是否參與交通不確定時依官方 IGNORE 標註處理。
5. **IGNORE 的官方規則**：每個 α 下，先讓預測與 TRACK 配對（TRACK 優先）；剩下的預測中，同類別、距離某個 IGNORE 物體 **2 m 以內**的，一對一移除。距離門檻固定是 2 m，**不隨 α 改變**。`mot/hota.py` 已改成同樣的規則（見第 4 節）。
6. 官方評估器聲明需要 Python 3.11，但在我們的容器（Python 3.10）實測可正常執行。

## 4. 已驗證

| 檢查 | 結果 |
| --- | --- |
| 官方 validator：`development_sample_submission.csv`（M02） | PASS，198 幀 |
| 官方 validator：Track01 `sample_submission.csv` | PASS，799 幀 |
| 官方評估器：空的 Dev 提交檔 | 0.0 分 |
| GT 直接當預測（oracle，零雜訊） | 官方 100.0；`mot/hota.py` 100.0 |
| GT 加上各軸 1 m 高斯雜訊 | 對齊前：官方 53.98、自寫 54.13；**對齊後兩者完全相同** |
| 18 種擾動情境交叉比對（`scripts/check_hota_official.py`） | 總分、Car／Scooter 各 α 的 HOTA、TP、FP、FN **差異全為 0**（run `track00_test_2612101400`） |

交叉比對的情境包含：空提交、oracle、0.3／1／2 m 雜訊、每 40 幀換 ID、兩條 track 合併、漏掉 30%、預測 IGNORE 物體（偏移 0／1.5／1.99／2.5 m）、類別錯、ROI 外與影像邊緣（測畸變投影）、類別互換、隨機 FP 加一台假的停放車。

觀察：把 157 個 IGNORE 物體偏移 2.5 m 輸出（超出 2 m 吸收半徑），分數從 100 掉到 92.99。被吸收的預測不扣分，但沒被吸收的就是 FP，代價不小。

正式分數仍以官方 `metric.py` 為準；自寫版本可以輸出更多細項（每個 α 的 TP／FP／FN、被吸收數），用在分析與合成測試。

## 5. 指令

```bash
scripts/dev.sh exec python scripts/check_hota_official.py   # 自寫 HOTA 與官方逐項比對
```

在容器內（資料唯讀掛載）：

```bash
cd /workspace/final/data/track02/dataset_track02
python -B validate_submission.py <submission.csv> --role development
python -B development/evaluate_development.py <submission.csv> --details
```

## 6. 下一步

1. ~~讓 `mot/hota.py` 和官方 `metric.py` 一致~~（2026-12-10 完成）。
2. 前端：2D 偵測＋去畸變＋3D 定位；先在 M02 上量化「中心誤差對距離」。
3. 把官方外參與畸變接進 tracker 的量測模型。
