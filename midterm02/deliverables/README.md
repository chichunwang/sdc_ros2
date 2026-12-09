# 交付草稿

| 交付 | 期限 | 執行者 |
| --- | --- | --- |
| 簡報（4–6 分鐘）email 至課程信箱 | 11/26 09:00 | 使用者 |
| Kaggle 最終 2 份提交選定 | 11/26 09:00（遲交至 12/03 23:59） | 使用者 |
| E3 `<ID1>_<ID2>_vslam.zip` | 12/03 23:59 | 使用者 |

zip 內容：整份程式（不含 data）、`result_1.csv`、`result_2.csv`、`vslam_report_<ID1>_<ID2>.pdf`、重現用 README。`result_*.csv` 必須取自 `outputs/run/` 中可追溯的 run，並記錄其 run ID 與 SHA256。

## 最終成績（2026-11-26，使用者回報）

| Track | 選定 run | Public | Private | 排名 |
| --- | --- | --- | --- | --- |
| 1 | `track01_full_2611161954`（D2，SHA 前 16 碼 `450f0d338c2d3093`） | 0.068 | **0.063** | 第 1 名 |
| 2 | `track02_full_2611190611`（F1＋learned，`7011b7043a72ea93`） | 0.152 | 0.547 | 第 2 名 |
| 2（未選） | `track02_full_2611230042`（guided，`6c154921e1f83ffc`） | 0.154 | **0.419** | Track2 所有提交中 Private 最好 |

E3 的 `result_1.csv`／`result_2.csv` 應取自上面兩個選定的 run（與 Kaggle 排行榜一致）。

## E3 報告（2026-11-30）

- `vslam_report_112611054.pdf`（29 頁，E3 要交的檔名）與可編輯的 `vslam_report_112611054.docx`。格式照 Midterm01 報告：標楷體＋Times New Roman、Cambria Math 公式、每章換頁、圖說「圖 N」、來源 [S1]–[S17] 在附錄 B。
- PDF 由 LibreOffice 轉出，標楷體以「教育部標準楷書」代替、Times New Roman 以 Liberation Serif 代替；在 Windows Word 開 .docx 另存 PDF，字型會和第一份報告完全相同。
- 重建（在 `midterm02/` 下，三步，不重跑任何 SLAM）：

```bash
sg docker -c "./scripts/dev.sh exec python deliverables/report_src/make_report_figs.py outputs/cache/report_figs"
sg docker -c "./scripts/dev.sh exec python deliverables/report_src/make_report_figs2.py outputs/cache/report_figs"   # 陀螺儀裁判、每一步改了哪裡、地圖重影（約 1 分鐘）
sg docker -c "docker build -t midterm02_report:lo deliverables/report_src"   # 第一次才需要
sg docker -c "docker run --rm -u $(id -u):$(id -g) -e MPLCONFIGDIR=/tmp -v $PWD:/work midterm02_report:lo python3 deliverables/report_src/make_report_diagrams.py outputs/cache/report_figs"
sg docker -c "docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work midterm02_report:lo python3 deliverables/report_src/build_report.py"
```

- 2026-11-30 補三張分析圖（`make_report_figs2.py`，數字在 `fig_stats2.json`）：7.5 節地圖重影（190 個反向重訪地點的兩趟點雲重疊率，D8 0.36 → P1 0.57 → 最終 0.54，與 dev109 逐點相同）、第 10 章 Track2 每一步改了路線的哪裡、12.1 節 Track1 陀螺儀裁判（8 個版本 5 秒航向和 Public 的 Spearman 0.99，與 dev126 相同）。12.1 表格原本寫「IMU 加速度一致性和 Public 完全同序」，已依 doc/03 的更正改成陀螺儀航向（加速度計只比位置時 Spearman 0.02）。順便修掉 LibreOffice 在第 4 章後多出的空白頁。
- 流程圖需要 `outputs/cache/report_fonts/NotoSerifCJKtc-*.otf`（從主機 Noto Serif CJK 的 .ttc 用 fontTools 抽出繁中字面，命令見 `make_report_diagrams.py` 開頭）。圖檔複本與來源對照在 `report_assets/`，圖中數字在 `outputs/cache/report_figs/fig_stats.json`。
- E3 壓縮檔（2026-11-30）：`~/miniforge3/bin/python deliverables/e3/make_e3_zip.py` → `/home/ee904-pro6000/rickysdc/asset/112611054_vslam.zip`（sdc 專案外）。
  根目錄放 `README.md`（來源 `e3/README.md`，重現說明）、報告 PDF、兩份 CSV、`MANIFEST.json`；程式在 `midterm02/`（含 7 個評分 run 的凍結程式 `provenance/` 與 DROID 權重），
  不含 data、outputs/run、AGENTS.md、doc/00、doc/04、官方投影片、簡報與 gaussian_splatting。
- 打包前用目前程式重跑 Track1：E21 `track01_full_2611300129`、D2 `track01_full_2611300132`；和評分版 Sim(3) RMS 0.0008 m（結果寫在 `e3/README.md` 第 7 節）。檢討見 doc/03「Private 成績公布後的檢討」。下表是選定前（11/22–11/25）的候選紀錄，保留原樣。

## 目前的最終提交候選（2026-11-22 更新）

最終兩份提交由使用者在 Kaggle 選定（每個 Track 各兩份，只看 Private）。

| Track | run（`outputs/run/`） | 版本 | Public | `result_*.csv` SHA256（前 16 碼） | 建議 |
| --- | --- | --- | --- | --- | --- |
| 1 | `track01_full_2611161954` | D2 | **0.068** | `450f0d338c2d3093` | 選 |
| 1 | `track01_full_2611161129` | gslam 0.3.0 基本 BA | 0.085 | `c582160f6ad2ffee` | 選（自寫流程代表） |
| 2 | `track02_full_2611190611` | **F1＋學習式特徵（SuperPoint／LightGlue，`droid_ba-4`、E28）** | **0.152** | `7011b7043a72ea93` | **新首選**（估計器本身的改進；局部一致性指標當初誤判） |
| 2 | `track02_full_2611200139` | F1＋`--weak-odom`（droid_ba-7） | **0.242** | `df35ea845c6d7118` | 第二份（learned＋weak 已跑：`track02_full_2611221753` 與 0.152 版本逐幀相同——學習式特徵已補上 weak-odom 修的斷點，weak-odom 找到 0 個斷點——不用上傳） |
| 2 | `track02_full_2611222041` | E29 ALIKED 取代 SuperPoint（droid_ba-11） | 0.265 | `710b0f5016507f15` | 不採用（重投影最小但形狀推錯方向） |
| 2 | `track02_full_2611222127` | E29 SuperPoint 8192 點（droid_ba-11） | 0.735 | `b3f1f49224f0c85e` | 不採用（弱特徵沿極線錯配，見 doc/03 E29） |
| 2 | `track02_full_2611222207` | E29 只開衝突處理 resolve（droid_ba-11） | — | `d00829124bf7cbe8` | 與 0.152 差 0.024 m，幾乎相同 |
| 2 | `track02_full_2611222238` | E29 重訪影像對 ＋ resolve（droid_ba-11） | — | `fa086aa884518063` | 風險偏高（k1 被拉偏、重投影 0.75 px） |
| 2 | `track02_full_2611222324` | E29 跳幀配對 ＋ resolve（droid_ba-11） | — | — | 不上傳（偏離大於 0.735 那份） |
| 2 | `track02_full_2611230042` | E29 投影引導（修正後，droid_ba-11） | 0.154 | `6c154921e1f83ffc` | 不採用（與 0.152 相當，無增益） |
| 2 | `track02_full_2611221450` | C1：分量融合（沿線 F1＋weak、橫向垂直 ×0.03＋weak）（`component_fuse-1`） | 0.289 | `df79511923b325ad` | 不採用（比兩個來源 0.242、0.254 都差；交叉驗證的橫向垂直改善沒有反映在 Public） |
| 2 | `track02_full_2611221343` | R1：F1＋weak 之後的路面沿線 pose graph（`road_pgo-1`） | 0.273 | `ca1c90b7866c13a6` | 不採用（Public 差 0.031；路面量測有隨距離的系統偏差，見 doc/03） |
| 2 | `track02_full_2611172344` | F1（droid_ba-1） | 0.254 | `a1b76d30c28ce3d8` | 備用 |
| 2 | `track02_full_2611191713` | F1 反向邊 σ ×0.03（droid_ba-5） | 0.255 | `98caadad075addc3` | 不再建議（沿線較差） |

各候選的優缺點見 [doc/03](../doc/03_GSLAM_DESIGN_AND_STATUS_20261116.md) 文末「你接下來要做的事」；重現命令見 [doc/05](../doc/05_MANUAL_RUNS_20261118.md)。
交付前要做：commit 目前的程式（E3 的程式要能重現選定的 run）；報告附上 DROID 在 GPU 上的浮點變異範圍（doc/03「可重現性驗證」）。

## 簡報草稿（2026-11-25）

- `midterm02_presentation_draft.pptx`：8 頁、約 5 分鐘，每頁有講稿（備忘稿）。`midterm02_presentation_draft.pdf` 是 LibreOffice 轉出的預覽（字型為替代字型，以 pptx 為準）。
- 第 1 頁的「學號 ________」要自己填。數字取自 doc/03、doc/06、README，Track2 圖用 `track02_full_2611171900`（D2）與 `track02_full_2611190611`（0.152）。
- 重建：`slides_src/make_figs.py`（圖）＋`slides_src/build_deck.js`（pptxgenjs）；命令寫在兩個檔案開頭。

## 簡報（2026-11-26，Midterm01 版型，取代上面的草稿）

- `midterm02_presentation.pptx`：8 頁、約 5 分鐘（含 22 秒比較影片與 24 秒 RViz 影片），每頁有講稿（備忘稿）；字型為微軟正黑體。`midterm02_presentation.pdf` 是 LibreOffice 預覽（替代字型、影片只顯示封面，以 pptx 為準）。
- 結構：標題 → 成果（Track2 分數演進＋俯視圖）→ 軌跡演進比較影片 → RViz 實際畫面影片 → 四個自己的方法各一頁（Observation／Key Idea／Method，右邊兩張證據圖或表）：相機自校正、相機高度校正 LoGeR 尺度、反向重訪只用可信分量、DROID 位姿＋全解析度 BA。
- 圖：`slides_src/make_figs.py`（從既有 run 算，不重跑；數字存在 `slides_assets/fig_stats.json`）。
- 影片：`slides_src/make_compare_video.py` 把 D1 → D2 → D6 → D8 → P1 → F1 → F1＋weak → F1＋learned 依序變形（各版本 Sim(3) 對齊到最終版本），右邊同步顯示 Public 與頭尾距離（`slides_assets/compare_stats.json`）；中文字型取自主機的 Noto Sans CJK。容器產生畫面，主機用 imageio-ffmpeg 的 ffmpeg 編成 H.264（命令在檔案開頭），輸出 `slides_assets/track2_compare.mp4`。`make_video.py`／`track2_video.mp4` 是前一版（前鏡頭＋軌跡），簡報已不使用。
- RViz 實際畫面：`slides_src/rviz_record.rviz`（整條路線斜俯視、點雲半透明、軌跡抬高 6 單位只為顯示）開第二個 RViz 視窗，`scripts/dev.sh replay outputs/run/track02_full_2611190611 --ref outputs/run/track02_full_2611171900 --step 4 --fps 12` 重播，主機用 ffmpeg x11grab 錄視窗，再裁出 3D 畫面、疊上放大的前鏡頭與中文圖例、4 倍速 → `slides_assets/track2_rviz.mp4`（24 秒）。
- 舊的 `midterm02_presentation_draft.*` 是前一版草稿，寄出的應該是 `midterm02_presentation.pptx`。
- `slides_assets/fig_pipeline.png／.pdf`：Track2 整條處理鏈的 pipeline 圖（16:9，橘色＝自己做的、灰藍＝現成元件，下方是每一步的 Public），由 `slides_src/make_pipeline_fig.py` 產生；簡報沒有放，被問到時可以直接打開。
- `midterm02_architecture_QA.md`：上台前複習用（不寄出）——整條處理鏈的架構圖、每個檔案的用途與現成／自寫、每一步的證據數字、16 個可能被問的問題與回答、數字速查。

## 簡報講稿改版（2026-12-03）：「DROID 很強，為什麼還要加東西？」

- `5_112611054_Midterm02.pptx`（9 頁）：以使用者上傳的 `5_112611054_Midterm02.pptx` 為底，由 `slides_src/revise_deck_motivation.py <輸入> <輸出>` 產生；`.pdf` 是 LibreOffice 預覽（`slides_lo:tmp` 容器）。
  - 新增第 3 頁：DROID 擅長什麼、它依賴的五個假設、Track2 為什麼每個都不成立、各由哪一步補上（附 Public）。
  - 四個方法頁右上加「DROID 盲點 ①②④⑤」標籤，對應第 3 頁的表；盲點 ③（閉環）在軌跡影片那頁口述。
  - 每頁備忘稿都改寫成「先講問題（動機），再講做法與證據」；照舊版語速估算約 5.9 分鐘。投影片的其他內容沒動。
- `5_112611054_Midterm02_講稿.md`：同一份逐字稿，加上五個盲點的對照表與「為什麼不換掉 DROID／為什麼不調高 DROID 解析度／為什麼不只用自己的 BA」等追問的回答。

## 報告補充（2026-12-03）

- 第 7.2 節補上反向配對的選取規則與 GICP 閘門門檻（程式自動配對，門檻全線統一，不逐點人工核對；數值同 `scripts/opposite_pgo.py`）。報告仍為 29 頁，第 10 頁起分頁不變。
- 重建 `vslam_report_112611054.docx/.pdf` 與 E3 zip（`asset/112611054_vslam.zip`，SHA256 `8b7cd3ce7111c8235bb923af871d4da52c0c9eb4a741af73caec720b14cbf547`）。舊版報告與舊 zip（SHA256 `71837167…`）備份在 `outputs/cache/report_bak_2612031/`。
- 同日稍後：E3 zip 精簡為「只放產生兩份提交實際用到的程式」（39 個檔案，18.5 MB），拿掉 doc、tests、report_src、provenance、starter 副本與未採用的實驗程式；`deliverables/e3/README.md` 第 1 節改成目錄樹。新 zip SHA256 `e934f15a5fbf4256092d2e7ad4dff71a2975b0276b70804301f04398c104e548`（取代上面的 `8b7cd3ce…`）。解壓後在容器內逐一執行各入口的 `--help`，import 都正常。
- 再之後：依使用者決定放回評分版快照。`provenance/<run>/` 只放各 run 用到的檔案（在快照內由入口追 import）、當時的建置檔、`test_info.json` 與 `source_manifest.json`；135 個快照檔的 SHA 都和 manifest 一致，各快照入口 `--help` 可載入。最終 zip：188 個檔案，18.9 MB，SHA256 `11f2ff2a0d35fe4a925396d6eae983f800b73ebb0d791e6052fa57dede34efd4`（取代 `e934f15a…`）。
