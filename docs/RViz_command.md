你好，Ricky

沒忘記，這些工作標準都記在記憶裡：

- 盡量自己迭代改進。
- 依分析圖表和 RViz 的觀察，找出不合理的地方來改算法。
- 只有確定最佳化，或遇到需要你知道的關鍵節點時才上傳。

接下來的迭代我會照這個標準進行，包括用 RViz 看軌跡。

我先看 RViz 容器和重播腳本的設定，再把目前最好的 9c 在 S01 上的結果開起來給你看。

RViz 容器用的是 `osrf/ros:humble-desktop` 映像。剛才的查詢沒有找到它，新機器可能還沒下載過。我確認映像和桌面顯示的授權檔在不在。

桌面會話和授權檔都已就緒，但新機器還沒有 RViz 映像 `osrf/ros:humble-desktop`，我正從 Docker Hub 背景下載（約 1–3 GB），這是專案 compose 檔原本就有的服務。

下載完成後，我會先說明重播工具的畫面：左邊是偵測框與軌跡 ID，3D 畫面則有尾巴、量測方塊與評分範圍。Track01 沒有 GT，所以不會出現綠色和紅色圓盤，那只在 Dev（M02）才有。

RViz 的映像還在下載，完成後會自動通知我，我再把 9c 在 S01 的結果開在你的桌面上，並教你自己怎麼開。

映像下載完成。現在把 9c 在 S01 的結果用 RViz 開起來，以每秒 5 幀重播。

你好，Ricky

RViz 已經在你的桌面開起來了，正在重播目前最好的 9c 在 S01 的結果。從紀錄看，RViz 有用到 GPU（OpenGL 4.6），重播程式也讀到了 478 幀並開始播放。我看不到你的螢幕，如果桌面上沒有出現 RViz 視窗，請告訴我。

**畫面上看什麼**

- **左側影像**：每幀的偵測框和輸出的軌跡 ID。
- **3D 畫面**：
  - 輸出的軌跡是球加上 3 秒尾巴，藍色是汽車、橘色是機車。
  - 淡色小方塊是所有量測。
  - 另外有評分範圍框（x 0–80 m、y ±35 m）和相機視野的扇形。
- **值得看的地方**：
  - 約 f380–440：右側的汽車離開畫面、機車反方向進來，這就是 `same_class` 修正的案例。
  - 中段：機車群一起穿越的時候。
  - 遠處：對面路口那排停著的車和騎士有沒有被輸出。

**沒有 AI 時自己開的方法**

在桌面開一個終端機，先進入專案資料夾：

```bash
cd ~/rickysdc/code_base/sdc_ros2/final
```

重播一個 run（以 9c、S01 為例）：

```bash
scripts/dev.sh replay outputs/run/track01_full_2612120029 --tag submission_1 --seq S01 --fps 5
```

這個指令會在 RViz 還沒開時自動把它開起來，再開始播放。常用的參數：

| 參數 | 用途 |
| --- | --- |
| `--seq S01`／`S02` | Track01 的兩段序列；Track02 是 `M01`／`M03`／`M04` |
| `--tag submission_1` | Track01 的輸出；Track02 用 `submission_2` |
| `--tag dev_submission --seq M02` | 看 Dev，會多出 GT：綠色是 TRACK、紅色是 IGNORE |
| `--fps 5` | 播放速度；想看清楚可以調到 2 |
| `--start 300` | 從第 300 幀開始 |
| `--once` | 只播一次，不循環 |

其他會用到的指令：

```bash
ls -t outputs/run | head
```

列出最新的 run，各 run 代表哪個版本可以對照 doc 05 的表格。

```bash
scripts/dev.sh rviz
```

RViz 視窗被關掉、或畫面卡住時，用這個重開。

```bash
scripts/dev.sh rviz-stop
```

用完關掉 RViz。

常見問題：如果出現 `permission denied ... docker.sock`，代表這個終端機還沒拿到 docker 群組權限。重新登入一次就好，或者在指令前後包一層，例如：

```bash
sg docker -c "scripts/dev.sh replay outputs/run/track01_full_2612120029 --tag submission_1 --seq S01 --fps 5"
```

這些用法也寫在 `final/README.md` 第 19、53 行。

接下來我會照工作標準，從第 1 項「定位雜訊模型」開始：先用分析圖表找出 S01／S02 軌跡不平順、不合理的地方，有值得上傳的版本再告訴你。你在 RViz 看到任何奇怪的地方，也可以直接告訴我幀號，我會優先查。

關閉RViz 
```bash
scripts/dev.sh rviz-stop
```