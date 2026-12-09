#!/usr/bin/env python3
"""Build the Midterm02 E3 report (Word, then PDF via LibreOffice) in the Midterm01 report format.

Run from midterm02/ (figures first: make_report_figs.py and make_report_figs2.py in the vslam container,
make_report_diagrams.py here):
  sg docker -c "docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work midterm02_report:lo \
      python3 deliverables/report_src/build_report.py"
Outputs: deliverables/vslam_report_112611054.docx / .pdf, figures copied to deliverables/report_assets/.
Every number comes from outputs/run/*/test_info.json, doc/03, doc/06 or outputs/cache/report_figs/fig_stats*.json.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_kit import (Report, t, W, B, sub, sup, subsup, frac, sqrt, delim, nary, lim_low, acc, mat,  # noqa: E402
                      sp)

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / 'outputs/cache/report_figs'
ASSETS = ROOT / 'deliverables/report_assets'
OUT = ROOT / 'deliverables/vslam_report_112611054.docx'
S = json.load(open(FIG / 'fig_stats.json'))
S.update(json.load(open(FIG / 'fig_stats2.json')))   # make_report_figs2.py: gyro referee, step moves, ghosting
GS_FIG = ROOT / 'gaussian_splatting/outputs/run/track02_full_2611280631/analysis/04_best_median_worst.png'

ASSETS.mkdir(exist_ok=True)
used = {}


def fig(name):
    src = GS_FIG if name == 'gs' else FIG / name
    dst = ASSETS / ('fig_gs_track2_best_median_worst.png' if name == 'gs' else name)
    shutil.copyfile(src, dst)
    used[dst.name] = str(src.relative_to(ROOT))
    return dst


R = Report()
WIDTHS = {'fig_distortion.png': 12.8, 'fig_loger_height.png': 13.5, 'fig_score_evolution.png': 15.0,
          'fig_step_changes.png': 14.3, 'fig_ghosting.png': 14.5}
_figure = R.figure
R.figure = lambda path, caption, width_cm=None: _figure(path, caption, width_cm or WIDTHS.get(Path(path).name, 17.0))

# =====================================================================================================  cover
R.title('前鏡頭影像與 LoGeR 點雲的視覺 SLAM')
R.meta('SDC Midterm02 Visual SLAM Report')
R.meta('王祈淳　112611054　機械系大四')
R.meta('個人完成　工作貢獻 100%　2026 年 11 月 30 日')
R.para('這次專題中，我只用前鏡頭影像、官方提供的逐幀 LoGeR 點雲與相機內參（Track1 另有 IMU），估計每一張影像的 '
       'camera-to-world 位姿。沒有 LiDAR，也沒有地圖；軌跡的形狀必須完全由影像與重建點雲自己決定，再由 Kaggle 以 Sim(3) '
       '對齊後的 ATE 評分。')
R.para('我先依官方 starter 的流程，自己寫了一套 GPU 視覺引導幾何 SLAM（以下稱 gslam）；之後把公開的 DROID-SLAM 當成前端，'
       '並在它於本資料失敗的地方逐一加入自己的修正：相機自校正、用相機高度校正 LoGeR 尺度、先粗修再細修的閉環、反向重訪約束，'
       '以及全解析度 BA 與學習式特徵。每一項改動都單獨跑完整路線、單獨提交，報告中列出改動前後的分數。')
R.table([['Track', '影像數', 'baseline', 'Public Score', 'Private Score', '名次'],
         ['Track1', '1314', '0.955', '0.068', '0.063', '第 1 名'],
         ['Track2', '4206', '0.658', '0.152', '0.547', '第 2 名']],
        [2.6, 2.2, 2.6, 3.2, 3.2, 3.2], 'lrrrrr')
R.para('本表列出我記錄的 Kaggle 選定提交成績；baseline 取自排行榜的 baseline 列。Track2 我沒有選到的 guided 版本'
       '（Public 0.154）Private 為 0.419，比選定的 0.547 好 0.128 m，而兩份的 Public 只差 0.002；第 13 章檢討這次選擇。')
R.para('這次開發讓我最需要注意的是：沒有 ground truth 時，殘差變小、某個自我一致性指標變好，或 Public 進步，都不足以證明'
       '整條路線更準。後續章節依照我看到的現象，說明我怎麼判斷問題、採取什麼處理、用什麼證據確認，以及哪些部分仍缺少驗證。')

# =====================================================================================================  1 task
R.h1('1 任務與資料')
R.h2('1.1 我要估計的量')
R.para('每張影像 *i* 要輸出一個 camera-to-world 的 4×4 位姿，相機軸為 OpenCV（x 向右、y 向下、z 向前）：')
R.equation(sub(B('T'), t('i')) + t('=') + delim(mat([[sub(B('R'), t('i')), sub(B('p'), t('i'))],
                                                     [sup(B('0'), W('⊤')), W('1')]]), '[', ']'))
R.para('評分只取位置 *p*_{i}。整條軌跡先用一組 Sim(3)（尺度 *s*、旋轉 **R**、平移 **t**）對齊到 GT，再計算均方根誤差：')
R.equation(W('ATE') + t('=') + lim_low(W('min'), t('s,') + B('R') + t(',') + B('t')) +
           sqrt(frac(W('1'), t('N')) + nary('∑', t('i=1'), t('N'),
                sup(delim(t('s') + B('R') + sub(B('p'), t('i')) + t('+') + B('t') + t('−') + sub(B('g'), t('i')),
                          '‖', '‖'), W('2')))))
R.para('其中 *g*_{i} 是由 LiDAR 位姿與 LiDAR-to-camera 外參得到的 GT，學生看不到。*s*、**R**、**t** 整條軌跡只算一組'
       '（Umeyama 封閉解），所以起點、軸向和整體尺度不會被扣分；沿路累積的漂移、轉角錯誤、路段被拉長或壓縮、繞圈沒有閉合'
       '則會被扣分。平方讓少數大錯的代價特別高。[S1]')
R.h2('1.2 兩條 Track 的可用輸入')
R.table([['項目', 'Track1', 'Track2'],
         ['影像', '1314 張、10 Hz、1440×928', '4206 張、10 Hz、1440×928'],
         ['路線', '約 247 m，同方向繞三圈', '約 2.1 km，只在最後回到起點'],
         ['IMU', '有（100 Hz，時間戳為 bag 接收時間）', '無'],
         ['Public／Private 幀數', '132／1182', '421／3785'],
         ['排行榜 baseline', '0.955', '0.658']],
        [4.0, 6.5, 6.5])
R.para('LoGeR 點雲在相機座標、OpenCV 軸，每份約 6.2 萬點，投影後是規則的 315×196 格點。官方說明它的尺度只「大約是公尺」、'
       '逐幀略有差異，而且包含天空。我沒有使用 GPS、外部地圖、衛星影像或往年資料；Track1 的 IMU 只拿來當獨立裁判，'
       '沒有進入最終提交的估計。[S1, S2]')
R.h2('1.3 規則與我的取捨')
R.para('官方允許以開源系統與公開預訓練模型為起點，但只原樣執行、只調參數或多跑幾次挑最好，貢獻為 0 分。因此我把每一項改動'
       '單獨跑完整路線、只提交一次，並記錄「改動前 → 改動後」的分數。starter README 有一句「不得以完整 SLAM／SfM 系統產生提交」，'
       '與投影片和 Kaggle 頁面的規定不同；我依投影片與 Kaggle 頁面的規定使用 DROID-SLAM，並在第 15 章列出版本、授權與我的改動。[S1]')
R.para('Public 只是一小段連續路線（Track2 為 421 幀），我不推測它落在哪一段，也不用 Public 分數調參數。每次執行都建立新的 run '
       '目錄，凍結程式快照、參數、亂數種子與輸入 SHA256；結果 CSV 都通過格式檢查（列數與 timestamp 與 sample 完全一致、旋轉矩陣合法），'
       '但格式通過不代表精度已驗證。[S2, S3]')

# =====================================================================================================  2 overview
R.h1('2 整體流程總覽')
R.figure(fig('dia_pipeline.png'),
         '整體流程。左側為官方輸入；(1) gslam 是我自己寫的 SLAM，它的相機自校正、閉環幀對與 SIFT 軌跡供後段使用。Track1 只需要 '
         '(1)＋DROID-SLAM；Track2 再接上 D8、反向重訪約束與全解析度 BA。灰色為輸入或輸出，淺綠為現成系統加上我的改動，淺藍為自寫程式。')
R.para('Track1 路線短、三圈都經過同一條路，閉環很密。原樣的 DROID-SLAM 已經是 0.085，主要誤差來自相機的殘餘畸變；'
       '所以最終版只把 (1) 估出的畸變先用來校正影像，再交給 DROID-SLAM。[S4]')
R.para('Track2 長 2.1 km、幾乎不重複，而且沒有 IMU。原樣的 DROID-SLAM 是 25.065，比 baseline 差 38 倍。我依序處理畸變、'
       'LoGeR 尺度、頭尾閉環、反向重訪路段，最後在原解析度做 BA；每一步只改一件事，並以獨立的 run 提交。[S5, S6]')
R.para('兩個 Track 共用同一套 (1)。它不是最終輸出，而是提供 DROID-SLAM 沒有的資訊：相機模型、經過點雲驗證的閉環，'
       '以及原解析度的特徵軌跡。')

# =====================================================================================================  3 gslam
R.h1('3 自寫的 gslam：前端與後端')
R.h2('3.1 每幀前端')
R.figure(fig('dia_gslam.png'),
         'gslam 每幀與 keyframe 的處理。點雲與影像分開前處理，再在 GPU 上配準到局部子圖；keyframe 進行閉環與 pose graph，'
         '最後做 BA 與相機自校正。[S7]')
R.para('ICP／GICP 只會收斂到初值附近，轉彎時等速模型的預測容易把配準帶到錯的解，所以我先用影像給初值。車輛移動時用 '
       'Essential matrix（RANSAC＋recoverPose）求旋轉與平移方向，它只用 2D 對應、不受 LoGeR 深度誤差影響；平移長度再用上一幀的 '
       'LoGeR 深度估計。幾乎靜止（特徵位移中位數小於 2 px）時 Essential matrix 退化，改用 PnP。[S7]')
R.para('點雲配準的最近鄰、鄰域共變異數與 H、g 累加，都是我用 CuPy 在 GPU 上實作的。以 GICP 為例，source 點 **p** 轉到世界座標 '
       '**q** = *s***Rp** + **t** 後，對最近的子圖點 **m** 的殘差與權重為：')
R.equation(B('r') + t('=') + B('q') + t('−') + B('m') + sp() +
           B('M') + t('=') + sup(delim(sub(B('C'), t('m')) + t('+') + sup(t('s'), W('2')) + B('R') + sub(B('C'), t('p')) +
                                       sup(B('R'), W('⊤'))), t('−1')))
R.para('兩邊的共變異數都正則化成「一小片平面」，再加上 Cauchy 權重降低錯誤對應的影響；對應距離分兩階段由 1.0 m 縮到 0.4 m。'
       '配準結果要同時通過 fitness、inlier RMSE、資訊矩陣最小特徵值，以及「配準的相對旋轉與影像估計一致」等檢查才接受。'
       '旋轉不受點雲尺度影響，所以最後一項是獨立的驗證。[S7]')
R.h2('3.2 閉環、pose graph 與 BA')
R.para('閉環以 GPU 描述子投票找候選，再用影像（Essential、PnP 內點）與點雲配準兩種方法驗證，全部通過才加入 GTSAM 的 pose graph。'
       '第一版只有稀疏閉環（Public 0.369）。我看到同一路段在不同圈的里程計長度不一致（長度比的對數標準差 0.118）後，改成每個 '
       'keyframe 都嘗試跨圈閉環、閉環位姿以影像為先驗、里程計邊沿行進方向放寬，Public 降到 0.144。[S7]')
R.para('之後我加入 bundle adjustment（BA）：每幀位姿與每條特徵軌跡的 3D 點一起最佳化，讓它們同時解釋所有像素觀測，'
       '局部形狀就由影像決定，LoGeR 深度只剩下提供初值的角色。重投影殘差為：')
R.equation(sub(B('e'), t('ij')) + t('=') + sub(B('u'), t('ij')) + t('−') +
           t('π') + delim(B('K') + t(',') + sup(sub(B('T'), t('i')), t('−1')) + sub(B('X'), t('j'))))
R.para('*u*_{ij} 是第 *j* 個點在第 *i* 張影像的像素位置，π 是相機投影。相鄰幀的邊刻意放得很鬆（旋轉 0.01 rad、平移 0.05），'
       '只用來固定整體尺度；視差小於 1° 的軌跡不用，第一輪後剔除誤差超過 4 px 的觀測再解一次。Track1 的 Public 由 0.144 降到 '
       '0.085，重投影誤差中位數 1.40 → 0.39 px。[S7]')
R.table([['gslam 版本（Track1）', '改動', 'Public'],
         ['0.1.0', '稀疏閉環、等向的里程計不確定度', '0.369'],
         ['0.1.0（新設定）', '密集跨圈閉環＋影像先驗閉環＋沿行進方向放寬', '0.147'],
         ['0.2.0', '＋相鄰幀深度比的尺度圖', '0.144'],
         ['0.3.0', '＋bundle adjustment', '0.085'],
         ['0.9.0（E21）', '＋相機自校正（第 4 章）', '0.073']],
        [3.8, 10.2, 3.0], 'llr')
R.para('這條完全自寫的路線在 Track1 已經接近排行榜前段；但在 Track2 只有 12.487（第 5.3 節），所以 Track2 的主幹改用 DROID-SLAM，'
       'gslam 則提供相機模型、閉環與特徵軌跡。')

# =====================================================================================================  4 self-calibration
R.h1('4 相機自校正')
R.h2('4.1 兩個不同的方法有相同的誤差')
R.para('我拿原樣的 DROID-SLAM 和自己的 BA 比較 Track1：兩者原理完全不同（稠密光流對稀疏特徵），軌跡卻只差約 4 cm，'
       '而 Public 誤差是 8.5 cm。大部分誤差是兩者共有的，而它們唯一共用的輸入是影像與官方的針孔內參，所以我懷疑內參。[S8]')
R.h2('4.2 把畸變當成 BA 的變數')
R.para('在前進運動下，沒有校正的徑向畸變會被 BA 吸收成軌跡與結構的系統性變形（碗形效應），重投影殘差卻仍然正常，'
       '平常的殘差檢查抓不到。我在 BA 裡把主點與徑向畸變當變數（GTSAM Cal3DS2）：')
R.equation(sub(B('x'), t('d')) + t('=') + sub(B('x'), t('n')) +
           delim(W('1') + t('+') + sub(t('k'), W('1')) + sup(t('r'), W('2')) + t('+') + sub(t('k'), W('2')) +
                 sup(t('r'), W('4'))) + sp() + sup(t('r'), W('2')) + t('=') + subsup(t('x'), t('n'), W('2')) + t('+') +
           subsup(t('y'), t('n'), W('2')))
R.para('第 1 輪用官方針孔內參，第 2、3 輪放開 *c*_{x}、*c*_{y}、*k*_{1}、*k*_{2}，焦距與切向畸變固定。估出的畸變再拿去校正影像，'
       '交給 DROID-SLAM；DROID-SLAM 本身沒有參與估計。Public：Track1 0.085 → 0.068，Track2 25.065 → 3.318。[S8]')
R.figure(fig('fig_distortion.png'),
         '自校正估出的徑向畸變。左：Track1（E21）與 Track2（最終 BA）各自估出的曲線幾乎重合，半徑 0.5 處約 %.1f px，'
         '影像角落回到約 0；右：Track2 影像上的畸變場（箭頭放大 25 倍），白色叉號為官方主點，橘色十字為自校正主點。[S8, S17]'
         % S['distortion_r05_px_Track1'])
R.h2('4.3 我怎麼確認這組畸變是真的')
R.table([['檢查', '結果', '代表什麼'],
         ['BA 代價', '31 萬個觀測只多 4 個參數，代價降 12.5%', '過擬合解釋不了'],
         ['前後兩半各自估計', '*k*_{1}：−0.0574／−0.0572；*k*_{2}：+0.0894／+0.0866', '觀測互不重疊卻一致'],
         ['陀螺儀（Track1）', '偏航角速度差 0.0059 → 0.0049 rad/s', '獨立量測支持'],
         ['DROID 用校正後影像', 'IMU 一致性 0.120 → 0.112；兩系統差 4.4 → 2.9 cm', '沒參與估計的系統也往同方向修正'],
         ['兩條 Track', 'T1：*c*_{y} 455.1、*k*_{1} −0.0557；T2：*c*_{y} %.1f、*k*_{1} %.4f' %
          (S['calib_T2_final']['cy'], S['calib_T2_final']['k1']), '官方 *c*_{y} 464.3、無畸變'],
         ['焦距', '全段一起估 *f*_{y} 1024.7、兩半各自約 1036', '和其他參數耦合，所以固定；*f*_{x} 經陀螺儀檢查誤差 ≤ 0.16%'],
         ['鉛垂線法', '分不出有無這組畸變', '中段接近沿半徑等比例縮放，直線仍直，不是反證']],
        [3.6, 8.2, 5.2])

# =====================================================================================================  5 scale
R.h1('5 用相機高度校正 LoGeR 尺度')
R.h2('5.1 直接給 LoGeR 深度反而變差')
R.para('D2 仍是單目，沒有絕對尺度。我第一個想法是把 LoGeR 深度當 DROID-SLAM 的 RGB-D 先驗（D5），結果 Public 由 3.318 變成 '
       '11.463。外部模型的輸出不能直接當真值。'
       'LoGeR 速度 ÷ 影像速度（D5 ÷ D2）代表 LoGeR 各段的尺度偏差；它和 LoGeR 自己量到的相機離地高度，在 100 幀平均下相關 '
       '%.3f。相機固定在車上，真實高度不變，所以高度的起伏（中位數的 %.2f–%.2f 倍）就是 LoGeR 的尺度偏差。'
       % (S['scale_height_corr'], S['height_ratio_range'][0], S['height_ratio_range'][1]))
R.figure(fig('fig_loger_height.png'),
         '上：同一台相機的兩幀 LoGeR 點雲側視圖，量到的相機高度差約 1.8 倍（第 82 幀為中位數的 1.33 倍，第 3492 幀為 0.73 倍），'
         '整個點雲跟著放大或縮小；下：整條路線 100 幀平均的 LoGeR 尺度 ÷ 影像尺度（橘）與 LoGeR 相機高度（藍），相關 %.3f。[S5, S17]'
         % S['scale_height_corr'])
R.h2('5.2 每幀乘上高度比')
R.equation(sub(t('s'), t('i')) + t('=') + frac(sub(W('median'), t('k')) + delim(sub(t('h'), t('k'))),
                                               sub(acc(t('h')), t('i'))) + sp() +
           sub(acc(t('h')), t('i')) + t('=') + sub(W('median'), delim(t('k−i'), '|', '|') + t('≤15')) + delim(sub(t('h'), t('k'))))
R.para('每幀深度乘上 *s*_{i} 後才當 DROID-SLAM 的弱先驗。*h̃*_{i} 取前後 15 幀的中位數，是因為單幀地面擬合約有 ±10% 的雜訊；'
       '地面擬合失敗的幀用鄰近幀的值。D6 的 Public 為 2.481，比 D2 好。另一個獨立證據是：我的 gslam 里程計（SIFT＋ICP，與 DROID '
       '無關）乘上同一組係數後，和 D8 的差由 1.69 m 降到 1.23 m。[S5]')
R.h2('5.3 連乘的小偏差')
R.para('gslam 原本用「相鄰幀深度比」一幀一幀連乘出尺度圖。這個比值每幀平均偏 +0.25%；Track1 只有 1314 幀又有密集閉環，看不出來，'
       'Track2 有 4206 幀，累積到 e^{10.4}，175 個閉環也拉不回來，E21 在 Track2 只有 12.487。改用相機高度（每幀獨立量測、不累積）'
       '後，E27 為 2.201。之後只要是連乘或累加的量，我都先檢查它有沒有系統偏差。[S6]')

# =====================================================================================================  6 loop
R.h1('6 閉環：先粗修、再細修')
R.h2('6.1 頭尾差 33 m')
R.para('D6 的起點和終點差了約 33 m，但影像確認兩者是同一個地方。D7 把 gslam 找到的 177 對重訪 keyframe 直接當閉環邊交給 '
       'DROID-SLAM，街區兩圈的偏差由 13.5 m 降到 6.7 m，頭尾仍差約 34 m。原因是 DROID-SLAM 的全域 BA 只會連「目前估計中相近」的 '
       'keyframe，光流也需要初值夠近才找得到對應。[S5]')
R.h2('6.2 做法')
R.para('我先讓 177 對閉環 keyframe 各用 SIFT＋LoGeR 深度做 PnP，量出相對位姿（177 對全部成功），再用 SE(3) pose graph 粗修：')
R.equation(lim_low(W('min'), t('{') + sub(B('T'), t('i')) + t('}')) +
           nary('∑', t('i'), None, subsup(delim(W('log') + sup(delim(sup(sub(B('Z'), t('i,i+1')), t('−1')) +
                                                                   sup(sub(B('T'), t('i')), t('−1')) +
                                                                   sub(B('T'), t('i+1'))), W('∨')), '‖', '‖'),
                                           sub(B('Σ'), t('i')), W('2'))) + t('+') +
           nary('∑', t('(a,b)∈ℒ'), None, sub(t('ρ'), W('H')) +
                delim(subsup(delim(W('log') + sup(delim(sup(sub(B('Z'), t('ab')), t('−1')) + sup(sub(B('T'), t('a')), t('−1'))
                                                        + sub(B('T'), t('b'))), W('∨')), '‖', '‖'),
                             sub(B('Σ'), W('L')), W('2')))))
R.para('相鄰邊的標準差與行駛距離的平方根成正比（把漂移當成隨機漫步），閉環邊加上 Huber 穩健核 ρ_{H}。粗修後的位姿寫回 '
       'DROID-SLAM，再跑一次全域 BA，並強制加入閉環的光流邊，讓 DROID-SLAM 在收斂範圍內做細修。[S5]')
R.figure(fig('fig_loop.png'),
         'D6 與 D8 的俯視軌跡（各自以 Sim(3) 對齊到最終版本，依路長換算為近似公尺）。右圖放大起終點：頭尾距離由 %.1f m 降到 '
         '%.1f m；PnP 量到的實際起終點相距約 3.3 m。[S5, S17]' % (S['start_end_gap_D6'], S['start_end_gap_D8']))
R.h2('6.3 結果')
R.para('頭尾距離 33.3 → 4.1 m，去程與回程之間的距離 26.0 → 4.7 m，約是一個對向車道寬，這個值才合理；Public 2.481 → 1.466。'
       '這一步讓我學到：局部最佳化有收斂範圍，離太遠時要先用粗的全域方法把它拉進範圍。')

# =====================================================================================================  7 opposite
R.h1('7 反向重訪約束')
R.h2('7.1 沒有約束的路段')
R.para('Track2 約 55%% 的路線是同一條路來回各走一次。同方向重訪因為有閉環，兩次的相機高度只差約 0.01 m；反向重訪卻差中位數 '
       '%.2f m、最大 %.2f m。反向時影像看的是物體的另一面，特徵接不起來，這些路段完全沒有約束。[S6]'
       % (S['opp_dz_median_abs_D8'], S['opp_dz_max_abs_D8']))
R.figure(fig('fig_opposite.png'),
         '上：同一段路的去程第 1185 幀與回程第 2895 幀，視線方向相反；下：%d 對反向配對的高度差（去程 − 回程），D8 中位數 %.2f m，'
         '加入反向約束後的 P1 為 %.2f m。高度以最終軌跡的主平面法向計算。[S6, S17]'
         % (S['opp_pairs'], S['opp_dz_median_abs_D8'], S['opp_dz_median_abs_P1']))
R.h2('7.2 兩趟各拼子圖再配準')
R.para('配對由程式在 D8 軌跡上自動選，沒有人工指定地點：每 10 幀取一幀，在時間相隔超過 300 幀的幀中，找行進方向夾角大於 150°、'
       '水平距離小於 8 m 的最近一幀。GICP 只在這些配對上執行；逐幀運動交給 DROID，同方向重訪交給閉環。'
       '每對配準結果要通過固定閘門才採用：內點比例至少 3%，旋轉修正不超過 5°，垂直修正不超過 2 m，橫向修正不超過 4 m。'
       'small_gicp 回報的 converged 不當閘門，因為留出驗證中未收斂的配對同樣一致。這些門檻對整條路線統一套用，不逐點核對。[S6]')
R.para('兩側各取「駛近該點」的 45 幀 LoGeR 點雲，先做相機高度正規化，並用自校正的內參修正光線方向，拼成半徑 20 m 的子圖；'
       '再用 small_gicp 的 GICP 量兩趟的相對位姿。一共 190 對，通過閘門的有 158 對。LoGeR 點雲是用官方內參反投影的，自校正的 '
       '*c*_{y} 差約 9–11 px（約 0.6° 俯仰），反向兩側會變成約 1.3° 的假相對俯仰，所以這一步不能省。[S6]')
R.h2('7.3 只信任可信的分量')
R.figure(fig('dia_opposite.png'),
         '方法示意。LoGeR 的深度比例誤差讓兩側的點各沿自己的視線被推遠；橫向分量同向、相減抵消，沿線分量相反、相減加倍。'
         '圖中箭頭只是示意，不是實測向量。')
R.para('實測沿線分量全部偏同一邊 1.4–2 m，是系統偏差；垂直分量的配準修正則和 D8 的高度差相關 −0.96。因此反向邊在局部座標系只約束'
       '垂直、橫向、俯仰與側傾，沿線與航向給極大的不確定度：')
R.equation(sub(B('Σ'), W('opp')) + t('=') + sub(B('R'), W('loc')) + W(' diag') +
           delim(subsup(t('σ'), W('along'), W('2')) + t(',') + subsup(t('σ'), W('lat'), W('2')) + t(',') +
                 subsup(t('σ'), W('up'), W('2')) + t(', …')) + sup(sub(B('R'), W('loc')), W('⊤')) + sp() +
           sub(t('σ'), W('along')) + t('≫') + sub(t('σ'), W('lat')) + t(',') + sub(t('σ'), W('up')))
R.h2('7.4 留出驗證')
R.para('我只用一半配對當約束，另一半只拿來評估。沒有用到的配對也被修正：垂直殘差中位數 0.120 → 0.039 m，橫向 0.913 → 0.133 m，'
       '代表各對量測彼此一致，不只是擬合雜訊。留出驗證抓不到「所有量測共同的偏差」，所以沿線分量的排除是靠上面的物理推理。'
       'P1 的 Public 為 0.457，是 Track2 第一次低於 baseline 0.658。[S6]')
R.para('第一版（v1）曾用 PnP 重新施加同方向閉環，Track1 的 IMU 一致性 0.1178 → 0.1232 變差；v2 改成同方向保持 D8 原狀、'
       '只加反向約束。新方法不重做舊方法已經做得更好的事，只加新的資訊。')
R.h2('7.5 地圖重影')
G = S['ghost_sites']
R.para('軌跡錯的時候，同一棵樹、同一根電線桿會在地圖上出現兩次。我在 %d 個反向重訪地點，把兩趟駛近該點的 LoGeR 點雲用各版本'
       '自己的位姿放進世界座標，只留離地約 0.6–4 m 的結構（樹幹、電線桿、牆、停放的車），再算兩趟的點在約 0.3 m 內能找到對方的比例'
       '（重疊率，越高越清晰）。點雲的處理和 7.2 節的子圖相同，沒有重新定位。[S6, S17]' % G['pairs'])
R.figure(fig('fig_ghosting.png'),
         '上兩列：兩個反向重訪地點的俯視圖（去程第 1165／回程第 2925 幀、去程第 1435／回程第 2665 幀），藍綠為去程、橘色為回程的'
         '點雲與相機路徑，箭頭為行進方向，比例尺 5 m。D8 時兩趟的路邊結構錯開成兩條平行的帶，P1 之後疊在一起。下：%d 個有效地點的'
         '重疊率沿路線分布，點線為上兩列的地點；中位數 D8 %.2f、P1 %.2f、最終版 %.2f。[S6, S17]'
         % (G['valid'], G['median_overlap']['D8'], G['median_overlap']['P1'], G['median_overlap']['learned']))
R.para('P1 在 %d／%d 個地點比 D8 清晰，重影最明顯的是矩形區第 1100–1500 幀一帶。最終 BA 的重疊率比 P1 略低（%.2f 對 %.2f），'
       'Public 卻從 0.457 進步到 0.152。這組地點和 P1 當約束的是同一類重訪，所以這張圖顯示的是 P1 的效果，不是獨立的精度證明'
       '（獨立的證據是 7.4 節的留出驗證）；重影量的又是兩趟之間的局部相對位置，評分在意的是整條路線的形狀，第 12.2 節再談這點。'
       % (G['sharper_than_D8']['P1'], G['valid'], G['median_overlap']['learned'], G['median_overlap']['P1']))

# =====================================================================================================  8 BA
R.h1('8 DROID 位姿＋全解析度 BA')
R.h2('8.1 把兩個系統接起來')
R.para('DROID-SLAM 在半解析度（720×464）上估光流，大範圍形狀已由 D8 與 P1 處理；gslam 的 BA 在原解析度 1440×928 上用 SIFT '
       '軌跡，局部精度較高、也能自校正，但它自己的起始軌跡在 Track2 會壞掉。因此 BA 以 P1 的位姿為初值，同方向閉環與反向約束'
       '以 Between 邊保留，避免 BA 只看局部、把 P1 修好的大範圍關係放掉。以 P1 三角化時，初始重投影誤差中位數為 0.63 px'
       '（E27 自己的初值是 1.42 px）。F1 的 Public 為 0.254。[S9]')
R.figure(fig('fig_ba.png'),
         '上：第 730 幀與第 1814 幀經過同一處的 SIFT 配對（RANSAC 內點 %d，畫出 70 條），這類跨圈觀測把不同時間的位姿綁在一起；'
         '下：三個 BA 版本的觀測數、軌跡數與跨圈軌跡數（guided 含投影引導補上的 88.5 萬個觀測）。[S9, S17]'
         % S['crosslap_inliers'])
R.h2('8.2 BA 圖的斷點（weak-odom）')
R.para('BA 會篩掉視差小於 1° 的軌跡，所以停車或剛起步的相鄰幀沒有共同軌跡，BA 圖在那裡斷開；整個 BA 的張力集中到斷點，'
       '軌跡在第 10 幀折 2.5°、第 1657 幀折 1.6°。我確認停車處的 SIFT 配對本身和 DROID 吻合（0.04 px），問題在後端的篩選，'
       '不是前端丟了配對。這 21 對相鄰幀改用「DROID 實際精度」的邊（σ 由資料估計），Public 0.254 → 0.242。[S9]')
R.h2('8.3 學習式特徵')
R.para('我在同一組影像對（相鄰 4205 對，加上閉環與跨圈 178 對）上另外抽 SuperPoint 特徵（4096 點），以 LightGlue 配對，'
       '再和 SIFT 合併成軌跡進 BA。觀測 130 萬 → 590 萬，跨圈軌跡 2.5 萬 → 13.1 萬；Public 0.254 → 0.152。再加 weak-odom 時'
       '找到 0 個斷點、結果逐幀相同，表示學習式特徵本身已補上停車處的斷點。[S9]')
R.para('這個版本 11 月 19 日就跑完了，但我當時用反向重訪的局部一致性（垂直、橫向約變差 50%）判成「變差」，擱置了三天。'
       '評分對大範圍、沿線方向的形狀敏感，局部、兩趟相對的指標和評分方向相反；第 12 章整理這個教訓。')
R.table([['版本', '改動（每次只改一件事）', '觀測', '跨圈軌跡', 'Public'],
         ['P1', 'DROID＋閉環＋反向約束', '—', '—', '0.457'],
         ['F1', '＋全解析度 SIFT BA、自校正', '130 萬', '2.5 萬', '0.254'],
         ['F1＋weak', '＋BA 斷點補 DROID 精度的邊', '130 萬', '2.5 萬', '0.242'],
         ['F1＋learned', '＋SuperPoint／LightGlue（相對 F1）', '590 萬', '13.1 萬', '0.152'],
         ['guided', '＋只在既有 3D 點上投影補觀測', '678 萬', '18.5 萬', '0.154']],
        [2.6, 6.8, 2.4, 2.6, 2.6], 'llrrr')
R.h2('8.4 消去順序')
R.para('自校正時內參是一個連到 590 萬個因子的變數，COLAMD 計算消去順序的時間隨點數平方成長，0.152 這次 BA 花了 7.8 小時'
       '（LM 本身只佔 26 分鐘）。我後來改成先在不含內參的圖上算順序，再把內參接在最後；結果相同（位置差 ≤ 1.6×10^{−7}），'
       '時間降到約 39 分鐘。這只改速度、不改結果。[S9]')

# =====================================================================================================  9 final
R.h1('9 最終結果與軌跡')
R.figure(fig('fig_final_traj.png'),
         '我直接以兩份結果 CSV 的位置繪製俯視軌跡（依官方路長換算為近似公尺，主平面由軌跡本身決定）；空心圓為起點、叉號為終點，'
         '顏色為影格索引。軌跡沒有額外平移、旋轉、重採樣或平滑；圖中沒有真值，不能單靠形狀判斷精度。[S17]')
R.table([['項目', 'Track1', 'Track2'],
         ['資料列數', '1314', '4206'],
         ['來源 run', '`track01_full_2611161954`（D2）', '`track02_full_2611190611`（F1＋learned）'],
         ['Public Score', '0.068', '0.152'],
         ['Private Score', '0.063', '0.547'],
         ['頭尾距離（近似公尺）', '%.1f（三圈的行車路線本來就不同）' % S['traj_start_end_m_T1'], '%.1f' % S['traj_start_end_m_T2']],
         ['SHA256 前 16 碼', '450f0d338c2d3093', '7011b7043a72ea93']],
        [4.2, 6.4, 6.4])
R.para('兩份檔案都通過格式檢查：timestamp 與 sample_submission 逐列一致、旋轉矩陣正交且 det = +1、最後一列為 0,0,0,1。'
       'Track2 的頭尾距離 4.1 m，和 PnP 量到的起終點實際距離（約 3.3 m）同一量級。[S3]')
R.h2('9.1 逐幀變化')
R.figure(fig('fig_final_changes.png'),
         '由兩份結果 CSV 計算相鄰位移（灰）、以時間戳換算的速度（彩色，乘 0.1 s 以便和位移同軸比較）與偏航角速度。'
         'Track1 的影像間隔在 0.072 s 與 0.108 s 之間交替，所以相鄰位移呈鋸齒狀，換成速度後就平滑。這些是輸出變化，'
         '不是速度或航向誤差。[S17]')
R.para('Track1 影像間隔中位數 %.3f s、第 5 百分位 %.3f s；換成速度後鋸齒消失，表示 DROID-SLAM 的位姿跟著實際時間間隔走。'
       'Track2 的間隔固定 %.3f s，速度中位數約 %.1f m/s（依路長換算的近似值）；偏航角速度的尖峰對應路口轉彎，直線段接近 0。'
       '這些量只能描述輸出本身，不能證明位置正確。'
       % (S['dt_T1']['median'], S['dt_T1']['p5'], S['dt_T2']['median'], S['speed_T2']['median']))

# =====================================================================================================  10 evolution
R.h1('10 分數演進與消融')
R.figure(fig('fig_score_evolution.png'),
         '每一項改動前後的 Public ATE。左：Track2（對數刻度），從原樣 DROID-SLAM 的 25.065 到 0.152；右：Track1。虛線為排行榜 '
         'baseline；橘色為最終選定的提交（Private：Track2 0.547、Track1 0.063）。每一列都是獨立的完整 run，只提交一次。[S10]')
R.para('Public 只有 Track2 的 421 幀與 Track1 的 132 幀，0.01 以內的差我不當成好壞的證據（例如 F1＋weak 的 −0.012），判斷時另外看'
       '整條路線的自我一致性檢查（第 12 章）。D7（閉環邊直接交給 DROID）頭尾仍差 34 m，沒有提交。[S10]')
R.table([['Track2 步驟', '改動', 'Public', '變化'],
         ['D1', 'DROID-SLAM 原樣、官方針孔內參', '25.065', '—'],
         ['D2', '＋相機自校正（影像先去畸變）', '3.318', '−21.747'],
         ['D5（不採用）', '＋LoGeR 原始深度先驗', '11.463', '+8.145（相對 D2）'],
         ['D6', '＋相機高度校正的 LoGeR 深度先驗', '2.481', '−0.837（相對 D2）'],
         ['D8', '＋閉環粗修＋DROID 細修', '1.466', '−1.015'],
         ['P1', '＋反向重訪約束', '0.457', '−1.009'],
         ['F1', '＋全解析度 SIFT BA＋自校正', '0.254', '−0.203'],
         ['F1＋weak', '＋BA 斷點補邊', '0.242', '−0.012'],
         ['F1＋learned', '＋SuperPoint／LightGlue（選定）', '0.152', '−0.102（相對 F1）']],
        [3.2, 7.6, 2.4, 3.8], 'llrr', bold_rows=(9,))
M = S['step_moves_m']
R.figure(fig('fig_step_changes.png'),
         'Track2 每一步改了路線的哪裡。(a)–(e)：把前一版 Sim(3) 對齊到後一版，逐幀的位置差畫在最終軌跡上；空心圓為起點，星號為'
         '差最大的一幀。每張圖用自己的色階，看的是「改在哪裡」；(f) 用同一個對數刻度比較各步改了多少。公尺依路長 2.1 km 換算。'
         '[S10, S17]')
R.para('分數表只說每一步好了多少，這張圖說明改在哪裡。D6 的深度先驗與 D8 的閉環改的是大範圍形狀（RMS %.1f m、%.1f m）：'
       '位移在起點、終點附近最大，約 15–17 m，往中段遞減到 2–5 m，對應原樣 DROID-SLAM 沿線的尺度漂移與頭尾 33 m 的缺口。'
       'P1 的改動集中在矩形區兩趟反向行駛的路段（第 1200、2700 幀附近約 2 m），起終點不到 0.2 m，因為那裡已被閉環固定。'
       'F1 的 SIFT BA 在全線做約 1 m 的局部修正，沒有特別集中的地方；學習式特徵改最多的是去程的長直線（第 300–600 幀平均 '
       '1.5 m，最大在第 %d 幀）。每一步改動的位置，都對應它要修的那一種失敗。[S10, S17]'
       % (M['D2->D6']['rms'], M['D6->D8']['rms'], M['F1->learned']['argmax']))
R.table([['Track1 步驟', '改動', 'Public', '變化'],
         ['gslam 0.1.0', '自寫 SLAM、稀疏閉環', '0.369', '—'],
         ['gslam 0.2.0', '密集跨圈閉環、影像先驗閉環、尺度圖', '0.144', '−0.225'],
         ['gslam 0.3.0', '＋bundle adjustment', '0.085', '−0.059'],
         ['gslam 0.9.0（E21）', '＋相機自校正', '0.073', '−0.012'],
         ['D1', 'DROID-SLAM 原樣', '0.085', '—'],
         ['D2', 'DROID-SLAM＋E21 估出的畸變校正（選定）', '0.068', '−0.017（相對 D1）']],
        [3.2, 7.6, 2.4, 3.8], 'llrr', bold_rows=(6,))

# =====================================================================================================  11 not adopted
R.h1('11 沒有成功改善的改動')
R.figure(fig('fig_not_adopted.png'),
         'Track2 沒有採用的版本的 Public ATE（對數刻度）；橘線為選定的 0.152，虛線為 baseline。藍色的 guided 版本 Public 與 0.152 '
         '打平而沒有選，Private 卻是最好的 0.419（第 13 章）。[S10, S12]')
R.h2('11.1 更強的前端不一定比較好')
R.para('MASt3R-SLAM 在 Track2 長路線上尺度嚴重漂移，頭尾差 887 m；VGGT 前饋輸出的位姿在 Track1 的段內誤差是 BA／DROID 的 3–7 倍；'
       'COLMAP 在前進為主、基線短的 Track1 上旋轉差中位數 9°。所以我只把 DROID-SLAM 當前端。[S11]')
R.h2('11.2 更多匹配不一定更準')
R.para('SuperPoint 改抽 8192 點時（0.735），多出來的弱特徵沿極線錯配；ALIKED 取代 SuperPoint（0.265）重投影誤差最小，形狀卻推錯方向。'
       '相對地，guided 只在既有 3D 點上投影補觀測、不引入新的匹配，Public 打平、Private 最好。差別在新加的匹配會不會錯。[S12]')
R.h2('11.3 沿線方向的量測')
R.para('剩下最弱的自由度是沿行進方向的局部長度分配。我試過路面鳥瞰圖（R1，0.273）、路面高度當 BA 約束（0.395）、MASt3R 相向配對'
       '（F5／F5b，0.239／0.210）與分量融合（C1，0.289），都沒有贏過 0.152。用鏡頭影像檢查後發現，這些量測幾乎都落在路面上：'
       'MASt3R 跨趟匹配的中位數 100% 在地平線以下，197／269 對超過 95%。路面沿行進方向本來就有孔徑問題，'
       '而自我一致性檢查（注入位移、同方向對照、樣本外）都測不到「每次都會重現」的偏差。[S12]')
R.h2('11.4 貼合局部量測與改進估計器')
R.para('反向邊 σ ×0.03（0.255）、R1、C1 都是把軌跡貼合到重訪量測上，交叉驗證看起來變好，Public 卻不變或變差。'
       '改進估計器本身（BA、weak-odom、學習式特徵）帶的是真資訊；事後把軌跡貼到局部量測上，會把量測的雜訊與偏差一起放大。'
       'Track1 上也有類似的負結果：把 IMU 加進 BA（E19）、BA 加跨幀配對（0.097）、依特徵尺度加權（0.092）、LoGeR 深度因子（0.087）'
       '都沒有比 0.085 好，所以 IMU 最後只當裁判。[S4, S12]')

# =====================================================================================================  12 judging without GT
R.h1('12 沒有 GT 時我怎麼判斷')
R.h2('12.1 五種不需要答案的檢查')
R.table([['工具', '例子', '限制'],
         ['物理不變量', '相機高度不變、起點＝終點、來回兩趟路面高度相同、停車時速度為 0', '只能抓到違反不變量的錯'],
         ['兩個獨立方法互比', '高度與尺度比相關 0.958；起終點 PnP 與點雲配準只差 4–8 cm', '兩者共同的偏差看不出來'],
         ['對照組', '加強高度錨定時，正向修正讓頭尾 33 → 42–55 m；反向修正與錯位 1000 幀不變或較好', '要先想到可能的錯'],
         ['留出驗證', 'P1 一半配對當約束、一半只評估', '抓不到所有量測共同的偏差'],
         ['獨立感測器當裁判', 'Track1 陀螺儀的 5 秒航向：8 個版本的排序和 Public 的 Spearman %.2f（下圖）'
          % S['gyro_heading_spearman_public'], '只量旋轉；Track2 沒有 IMU，結論不一定能轉移']],
        [3.4, 8.4, 5.2])
GH = S['gyro_heading_5s_millideg']
R.figure(fig('fig_imu_gyro.png'),
         'Track1 的陀螺儀裁判。左上：5 秒航向變化和陀螺儀的差（每條軌跡只擬合陀螺儀的偏差與比例兩個數）；沒有自校正的 D1 在轉彎時'
         '偏到 0.6–1.2°，D2 大多在 ±0.4° 內。左下：陀螺儀量到的 5 秒航向變化，峰值就是轉彎。右：8 個版本的這個指標（RMS）與 '
         'Public，Spearman %.2f。分數只用來檢驗裁判，沒有拿來調任何參數。[S4, S17]' % S['gyro_heading_spearman_public'])
R.para('陀螺儀只要積分一次就得到航向，和所有視覺前端無關；俯視形狀是步長乘航向的積分，航向偏 0.3°、走 10 m 就是 5 cm 的橫向誤差。'
       'D1 與 D2 只差在影像有沒有先依自校正結果去畸變，誤差 RMS 卻是 %.0f 對 %.0f 毫度，而且集中在轉彎，'
       '這是第 4 章自校正的另一個獨立證據。我也檢查過加速度計：只比位置時，它的排序和 Public 幾乎無關（Spearman 0.02）；'
       '比賽中曾看到的「和 Public 同序」只在第 300–700 幀、而且連旋轉一起比時才成立。所以 Track1 的裁判以陀螺儀航向為準。[S4]'
       % (GH['D1'], GH['D2']))
R.para('動態物體與天空也用同樣方式排除：第 1640–1680 幀自車停在路口、SUV 從正前方橫越，DROID 估出的速度只有 0.00–0.04 m/s，'
       '沒有被騙；LoGeR 把天空當成 10–15 m 外的圓頂，D9 只在地平線以下使用深度先驗，和 D8 只差 0.14 m 以內，影響可以忽略。[S5]')
R.h2('12.2 指標要量評分在意的那種誤差')
R.para('學習式特徵讓反向重訪的垂直、橫向一致性變差約 50%（高度差中位數 0.05 → 0.10 m），Public 卻由 0.254 進步到 0.152；'
       'R1、C1 則是交叉驗證變好、Public 變差。反向重訪一致性、地圖重影（7.5 節：最終版的重疊率比 P1 略低）、交叉驗證的橫向與垂直，都是「局部、兩趟相對」的指標；'
       '評分在意的是大範圍、沿線方向的形狀。之後我先拿已知分數的版本檢查指標的排序，排序不一致的指標就不拿來當裁判。[S12]')

# =====================================================================================================  13 private
R.h1('13 Private 成績公布後的檢討')
R.figure(fig('fig_private.png'),
         '左：三份已知 Private 的提交；Track1 的 Public 與 Private 接近，Track2 的 Private 是 Public 的 2.7–3.6 倍。右：guided 與 '
         'learned 兩份 Track2 結果的位置差（Sim(3) 對齊後的 RMS，依路長換算）：在任一 421 幀視窗內的差中位數只有 %.3f m，'
         '其餘路線上差 %.3f m；實際 Private 差 0.128 m。Private 分數只用來描述，沒有拿來調整任何東西。[S13, S17]'
         % (S['guided_vs_learned']['window_median'], S['guided_vs_learned']['rest_median']))
R.h2('13.1 當初為什麼沒選 guided')
R.para('guided 的 Public 0.154 對 learned 的 0.152 打平；MASt3R 兩趟錯位裁判合計 0.638 對 0.616，看起來 guided 稍差。但沿線、橫向'
       '成對差的 95% 信賴區間都跨過 0（沿線 +0.015，[−0.026, +0.052]；橫向 +0.020，[−0.006, +0.047]），我把「不顯著」讀成'
       '「沒有增益」而保留舊版。事後估計，guided 的改動和 learned 的 Private 誤差方向近似相反（cos ≈ −0.68），也就是大部分改動'
       '都在修正 learned 的誤差。[S13]')
R.h2('13.2 我從這次選擇學到的')
R.bullets(['「不顯著」不等於「沒有增益」。事先寫的採用標準要求「沿線顯著較好」，等於把所有不確定都判給舊版。',
           '第二個最終提交名額應該拿來避險：兩份候選都合理、Public 打平、但在 Public 以外的路線上差很多時（這裡 0.26 m 對 '
           'Public 視窗內 0.05 m），兩份都選最划算，Kaggle 會取較好的一份。',
           '只在既有 3D 點上補觀測是低風險的改進：它不引入新的匹配，跨圈軌跡 13.1 → 18.5 萬，Private 實際改善 0.128 m。',
           'Track2 的 Private 遠高於 Public：Public 那 421 幀剛好是誤差小的一段，2.1 km 的沿線尺度漂移集中在其他地方。'
           '這和我在比賽中用整條路線檢查得到的警告一致。'])

# =====================================================================================================  14 reproducibility
R.h1('14 可重現性與執行時間')
R.h2('14.1 重跑會差多少')
R.para('助教會用 E3 上的程式重跑選定的提交，所以我實際量了一次重跑的差。P1 與 BA 是確定性的；唯一的不確定來源是 DROID-SLAM '
       '在 GPU 上的浮點運算順序。[S14]')
R.table([['重跑', '輸入', '與評分版比較'],
         ['P1', '評分的 D8', '逐位元相同'],
         ['F1 BA', '評分的 P1', '逐位元相同'],
         ['D8', '同一份 E21', '位置最大差 0.003、Sim(3) RMS 0.0007'],
         ['D8 → P1', '重跑的 D8', '位置最大差 0.13、Sim(3) RMS 0.022'],
         ['D8 → P1 → F1', '重跑的 P1', 'Sim(3) RMS 0.011、最大 0.036；421 幀視窗中位數 0.0016']],
        [3.4, 3.6, 10.0])
R.para('P1 把差放大了約 40 倍，因為它的 pose graph 兩次都停在 300 次評估的上限，停下的位置跟著輸入走；BA 又把差縮回一半。'
       '整條鏈重跑的差（RMS 0.011）約是 F1 Public 0.254 的 4%，而且和真實誤差大致無關，預期重跑的分數只差在小數第三位以內。'
       '11 月 26 日依評分版命令再重跑一次 D8，與評分版只差約 0.004。尚未驗證的是：Track2 的 E21 用 gslam 0.10.0 跑，目前程式是 0.11.0；'
       '0.10.1 只改速度、0.11.0 新增的相機高度尺度預設關閉，理論上輸出不變，但我沒有重跑確認。[S14]')
R.para('11 月 30 日打包前，我用壓縮檔裡的程式重跑 Track1：gslam E21 的自校正參數和評分版只差 10^{−10} 等級；D2 的結果和評分的 '
       'result_1.csv 不是逐位元相同，Sim(3) 對齊後 RMS 約 0.0008 m、最大 0.024 m，任一 132 幀視窗的差最大 0.0023 m。'
       'Track2 整條鏈約 2.5 小時，這次沒有重跑。[S2]')
R.h2('14.2 硬體與耗時')
R.table([['步驟', '耗時', '資源'],
         ['gslam（Track2 E27）', '約 56 分鐘（前端 15、pose graph 與 BA 40）', 'CuPy 記憶體池峰值約 20 GB'],
         ['gslam（Track1 E21）', '約 3.5 分鐘（評分當時約 8.5 分鐘）', '—'],
         ['DROID-SLAM D2（Track1）', '約 2 分鐘（追蹤 81 s、全域 BA 39 s）', '—'],
         ['DROID-SLAM D8（Track2）', '約 8–10 分鐘', '顯存峰值約 46 GB、RAM 約 4 GB'],
         ['反向重訪 P1', '約 3 分鐘', 'CPU'],
         ['學習式 BA', '約 39 分鐘（消去順序修正前 7.8 小時）', 'GTSAM 單核、RAM 約 31 GB']],
        [4.4, 7.0, 5.6])
R.para('我使用的硬體是 NVIDIA RTX PRO 6000（96 GB 顯存）、Ryzen 7 7700 與 64 GB RAM，在 Ubuntu 上以 Docker 執行。'
       'DROID-SLAM 光是預先配置 2560 個 keyframe 的緩衝區就要約 15 GiB 顯存，較小的顯示卡需要降低 `--buffer`，結果可能不同。[S14]')

# =====================================================================================================  15 systems
R.h1('15 使用的系統、模型與函式庫')
R.table([['名稱', '版本', '授權', '用途與我的改動'],
         ['DROID-SLAM', 'commit 2dfd39f、官方權重 droid.pth', 'BSD-3-Clause',
          '兩條 Track 的前端。我加入去畸變輸入、相機高度校正的深度先驗、閉環粗修後寫回並強制加入閉環邊；lietorch 改編 sm_120'],
         ['SuperPoint＋LightGlue', 'LightGlue commit 5a650c4', 'SuperPoint 權重：Magic Leap 非商業研究授權；LightGlue：Apache-2.0',
          'BA 的學習式特徵；我在 gslam 的影像對上抽取並與 SIFT 合併成軌跡'],
         ['GTSAM', '4.2', 'BSD', 'pose graph、BA 與 Cal3DS2；因子圖、閘門與消去順序由我建立'],
         ['OpenCV', '4.10.0.84', 'Apache-2.0', 'SIFT、RANSAC、Essential matrix、PnP'],
         ['small_gicp', '1.0.0', 'MIT', '反向重訪子圖的 GICP'],
         ['CuPy', '13.6.0（CUDA 12）', 'MIT', 'gslam 的 GPU kernel（自寫 RawKernel）'],
         ['PyTorch', '2.8.0（SuperPoint）、2.7.1（DROID）', 'BSD-3-Clause', '學習式模型推論'],
         ['Open3D', '0.19.0', 'MIT', '點雲讀寫與檢視'],
         ['LoGeR 點雲', '官方提供', '課程資料', '深度先驗、反向重訪子圖；我做相機高度正規化']],
        [3.2, 3.6, 3.9, 6.3], size=8.5)
R.para('試過但沒有用在提交上的：MASt3R-SLAM（commit e6f4e3d，CC BY-NC-SA 4.0）、VGGT（commit a288dd0）、COLMAP（pycolmap 3.13.0）、'
       'MoGe-2 與 Depth Anything V2 Metric Outdoor Large（單張深度評估）。Python 環境為官方指定的 3.9（numpy 1.26.4、scipy 1.13.1）；'
       '第 16 章的 Gaussian splatting 使用 gsplat v1.5.3（Apache-2.0）。官方 starter 的 `utils/ICP.py`、`utils/loopclosure.py` '
       'TODO 我沒有填，而是另外從頭寫了 gslam。[S2, S11]')

# =====================================================================================================  16 GS
R.h1('16 延伸：用估出的位姿重建 3D 場景')
R.para('比賽結束後，我把估出的位姿固定不動，用 3D Gaussian splatting 學出場景，當作位姿品質的另一種檢查：位姿越準，同一個 3D '
       '點在不同影像裡看到的顏色越一致，重建在沒拿來訓練的影像上就越接近原圖。每 8 幀留 1 幀完全不訓練，最後在這些 held-out '
       '幀上算 PSNR。位姿取 Private 最好的兩份（Track1 D2、Track2 guided）。[S15]')
R.figure(fig('gs'),
         'Track2 held-out 幀的原圖、重建與誤差（由上而下：最差、次差、中位數、最好）。最差的兩幀是有騎士經過、天空誤差大的路口；'
         '中位數 28.53 dB、最好 37.50 dB。這是場景重建的輔助檢查，不是定位誤差。[S15]', width_cm=15.5)
R.table([['Track', '做法', 'held-out PSNR／SSIM／LPIPS', '高斯數'],
         ['Track1', '整條路線一個模型＋空拍清理', '29.97／0.957／0.136（165 張）', '497 萬'],
         ['Track2', '5 個空間分塊合併＋空拍清理', '28.40／0.942／0.159（526 張）', '1738 萬']],
        [2.2, 6.0, 6.0, 2.8], 'lllr')
R.para('Track2 整條 1.3 km 的折返路線用一個模型會在 5000–10000 步後發散成一層霧；依相機位置切成 5 塊、每塊用來回兩個方向的幀訓練，'
       '才和 Track1 一樣健康。重建從車上看接近原圖；從正上方看仍受限於「只從低角度看過」的資料，屋頂與樹冠看不清楚。[S15]')

# =====================================================================================================  17 contribution
R.h1('17 我的貢獻與工作分配')
R.h2('17.1 我完成的工作')
R.para('本專題由我一人完成。我負責程式撰寫與整合、GPU 配準實作、BA 與相機自校正、外部系統的整合與改動、問題診斷、實驗設計、'
       '結果與報告整理。方法與程式的參考資料列於文末；課堂簡報的內容與本報告的流程相同。[S16]')
R.table([['工作', '我負責的內容'],
         ['gslam 自寫 SLAM', 'GPU 前處理與 GICP、視覺前端、閉環、pose graph、BA 與相機自校正'],
         ['DROID-SLAM 整合與改動', '容器、去畸變輸入、相機高度校正的深度先驗、閉環先粗修再細修'],
         ['反向重訪與 BA 串接', 'P1、F1、weak-odom、學習式特徵、消去順序的速度修正'],
         ['驗證與診斷', '物理不變量、留出與交叉驗證、IMU 裁判、可重現性與 Private 檢討'],
         ['結果與報告', 'run 證據保存、提交檔檢查、簡報、報告與重現說明']],
        [4.6, 12.4])
R.table([['姓名', '學號', '工作比例'],
         ['王祈淳', '112611054', '100%']],
        [5.6, 5.6, 5.8], 'llr')
R.h2('17.2 這次開發對我方法上的影響')
R.para('我會先找物理不變量，確認誤差在哪個維度（旋轉、尺度、全域或局部），再決定修哪一層；粗修再細修，只加新的資訊。'
       '指標本身也要先驗證，量錯誤差類型的指標越精細越會誤導。最後，「不顯著」只代表不知道，選最終提交時應該用第二個名額避險。')
R.para('後續最需要補的是沿行進方向的獨立量測：它是 Track2 剩下最大的誤差來源，而我試過的路面類量測都有孔徑問題。'
       '缺少有效的幾何時，單純增加點數或放寬門檻不能憑空增加定位資訊。')

# =====================================================================================================  18 run
R.h1('18 執行方式與 E3 交付')
R.h2('18.1 環境與入口')
R.para('所有執行都在 Ubuntu 主機的 Docker 容器內：主環境 `midterm02_vslam:py39-gpu`（含學習式特徵，用 `build-learned` 建置）與 '
       'DROID-SLAM 容器 `midterm02_droid:cu128`。需要 NVIDIA driver 與 NVIDIA Container Toolkit。官方資料包原樣解壓到 `data/`。[S2]')
R.code(['./scripts/dev.sh build-learned && ./scripts/dev.sh up',
        'docker build -t midterm02_droid:cu128 docker/droid'])
R.para('Track1（result_1.csv）：', after=2)
R.code(['./scripts/dev.sh exec python vslam/run_slam.py --track 01 --experiment E21_selfcalib',
        'docker/droid/run.sh python3 scripts/run_droid.py --track 01 \\',
        '    --experiment D2_droid_selfcalib --calib-from outputs/run/<E21>'])
R.para('第一個命令產生 gslam 的 <E21> run（相機自校正），第二個在新的 run 目錄寫出 result_1.csv。', after=4)
R.para('Track2（result_2.csv）：', after=2)
R.code(['./scripts/dev.sh exec python vslam/run_slam.py --track 02 --experiment E21_selfcalib',
        './scripts/dev.sh exec python vslam/run_slam.py --track 02 --experiment E27_selfcalib_height',
        'docker/droid/run.sh python3 scripts/run_droid.py --track 02 --buffer 2560 \\',
        '    --experiment D8_droid_selfcalib_depth_hnorm_loops_pgo --calib-from outputs/run/<E21>',
        './scripts/dev.sh exec python scripts/opposite_pgo.py --from outputs/run/<D8>',
        './scripts/dev.sh exec python scripts/droid_ba.py --from outputs/run/<P1> \\',
        '    --ba-input outputs/run/<E27> --experiment E28_selfcalib_height_learned'])
R.para('依序產生 <E21>、<E27>、<D8>、<P1> 四個 run，最後一個命令在新的 run 目錄寫出 result_2.csv。', after=4)
R.para('每個命令都會在 `outputs/run/` 建立新的 run 目錄，保存程式快照、參數、輸入 SHA256 與耗時；結果 CSV 產生後自動以 '
       '`scripts/check_submission.py` 檢查格式。重跑的 Track2 結果會因 DROID-SLAM 的 GPU 浮點差而與評分版略有不同（第 14 章）。[S2, S3]')
R.h2('18.2 對照 E3 規範')
R.table([['規範要求', '我整理時採用的內容與命名'],
         ['完整程式，不含原始 dataset', '`midterm02/`：`vslam/`、`scripts/`、`docker/`、`tests/`、`doc/`、`provenance/`、DROID 權重與設定檔；不含 `data/` 與執行輸出'],
         ['兩條 Track 的結果', 'result_1.csv、result_2.csv（取自兩個選定的 run，SHA256 見附錄 A）'],
         ['報告 PDF', 'vslam_report_112611054.pdf'],
         ['重現 README', '壓縮檔根目錄的 README.md：環境、資料位置、各步命令、耗時、DROID-SLAM 的浮點變異'],
         ['壓縮檔', '112611054_vslam.zip（單人一組，保留一位學號）']],
        [4.6, 12.4])
R.para('規範範例有兩位學號；我是單人一組，因此保留一位學號。資料只供本課程使用，壓縮檔不包含官方資料與 starter 原檔。[S1]')

# =====================================================================================================  appendix A
R.h1('附錄 A 結果來源與版本對照')
R.para('以下路徑以壓縮檔內的 midterm02 資料夾為起點。兩份 CSV 保留提交內容；每個 run 的程式快照、參數與紀錄在 `provenance/<run>/`。')
R.table([['Track', '步驟', 'run', '版本'],
         ['1', 'gslam E21（相機自校正來源）', '`track01_full_2611161931`', 'gslam-0.9.0'],
         ['1', 'DROID-SLAM D2 → result_1.csv', '`track01_full_2611161954`', 'droid-2dfd39f'],
         ['2', 'gslam E21（D8 的校正與閉環來源）', '`track02_full_2611171739`', 'gslam-0.10.0'],
         ['2', 'gslam E27（BA 的 SIFT 特徵來源）', '`track02_full_2611172248`', 'gslam-0.11.0'],
         ['2', 'DROID-SLAM D8', '`track02_full_2611172006`', 'droid-2dfd39f'],
         ['2', '反向重訪 P1', '`track02_full_2611172340`', 'opposite_pgo-2'],
         ['2', '學習式 BA → result_2.csv', '`track02_full_2611190611`', 'droid_ba-4（E28）'],
         ['2', 'guided（未選，Private 0.419）', '`track02_full_2611230042`', 'droid_ba-11']],
        [1.4, 6.0, 5.4, 4.2], size=9)
R.para('跑兩次 gslam 是時間先後的關係：D8 在 E27 修好之前就用 E21 的校正跑完。改用 E27 當 D8 的校正來源也可以，但會多 3 個起終點閉環，'
       '結果不會和評分版完全相同。')
R.h2('SHA256 對照')
R.table([['檔案', 'SHA256'],
         ['result_1.csv', '450f0d338c2d30931e36b8d92d467fdcec7921cbf5f8fbc3c26b3abbd9a2d24b'],
         ['result_2.csv', '7011b7043a72ea93726c9433f9b19fbcbee6aa690588aba1c9b7cb4befdf43d9'],
         ['guided result_2.csv（未選）', '6c154921e1f83ffca7b979bc915ef9d3762676a84018d22d9700ecf299570b7a']],
        [4.6, 12.4], size=8.5)

# =====================================================================================================  appendix B
R.h1('附錄 B 方法與資料來源')
R.para('以下路徑均以壓縮檔內的 midterm02 資料夾為起點。方法紀錄保留當時的版本與檢查範圍，本文的成績以 run 的 test_info.json 為準。')
refs = [
    '[S1] 課程題目與規則：E3 上的課程投影片與 Kaggle 頁面；整理在 `doc/01_COMPETITION_RULES_20261113.md`、`doc/02_KAGGLE_RULES_TRACK01_20261113.md`。',
    '[S2] 執行環境與命令：壓縮檔根目錄的 `README.md`；`Dockerfile`、`requirements.txt`、`requirements-learned.txt`、`docker/droid/Dockerfile`、`doc/05_MANUAL_RUNS_20261118.md`。',
    '[S3] 提交檢查與 run 證據：`scripts/check_submission.py`、`scripts/create_run.py`；兩份提交所用 run 的 `test_info.json`、`source_manifest.json` 與程式快照在 `provenance/<run>/`。',
    '[S4] Track1 版本與分數：`doc/03_GSLAM_DESIGN_AND_STATUS_20261116.md` 的「第二版分數與 bundle adjustment」「DROID-SLAM 對照組」「Track1：把 IMU 當成估計器的獨立裁判」「Track1：鳥瞰圖分析、三圈疊合與陀螺儀航向」。',
    '[S5] Track2 D 系列（D2–D9）：doc/03 的「Track02 第一輪」到「D8 分數與後續檢查」；`doc/06_TRACK2_LEARNING_JOURNEY_20261118.md` 階段 0–3；`scripts/run_droid.py`、`scripts/droid_loops.py`。',
    '[S6] E27 與反向重訪約束：doc/03 的「修好 E21（E27）、反向重訪約束（P1）…」；doc/06 階段 4–5；`scripts/opposite_pgo.py`。',
    '[S7] gslam 設計：doc/03 的「每一幀做什麼」到「哪些真的在 GPU」與「第一次 Kaggle 分數與後續診斷」；`vslam/gslam/`。',
    '[S8] 相機自校正：doc/03 的「相機自校正：影像有殘餘徑向畸變」；`vslam/gslam/bundle.py`、`tests/test_selfcalib.py`。',
    '[S9] 全解析度 BA、weak-odom、學習式特徵與消去順序：doc/03 對應各節；`scripts/droid_ba.py`、`vslam/gslam/learned_tracks.py`。',
    '[S10] 分數紀錄：各 run 的 `test_info.json`（public_score、private_score，使用者回報）；選定提交的紀錄在 `provenance/<run>/test_info.json`，其他版本的分數同時記在 doc/03。',
    '[S11] 其他前端與模型：doc/03 的「MASt3R-SLAM」「VGGT 分支」「更強的單張影像深度模型」「改進估計器本身」各節；`docker/mast3r/`、`docker/vggt/`、`docker/depth/`。',
    '[S12] 未採用的改動：doc/03 的 E29、P3／R1／C1、路面高度、MASt3R 相向配對、孔徑模型各節；doc/06 階段 7–9。',
    '[S13] Private 檢討：doc/03 的「Private 成績公布後的檢討」。',
    '[S14] 可重現性與耗時：doc/03 的「可重現性驗證」；壓縮檔根目錄 `README.md` 的耗時與可重現性兩節。',
    '[S15] Gaussian splatting：本機子專案 `gaussian_splatting/`（場景重建，不影響提交，未放入壓縮檔）。',
    '[S16] 我的課堂簡報：`midterm02_presentation.pptx`（未放入壓縮檔）。',
    '[S17] 本報告圖表：`deliverables/report_src/` 的 make_report_figs.py、make_report_figs2.py、make_report_diagrams.py 與 build_report.py；圖中數字的資料在本機 outputs/（未打包）。',
]
for r_ in refs:
    R.para(r_, size=9.5, align='left', after=4)

# =====================================================================================================  appendix C
R.h1('附錄 C 圖表的資料對照')
R.para('新增圖表都由保存的輸出重畫，沒有重新定位，也沒有使用真值；資料在本機 outputs/，沒有放進壓縮檔。圖中的公尺依官方路長'
       '（Track1 約 247 m、Track2 約 2.1 km）換算，只是近似值。')
R.table([['圖', '資料來源與用途'],
         ['1、2、7', '方法示意，依本文的模型繪製，不是實驗數據'],
         ['3', 'E21 與最終 BA 的自校正參數；Track2 第 1050 幀影像'],
         ['4', '`outputs/cache/dev47_height.csv`（LoGeR 相機高度）、D2／D5 結果；第 82、3492 幀點雲'],
         ['5', 'D6、D8 與最終結果 CSV，各自 Sim(3) 對齊'],
         ['6', 'P1 的 `debug/edges.npz`（158 對反向配對）與 D8、P1 結果'],
         ['8', 'D8、P1 與最終結果，LoGeR 點雲；190 個反向重訪地點（`outputs/cache/dev107/F1weak.json`），重疊率與 doc/03 的 '
          'dev109 逐點相同'],
         ['9', '第 730、1814 幀的 SIFT＋RANSAC；F1、learned、guided 的 test_info 統計'],
         ['10、11', '兩份最終 result CSV（含 timestamp）'],
         ['12、14', '各 run 的 Public 分數（使用者回報）'],
         ['13', 'D2、D6、D8、P1、F1、learned 結果 CSV，相鄰兩版各自 Sim(3) 對齊'],
         ['15', 'Track1 八個版本的結果 CSV 與 `imu.csv` 的陀螺儀；數字與 doc/03 的 dev126 相同'],
         ['16', '三份已知 Private 的分數；learned 與 guided 結果 CSV'],
         ['17', '`gaussian_splatting/outputs/run/track02_full_2611280631/analysis/`']],
        [2.4, 14.6])
R.para('沒有 ground truth，所以本報告沒有自行產生 ATE 或逐幀精度；我的分析限於估計器行為、資料支持與版本差，並保留正式成績、'
       '機制檢查與重現限制之間的區別。')

R.save(OUT)
(ASSETS / 'manifest.json').write_text(json.dumps(used, indent=1, ensure_ascii=False))
print('docx ->', OUT)
pdf = subprocess.run(['soffice', '-env:UserInstallation=file:///tmp/lo_profile', '--headless', '--convert-to', 'pdf', '--outdir', str(OUT.parent), str(OUT)],
                     capture_output=True, text=True)
print(pdf.stdout.strip(), pdf.stderr.strip()[-500:])
