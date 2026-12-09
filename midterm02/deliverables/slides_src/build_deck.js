// Build the 4-6 minute Midterm02 presentation (Midterm01 layout, Microsoft JhengHei) -> deliverables/midterm02_presentation.pptx
//   PPTX_SKILL=<pptx skill dir> NODE_PATH=<dir with pptxgenjs> node deliverables/slides_src/build_deck.js
// Figures come from deliverables/slides_src/make_figs.py; numbers are taken from doc/03, doc/06 and fig_stats.json.
// Story: results + reconstruction video, then only the four methods that are my own ideas
// (observation -> key idea -> method, two pictures of evidence each). Video: make_compare_video.py.
const fs = require('fs');
const path = require('path');
const pptxgen = require('pptxgenjs');
const JSZip = require('jszip');
const { applyTheme } = require(path.join(process.env.PPTX_SKILL, 'scripts/apply_theme.js'));

const ROOT = path.resolve(__dirname, '..', '..');
const ASSET = (f) => path.join(ROOT, 'deliverables/slides_assets', f);
const OUT = path.join(ROOT, 'deliverables/midterm02_presentation.pptx');
const STATS = JSON.parse(fs.readFileSync(ASSET('fig_stats.json')));

// Midterm01 layout (white, black titles, navy headings, grey-blue captions); one font for Latin and CJK
const FONT = 'Microsoft JhengHei';
const THEME = {
  name: 'Midterm Clean',
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: '000000', lt1: 'FFFFFF', dk2: '192D3C', lt2: 'F1F4F6',
    accent1: 'E8892B', accent2: '567286', accent3: '9AABB8', accent4: '2E7D6B',
    accent5: 'D4E1EA', accent6: '5C6B76', hlink: '567286', folHlink: '5C6B76',
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';            // 13.333 x 7.5 in
pres.title = 'Midterm02 Visual SLAM';
pres.author = '王祈淳';
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const S = pres.ShapeType;
const LANG = 'zh-TW';

// ---------- layouts ----------
pres.defineSlideMaster({
  title: 'TITLE',
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 2.75, w: 11.73, h: 1.3, fontSize: 54, align: 'center',
      valign: 'middle', color: C.text1, margin: 0 }, text: '' } },
    { placeholder: { options: { name: 'body', type: 'body', x: 0.8, y: 4.55, w: 11.73, h: 0.55, fontSize: 22, align: 'center',
      valign: 'middle', color: C.text1, margin: 0 }, text: '' } },
  ],
});
pres.defineSlideMaster({
  title: 'CONTENT',
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.9, y: 0.35, w: 11.6, h: 0.95, fontSize: 36, align: 'left',
      valign: 'middle', color: C.text1, margin: 0 }, text: '' } },
  ],
});

// ---------- helpers ----------
const T = (s, o) => ({ text: s, options: Object.assign({ lang: LANG }, o || {}) });
function text(slide, content, opts) {
  slide.addText(content, Object.assign({ isTextBox: true, margin: 0, lang: LANG, valign: 'top' }, opts));
}
function imgSize(f) {
  const b = fs.readFileSync(f);
  if (b.readUInt32BE(0) === 0x89504e47) return [b.readUInt32BE(16), b.readUInt32BE(20)];   // PNG
  for (let i = 2; i < b.length;) {                                                          // JPEG: find SOFn
    const marker = b.readUInt16BE(i), len = b.readUInt16BE(i + 2);
    if (marker >= 0xffc0 && marker <= 0xffc3) return [b.readUInt16BE(i + 7), b.readUInt16BE(i + 5)];
    i += 2 + len;
  }
  throw new Error('unknown image size: ' + f);
}
// picture fitted inside (x, y, w, h), top-centred; returns the bottom edge
function figure(slide, file, x, y, w, h, alt) {
  const [pw, ph] = imgSize(ASSET(file));
  let fw = w, fh = w * ph / pw;
  if (fh > h) { fh = h; fw = h * pw / ph; }
  slide.addImage({ path: ASSET(file), x: x + (w - fw) / 2, y, w: fw, h: fh, altText: alt, objectName: 'figure ' + file });
  return y + fh;
}
// Midterm01 slide body: headed blocks in a narrow left column, two pictures on the right, result at the bottom left
function blocks(slide, items, x = 0.7, y0 = 1.5, w = 4.9, gap = 0.22) {
  let y = y0;
  items.forEach(([head, body, bodyH], i) => {
    text(slide, head, { x, y, w, h: 0.4, fontSize: 20, bold: true, color: C.text2, objectName: 'block head ' + i });
    text(slide, body, { x, y: y + 0.44, w, h: bodyH, fontSize: 17, color: C.text1, lineSpacingMultiple: 1.1,
      objectName: 'block body ' + i });
    y += 0.44 + bodyH + gap;
  });
}
function result(slide, big, small, x, y, w) {
  text(slide, [T(big, { fontSize: 22, bold: true, color: C.text2, breakLine: true }),
    T(small, { fontSize: 13, color: C.accent2 })], { x, y, w, h: 0.85, paraSpaceAfter: 2, objectName: 'result' });
}
function caption(slide, s, x, y, w, h = 0.5) {
  text(slide, s, { x, y, w, h, fontSize: 13, color: C.accent2, objectName: 'caption' });
}
function table(slide, header, rows, opts) {
  const head = header.map((t) => ({ text: t, options: { bold: true, color: HEX.dk2, fill: { color: 'E9F1F6' }, lang: LANG } }));
  const body = rows.map((r) => r.map((t) => (typeof t === 'string'
    ? { text: t, options: { color: HEX.dk1, lang: LANG } }
    : { text: t.text, options: Object.assign({ color: HEX.dk1, lang: LANG }, t.options) })));
  slide.addTable([head, ...body], Object.assign({ fontSize: 15, valign: 'middle', margin: [0, 0.1, 0, 0.1],
    border: { type: 'solid', pt: 0.75, color: HEX.accent5 } }, opts));
}

let s;
// ---------- 1. title ----------
pres.addSection({ title: '開場' });
s = pres.addSlide({ masterName: 'TITLE', sectionTitle: '開場' });
s.addText('Midterm02 Visual SLAM', { placeholder: 'title' });
s.addText('王祈淳 112611054 機械系大四｜單人一組', { placeholder: 'body', lang: LANG });
s.addNotes('（約 10 秒）大家好，我是王祈淳，這組只有我一個人。今天介紹我在 Midterm02 Visual SLAM 裡自己想出來的方法，以及它們帶來的成果。');

// ---------- 2. results ----------
pres.addSection({ title: '成果' });
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: '成果' });
s.addText('成果：Track2 Public 25.065 → 0.152', { placeholder: 'title', lang: LANG });
// values sit in the category labels: data labels on a log axis are placed inconsistently between viewers
const names = ['D1 DROID 原樣', 'D2 ＋相機自校正', 'D6 ＋相機高度校正尺度', 'D8 ＋先粗後細閉環', 'P1 ＋反向重訪約束',
  'F1 ＋全解析度 BA', 'F1 ＋補停車斷點', 'F1 ＋學習式特徵'];
const values = [25.065, 3.318, 2.481, 1.466, 0.457, 0.254, 0.242, 0.152];
const labels = names.map((n, i) => n + '｜' + values[i].toFixed(3));
const colors = values.map((v, i) => (i === values.length - 1 ? HEX.accent1 : v > 0.658 ? HEX.accent3 : HEX.dk2));
s.addChart(pres.ChartType.bar, [{ name: 'Track2 Public', labels, values }], {
  x: 0.6, y: 1.45, w: 7.6, h: 4.95, barDir: 'bar', catAxisOrientation: 'maxMin',
  valAxisLogScaleBase: 10, valAxisMinVal: 0.1, valAxisMaxVal: 100, valAxisCrossesAt: 0.1, valAxisLabelFormatCode: '0.##',
  chartColors: colors, barGapWidthPct: 45, showLegend: false, showValue: false,
  catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 13, catAxisLabelFontFace: '+mn-lt',
  catAxisLineShow: false,
  valAxisLabelColor: HEX.accent2, valAxisLabelFontSize: 11, valAxisLabelFontFace: '+mn-lt',
  showValAxisTitle: true, valAxisTitle: 'Track2 Public ATE（對數刻度，越低越好）', valAxisTitleFontSize: 11,
  valAxisTitleColor: HEX.accent2, valAxisTitleFontFace: '+mn-lt',
  valGridLine: { color: HEX.accent5, size: 0.75 }, catGridLine: { style: 'none' },
  altText: 'Track2 每一步改動後的 Public 分數', objectName: 'score chart',
});
[[HEX.accent3, '比 baseline 0.658 差'], [HEX.dk2, '優於 baseline'], [HEX.accent1, '最終版本']].forEach(([col, lab], i) => {
  const x = 0.75 + i * 2.45;
  s.addShape(S.rect, { x, y: 6.52, w: 0.18, h: 0.18, fill: { color: col }, line: { color: col }, objectName: 'legend ' + i });
  text(s, lab, { x: x + 0.28, y: 6.44, w: 2.1, h: 0.34, fontSize: 12, color: C.accent2, valign: 'middle',
    objectName: 'legend label ' + i });
});
[['Track2', '0.152', 'baseline 0.658｜起點 DROID 原樣 25.065'], ['Track1', '0.068', 'baseline 0.955｜相機自校正＋DROID-SLAM']]
  .forEach(([tr, v, sub], i) => {
    const y = 1.5 + i * 1.2;
    text(s, [T(tr + '　', { fontSize: 18, bold: true, color: C.text2 }), T(v, { fontSize: 34, bold: true, color: C.text2 })],
      { x: 8.55, y, w: 4.3, h: 0.62, valign: 'bottom', objectName: 'score ' + tr });
    text(s, sub, { x: 8.55, y: y + 0.66, w: 4.3, h: 0.34, fontSize: 13, color: C.accent2, objectName: 'score sub ' + tr });
  });
const yb = figure(s, 'track2_topview.png', 8.55, 3.95, 4.3, 2.3, 'Track2 俯視軌跡：D2 與最終版本');
caption(s, '同一條路去回兩趟：D2 相距中位數 13.5 m，最終版本約一個對向車道寬', 8.55, yb + 0.05, 4.3, 0.5);
// what is off the shelf and what is mine: the course grades own ideas on top of existing systems (slide 22-23)
text(s, [T('現成元件：', { bold: true, color: C.text2 }),
  T('DROID-SLAM、GTSAM、OpenCV SIFT、SuperPoint＋LightGlue、small_gicp，以及官方提供的 LoGeR 點雲。', { breakLine: true }),
  T('自己做的：', { bold: true, color: C.text2 }),
  T('圖中每一步的改動——相機自校正、相機高度校正尺度、先粗後細閉環、反向重訪約束、DROID 與全解析度 BA 的串接。')],
{ x: 0.6, y: 6.9, w: 12.2, h: 0.5, fontSize: 11, color: C.accent2, lineSpacingMultiple: 1.05, objectName: 'off-the-shelf vs own' });
s.addNotes('（約 30 秒）先講成果。Track2 從 DROID-SLAM 原樣的 25.065 降到 0.152，Track1 是 0.068，兩條都低於 baseline。' +
  '左邊每一條是一個改動；右下的俯視圖中，灰色虛線是一開始的版本，同一條路去回兩趟分開十幾公尺，橘色的最終版本只差約一個對向車道。' +
  '最下面一行是分工：DROID-SLAM、GTSAM、SuperPoint 和 LightGlue 這些是現成元件，圖中每一步的改動都是我自己做的。' +
  '先用一段影片看每一步怎麼改變軌跡，再挑四個我自己想出來的方法說明：相機自校正、用相機高度校正尺度、反向重訪約束，以及結合 DROID 和全解析度 BA。');

// ---------- 3. comparison video (make_compare_video.py) ----------
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: '成果' });
s.addText('Track2 軌跡演進（影片）', { placeholder: 'title', lang: LANG });
const cover = 'data:image/png;base64,' + fs.readFileSync(ASSET('track2_compare_cover.png')).toString('base64');
s.addMedia({ type: 'video', path: ASSET('track2_compare.mp4'), x: 1.67, y: 1.4, w: 10.0, h: 5.625, cover,
  objectName: 'track2 comparison video' });
caption(s, '左上放大起點與終點；下方是這一步把軌跡移動了多少、在哪裡。22 秒，點一下播放。',
  1.67, 7.07, 10.0, 0.35);
s.addNotes('（約 25 秒，播放影片）這段影片把每一步的軌跡接起來比較。D1 原樣時形狀完全錯，頭尾差 800 公尺；' +
  '加上相機自校正，形狀出來了，但頭尾還差 33 公尺；相機高度校正尺度讓街區兩圈疊得更好；先粗後細閉環把頭尾從 33 公尺接到 4 公尺；' +
  '後面幾步的改變在 1 到 2 公尺以內，俯視圖看不太出來，所以下方畫出每一步移動了哪裡：例如反向重訪約束的修正集中在同一條路來回的灰底路段。' +
  'Public 一路降到 0.152。');

// ---------- 3b. real RViz footage (slides_src/rviz_record.rviz + scripts/dev.sh replay, recorded with x11grab) ----------
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: '成果' });
s.addText('RViz 實際畫面：Track2 重播（影片）', { placeholder: 'title', lang: LANG });
const rvizCover = 'data:image/png;base64,' + fs.readFileSync(ASSET('track2_rviz_cover.png')).toString('base64');
s.addMedia({ type: 'video', path: ASSET('track2_rviz.mp4'), x: 2.36, y: 1.4, w: 8.61, h: 5.6, cover: rvizCover,
  objectName: 'track2 rviz video' });
caption(s, '最終結果逐幀重播（4 倍速）：點雲地圖一路長出來；橘＝最終軌跡，灰藍＝D2。24 秒，點一下播放。',
  2.36, 7.07, 8.61, 0.35);
s.addNotes('（約 25 秒，播放影片）這是 RViz 的實際畫面，把最終結果逐幀重播，左上是當下的前鏡頭。點雲地圖一路長出來；' +
  '橘色是最終軌跡，灰藍色是一開始的 D2。開回起點的那段路，D2 和去程分開了十幾公尺，最終版本則沿著同一條路回到起點。');

// ---------- 4. self-calibration ----------
pres.addSection({ title: '方法' });
const RX = 5.85, RW = 7.0;
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: '方法' });
s.addText('相機自校正，再交給 DROID-SLAM', { placeholder: 'title', lang: LANG });
blocks(s, [
  ['Observation', '官方只給針孔內參：\nDROID 原樣 25.065；重投影殘差\n隨半徑有約 0.1 px 的波形。', 0.85],
  ['Key Idea', '沒校正的徑向畸變被 BA 吸收成\n軌跡變形。畸變是相機本身的特性，\n在自己的 BA 估出，就能交給 DROID。', 0.85],
  ['Method', 'BA 裡把 k1、k2 與主點當變數；\n去畸變後的影像再交給 DROID-SLAM。', 0.6],
]);
result(s, 'Track2 25.065 → 3.318', 'Track1 同樣做法 0.068（目前最佳）', 0.7, 6.0, 4.9);
let yf = figure(s, 'fig_distortion.png', RX, 1.45, RW, 2.4, '自校正估出的徑向畸變');
caption(s, '自校正估出的畸變（右圖箭頭放大 25 倍）：半徑 0.5 處 −4.4 px，角落回到約 0；主點 ×官方 → ＋自校正', RX, yf + 0.04, RW, 0.35);
table(s, ['參數', '官方', '自校正', '前半段', '後半段'], [
  ['cy (px)', '464.3', '455.1', '457.2', '458.5'],
  ['k1', '0', '−0.0555', '−0.0574', '−0.0572'],
  ['k2', '0', '+0.0864', '+0.0894', '+0.0866'],
], { x: RX, y: 4.5, w: RW, colW: [1.4, 1.2, 1.5, 1.45, 1.45], rowH: 0.4, fontSize: 14, objectName: 'calibration table' });
caption(s, 'Track1（有 IMU 可獨立檢查）：前後兩半的觀測互不重疊，估出的畸變幾乎相同 → 是相機本身的特性；\n31 萬個觀測只多 4 個參數，BA 代價降 12.5%；DROID 沒參與估計，用校正後影像也往同方向修正。',
  RX, 6.15, RW, 0.75);
s.addNotes('（約 50 秒）第一個方法是相機自校正。DROID 原樣用官方針孔內參只有 25。我在自己寫的 BA 裡看到重投影殘差隨半徑有 0.1 像素的波形，' +
  '判斷是沒校正的徑向畸變被吸收成軌跡變形。右上是估出的畸變：半徑 0.5 的地方差 4.4 像素。特別的地方是：畸變是相機本身的特性，' +
  '所以在自己的 BA 裡估出來，再把去畸變的影像交給完全沒參與估計的 DROID。前後兩半資料各自估出的畸變幾乎一樣，表示不是過擬合。' +
  'Track2 從 25 降到 3.3，Track1 用同樣做法是目前最佳的 0.068。');

// ---------- 5. LoGeR scale from camera height ----------
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: '方法' });
s.addText('用相機高度校正 LoGeR 的尺度', { placeholder: 'title', lang: LANG });
blocks(s, [
  ['Observation', '把 LoGeR 深度直接給 DROID 當\n先驗：Public 3.318 → 11.463，\n反而變差。', 0.85],
  ['Key Idea', '同一台相機，LoGeR 量到的離地高度\n卻在中位數的 0.73–1.33 倍間變動；\n它的尺度誤差和高度相關 0.958。', 0.85],
  ['Method', '真實高度固定：每幀深度乘\n「高度中位數 ÷ 該幀高度」，\n再當 DROID 的弱先驗。', 0.85],
]);
result(s, 'Public 3.318 → 2.481', '直接用 LoGeR 是 11.463：外部模型要先用物理不變量校正', 0.7, 6.0, 4.9);
yf = figure(s, 'fig_height_clouds.png', RX, 1.45, RW, 2.3, '兩幀 LoGeR 點雲的側視圖與相機高度');
caption(s, '同一台相機的兩幀 LoGeR 點雲（側視）：量到的相機高度差了 1.8 倍', RX, yf + 0.04, RW, 0.35);
yf = figure(s, 'fig_scale_height.png', RX, yf + 0.5, RW, 2.3, 'LoGeR 相機高度與尺度比沿路線的變化');
caption(s, '整條路線（100 幀平均）：LoGeR 尺度 ÷ 影像尺度（橘）跟著 LoGeR 量到的高度（深藍）走', RX, yf + 0.04, RW, 0.35);
s.addNotes('（約 50 秒）第二個方法處理尺度。單目沒有絕對尺度，直接用官方 LoGeR 點雲的深度當先驗，結果從 3.3 變差到 11.5。' +
  '右上是同一台相機的兩幀點雲，LoGeR 量到的相機高度一個 1.48、一個 0.82，差了 1.8 倍；右下是整條路線，' +
  'LoGeR 的尺度誤差和它量到的高度相關 0.958。相機固定在車上，真實高度不會變，所以用高度比把每幀尺度校正回來，分數變成 2.481。');

// ---------- 6. opposite-direction revisits ----------
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: '方法' });
s.addText('反向重訪：只用可信的分量', { placeholder: 'title', lang: LANG });
blocks(s, [
  ['Observation', '同一條路來回兩趟（約 55% 路線）\n看的是相反方向，特徵配不起來，\n高度差到 0.8 m。', 0.85],
  ['Key Idea', '深度誤差把兩側點沿各自視線推開：\n橫向、垂直大致抵消，可以信；\n沿線相減後加倍（實測偏 1.4–2 m）。', 0.85],
  ['Method', '兩趟各取 45 幀點雲拼小地圖，\n用 GICP 對齊，只用橫向與垂直。', 0.6],
]);
result(s, 'Public 1.466 → 0.457', '低於 baseline 0.658', 0.7, 6.0, 4.9);
yf = figure(s, 'fig_opposite_pair.jpg', RX, 1.45, RW, 2.3, '同一段路的去程與回程影像');
caption(s, '同一段路：去程第 ' + STATS.opposite_pair[0] + ' 幀與回程第 ' + STATS.opposite_pair[1] + ' 幀，看的是相反方向',
  RX, yf + 0.04, RW, 0.35);
yf = figure(s, 'fig_opposite_dz.png', RX, yf + 0.5, RW, 2.3, '反向重訪配對的高度差，D8 與 P1');
caption(s, '158 對反向配對的高度差：中位數 0.21 → 0.09 m。留出驗證（一半配對不參與約束）：垂直 0.120 → 0.039 m',
  RX, yf + 0.04, RW, 0.35);
s.addNotes('（約 50 秒）第三個方法是反向重訪。Track2 有一半以上的路是同一條路來回兩趟，右上是同一段路的去程和回程，看的方向完全相反，' +
  '特徵配不起來，所以這些路段沒有約束，高度差到 0.8 公尺。我把兩趟的點雲各拼成小地圖再對齊。關鍵是判斷哪個分量能信：' +
  '深度誤差會把兩側的點沿各自的視線往外推，橫向和垂直大致抵消，沿線方向卻會加倍，實測也全部同號偏 1.4 到 2 公尺，所以只用橫向和垂直。' +
  '右下是結果，高度差明顯變小；一半配對留著只拿來檢查，也一樣變好。Public 從 1.466 降到 0.457，低於 baseline。');

// ---------- 7. DROID poses + full-resolution BA ----------
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: '方法' });
s.addText('DROID 位姿＋全解析度 BA', { placeholder: 'title', lang: LANG });
blocks(s, [
  ['Observation', 'DROID 大範圍形狀準，但只在\n半解析度估計；自寫的全解析度\nBA 準，初值卻在長路線壞掉。', 0.85],
  ['Key Idea', '兩個系統互補：DROID 的軌跡\n（含閉環與反向約束）當初值，\nBA 只負責細修。', 0.85],
  ['Method', '全解析度 SIFT＋SuperPoint／\nLightGlue 特徵進 GTSAM BA，\n同時自校正內參。', 0.85],
]);
result(s, 'Public 0.457 → 0.152', '初始重投影誤差 0.63 px；跨圈軌跡 2.5 萬 → 13.1 萬', 0.7, 6.0, 4.9);
yf = figure(s, 'fig_crosslap_matches.jpg', RX, 1.45, RW, 2.3, '兩次經過同一處的跨圈特徵配對');
caption(s, '跨圈觀測示意：第 ' + STATS.crosslap_pair[0] + ' 幀與第 ' + STATS.crosslap_pair[1] +
  ' 幀經過同一處，SIFT 配對（RANSAC 內點 ' + STATS.crosslap_pair[2] + '）', RX, yf + 0.04, RW, 0.35);
table(s, ['版本', '改動（每一步只改一件事）', 'Public'], [
  ['P1', 'DROID＋閉環＋反向約束', '0.457'],
  ['F1', '＋全解析度 SIFT BA', '0.254'],
  ['F1＋weak', '＋停車、起步處補 DROID 里程計邊', '0.242'],
  [{ text: 'F1＋learned', options: { bold: true } }, { text: '＋SuperPoint／LightGlue 特徵', options: { bold: true } },
    { text: '0.152', options: { bold: true, color: HEX.accent1 } }],
], { x: RX, y: 4.35, w: RW, colW: [1.7, 4.2, 1.1], rowH: 0.42, fontSize: 14, objectName: 'ba table' });
s.addNotes('（約 50 秒）最後一個方法是結合兩個系統。DROID 的大範圍形狀已經修好，但只在半解析度估計；' +
  '我自己寫的全解析度 BA 很準，但它自己的初始軌跡在長路線會壞。所以讓兩者互補：用 DROID 加上閉環和反向約束的軌跡當初值，' +
  'BA 只負責細修，初始重投影誤差只有 0.63 像素。右上是不同圈經過同一處的特徵配對，這種跨圈觀測把各圈綁在一起；' +
  '再加入 SuperPoint 和 LightGlue，跨圈軌跡變成 5 倍，最後 Track2 是 0.152。以上是我的報告，謝謝大家。');

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  // theme East Asian font -> same face (pptxgenjs only writes the latin faces); copy files only, no folder entries
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  const out = new JSZip();
  for (const [name, f] of Object.entries(zip.files)) {
    if (f.dir) continue;
    if (/^ppt\/theme\/theme\d+\.xml$/.test(name)) {
      out.file(name, (await f.async('string'))
        .replace(/(<a:(?:major|minor)Font>[\s\S]*?)<a:ea typeface="[^"]*"\s*\/>/g, `$1<a:ea typeface="${FONT}"/>`),
      { createFolders: false });
    } else {
      out.file(name, await f.async('nodebuffer'), { createFolders: false });
    }
  }
  fs.writeFileSync(OUT, await out.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' }));
  console.log('wrote', OUT);
})();
