#!/usr/bin/env python3
"""Revise the user's deck so the talk is built around "DROID is strong, so why add more?".

  ~/miniforge3/bin/python deliverables/slides_src/revise_deck_motivation.py <in.pptx> <out.pptx>

- inserts a new slide 3 "DROID 很強，為什麼還要加東西？" (what DROID is good at, the five assumptions it
  relies on, which ones Track2 breaks, and which step fixes each one);
- adds a "DROID 盲點 n" chip to the four method slides so they map onto that table;
- rewrites every slide's speaker notes so each step starts from its motivation.
Slide bodies are otherwise untouched (styles are cloned from the existing slides).
"""
import copy
import sys

from lxml import etree
from pptx import Presentation
from pptx.util import Emu, Inches, Pt

A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
NS = {'a': A, 'p': P}

src, dst = sys.argv[1], sys.argv[2]
prs = Presentation(src)
S = list(prs.slides)
assert len(S) == 8 and S[4].shapes[0].text_frame.text.startswith('相機自校正'), 'unexpected deck'


def by_name(slide, name):
    return next(sh for sh in slide.shapes if sh.name == name)


def set_paras(sp_el, lines):
    """Replace the paragraphs of a cloned text box, keeping the first paragraph's formatting per line.
    lines: list of str or (str, overrides) where overrides may set 'sz', 'b', 'clr' (scheme name)."""
    body = sp_el.find('.//p:txBody', NS)
    paras = body.findall('a:p', NS)
    proto = [copy.deepcopy(p) for p in paras]
    for p in paras:
        body.remove(p)
    for i, item in enumerate(lines):
        text, ov = (item, {}) if isinstance(item, str) else item
        p = copy.deepcopy(proto[min(i, len(proto) - 1)])
        runs = p.findall('a:r', NS)
        for r in runs[1:]:
            p.remove(r)
        r = runs[0]
        r.find('a:t', NS).text = text
        rpr = r.find('a:rPr', NS)
        if 'sz' in ov:
            rpr.set('sz', str(ov['sz']))
        if 'b' in ov:
            rpr.set('b', '1' if ov['b'] else '0')
        if 'clr' in ov:
            rpr.find('.//a:schemeClr', NS).set('val', ov['clr'])
        body.append(p)


def place(sp_el, x, y, w, h):
    off = sp_el.find('.//a:xfrm/a:off', NS)
    ext = sp_el.find('.//a:xfrm/a:ext', NS)
    off.set('x', str(int(Inches(x)))); off.set('y', str(int(Inches(y))))
    ext.set('cx', str(int(Inches(w)))); ext.set('cy', str(int(Inches(h))))


# ---------------------------------------------------------------- new slide 3
src5, src8 = S[4], S[7]
new = prs.slides.add_slide(src5.slide_layout)
tree = new.shapes._spTree
for sh in list(new.shapes):          # drop the layout's auto placeholders; clone the styled ones instead
    tree.remove(sh._element)
nid = [100]


def clone(el):
    e = copy.deepcopy(el)
    nid[0] += 1
    e.find('.//p:cNvPr', NS).set('id', str(nid[0]))
    tree.append(e)
    return e


title = clone(src5.shapes[0]._element)
set_paras(title, ['DROID 很強，為什麼還要加東西？'])

head_t = by_name(src5, 'block head 0')._element
body_t = by_name(src5, 'block body 0')._element
res_t = by_name(src5, 'result')._element
cap_t = by_name(src5, 'caption')._element

h = clone(head_t); place(h, 0.7, 1.5, 4.3, 0.4); set_paras(h, ['DROID 擅長的'])
b = clone(body_t); place(b, 0.7, 1.94, 4.3, 1.2)
set_paras(b, ['Track1 原樣 0.085，和自寫 BA 一樣；',
              '兩者原理不同，軌跡只差約 4 cm。',
              '停車時 SUV 從正前方橫越也沒被騙。'])
h = clone(head_t); place(h, 0.7, 3.3, 4.3, 0.4); set_paras(h, ['但 Track2 原樣是 25.065'])
b = clone(body_t); place(b, 0.7, 3.74, 4.3, 1.2)
set_paras(b, ['DROID 的準建立在右邊 5 個假設上。',
              'Track1 只破第 ①（內參）→ 只修它；',
              'Track2 2.1 km 幾乎不重複 → 全破。'])
r = clone(res_t); place(r, 0.7, 5.2, 4.3, 1.4)
set_paras(r, ['每一步＝補一個 DROID',
              ('自己看不到的盲點', {'sz': 2200, 'b': True, 'clr': 'tx2'}),
              ('沒有盲點就不加：Track1 多接 BA 變 0.074', {'sz': 1300, 'b': False, 'clr': 'accent2'})])

# table cloned from slide 8, rebuilt with 4 columns and 6 rows
gf = clone(by_name(src8, 'ba table')._element)
gf.find('.//p:cNvPr', NS).set('name', 'droid blind spots table')
off = gf.find('p:xfrm/a:off', NS); ext = gf.find('p:xfrm/a:ext', NS)
off.set('x', str(int(Inches(5.3)))); off.set('y', str(int(Inches(1.5))))
cols = [1.75, 3.7, 1.3, 0.8]
ext.set('cx', str(int(Inches(sum(cols))))); ext.set('cy', str(int(Inches(4.7))))
tbl = gf.find('.//a:tbl', NS)
grid = tbl.find('a:tblGrid', NS)
gcol = grid.findall('a:gridCol', NS)
proto_col = gcol[0]
for g in gcol:
    grid.remove(g)
for i, w in enumerate(cols):
    g = copy.deepcopy(proto_col); g.set('w', str(int(Inches(w))))
    cid = g.find('.//{http://schemas.microsoft.com/office/drawing/2014/main}colId')
    if cid is not None:
        cid.set('val', str(30000 + i))
    grid.append(g)
rows = tbl.findall('a:tr', NS)
head_cell = copy.deepcopy(rows[0].findall('a:tc', NS)[0])
body_cell = copy.deepcopy(rows[1].findall('a:tc', NS)[0])
last_pub = copy.deepcopy(rows[-1].findall('a:tc', NS)[-1])     # orange 0.152 cell
for tr in rows:
    tbl.remove(tr)


def cell(proto, text, sz=None, bold=None):
    c = copy.deepcopy(proto)
    p = c.find('.//a:p', NS)
    for rr in p.findall('a:r', NS)[1:]:
        p.remove(rr)
    rr = p.find('a:r', NS)
    rr.find('a:t', NS).text = text
    rpr = rr.find('a:rPr', NS)
    if sz:
        rpr.set('sz', str(sz))
    if bold is not None:
        rpr.set('b', '1' if bold else '0')
    tcpr = c.find('a:tcPr', NS)
    tcpr.set('marL', str(int(Inches(0.08)))); tcpr.set('marR', str(int(Inches(0.06))))
    return c


def row(cells, hgt):
    tr = etree.SubElement(tbl, '{%s}tr' % A); tr.set('h', str(int(Inches(hgt))))
    for c in cells:
        tr.append(c)


row([cell(head_cell, t, 1300) for t in ('DROID 的假設', 'Track2 為什麼不成立', '我補的', 'Public')], 0.42)
DATA = [('① 內參正確', '殘餘畸變 −4.4 px 被吸收成軌跡彎曲，殘差看不出來', '相機自校正', '3.318'),
        ('② 尺度不飄', '單目沒有尺度；LoGeR 深度逐幀 0.73–1.33 倍，直接用反而 11.463', '高度校正尺度', '2.481'),
        ('③ 閉環就在附近', '全域 BA 只連估計中相近的 keyframe；起終點差 33 m，光流接不上', '先粗後細閉環', '1.466'),
        ('④ 重訪看到同一面', '約 55% 路線來回兩趟，視線相反，特徵配不起來', '反向重訪約束', '0.457'),
        ('⑤ 半解析度夠用', '光流只在 720×464；調高 DROID 解析度，軌跡幾乎不動', '全解析度 BA＋學習式特徵', '0.152')]
for i, (a_, b_, c_, d_) in enumerate(DATA):
    last = i == len(DATA) - 1
    row([cell(body_cell, a_, 1300, True), cell(body_cell, b_, 1200), cell(body_cell, c_, 1300),
         cell(last_pub if last else body_cell, d_, 1300)], 0.84)

cap = clone(cap_t); place(cap, 5.3, 6.32, 7.55, 0.5)
set_paras(cap, ['Public 欄是補完這一步後的分數（DROID 原樣 25.065；baseline 0.658）。③ 沒有單獨一頁，在軌跡影片裡說明。'])

# move the new slide to position 3
ids = prs.slides._sldIdLst
el = ids[-1]
ids.remove(el)
ids.insert(2, el)

# ---------------------------------------------------------------- chips on the method slides
CHIPS = {4: 'DROID 盲點 ①：內參不對', 5: 'DROID 盲點 ②：尺度會飄', 6: 'DROID 盲點 ④：反向看不到同一面',
         7: 'DROID 盲點 ⑤：只用半解析度'}
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
for idx, text in CHIPS.items():
    s = S[idx]
    w = 0.32 + 0.19 * len(text)
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(12.63 - w), Inches(0.62), Inches(w), Inches(0.42))
    sh.name = 'blind spot chip'
    sh.adjustments[0] = 0.5
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor(0xFD, 0xF0, 0xE2)
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = Inches(0.1); tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    run = p.add_run(); run.text = text
    run.font.size = Pt(14); run.font.bold = True; run.font.color.rgb = RGBColor(0xB8, 0x5F, 0x0E)

# ---------------------------------------------------------------- speaker notes
NOTES = [
    # 1 title
    '（約 10 秒）大家好，我是王祈淳，這組只有我一個人。今天回答一個問題：DROID-SLAM 已經很強，為什麼我還要在它前後加這麼多東西？'
    '每一步我都先講看到什麼問題，再講怎麼做。',
    # 2 results
    '（約 25 秒）先看結果。Track2 的 DROID 原樣是 25.065，比 baseline 0.658 差 38 倍；左邊每一條是一次改動，最後到 0.152，Track1 是 0.068。'
    '右下灰色是早期版本，同一條路來回兩趟分開十幾公尺，橘色最終版只差約一個對向車道。DROID、GTSAM、SuperPoint 是現成元件，每一步改動是我做的。'
    '那 DROID 明明很強，為什麼原樣在 Track2 這麼差？',
    # 3 NEW: why DROID is not enough
    '（約 45 秒）DROID 確實很強：Track1 它原樣就是 0.085，和我從頭寫的 BA 一樣，兩個原理完全不同的系統，軌跡只差約 4 公分。'
    '但它的準建立在右邊五個假設上：內參是對的、尺度不會飄、閉環就在附近、重訪看得到同一面、半解析度就夠。'
    'Track1 只有 1300 多幀、繞三圈、閉環很密，只破了第一個，所以 Track1 我只修內參；再多接 BA，反而從 0.068 變成 0.074。'
    'Track2 是 2.1 公里、幾乎不重複的路線，五個全破。所以我的原則是：每一步補一個 DROID 自己看不到的盲點，沒有盲點就不加。',
    # 4 video
    '（約 35 秒，播放影片）影片依序疊上每一步。原樣時形狀完全錯，頭尾差 800 公尺；自校正後形狀出來了，但頭尾還差 33 公尺。'
    '這是盲點三：DROID 的全域 BA 只連目前估計中相近的 keyframe，我直接把閉環邊加給它，起終點還是接不上，因為光流初值差太遠。'
    '所以先用 PnP 量的相對位姿做 pose graph 粗略拉近，再交回 DROID 細修，頭尾從 33 接到 4 公尺，分數 1.466。後面幾步只差一兩公尺，下方畫出每一步改了哪裡。',
    # 5 rviz
    '（約 20 秒，播放影片）這是最終結果在 RViz 逐幀重播，左上是前鏡頭。橘色是最終軌跡，灰藍是早期的 D2。'
    '開回起點那段，D2 和去程分開十幾公尺，最終版沿同一條路回來，這就是閉環和反向重訪補起來的。',
    # 6 self-calibration
    '（約 45 秒）盲點一：DROID 完全相信給它的內參。官方只給針孔內參，原樣 25。它為什麼自己發現不了？'
    '前進運動時，沒校正的畸變會被吸收成軌跡變形，重投影殘差看起來仍然正常，而 DROID 不估內參。'
    '我是在自己的 BA 裡看到殘差隨半徑有 0.1 像素的波形，才懷疑是畸變，就把 k1、k2 和主點當變數估出來，半徑 0.5 處差 4.4 像素。'
    '畸變是相機的特性，所以能把去畸變的影像交給沒參與估計的 DROID；前後兩半資料估出幾乎一樣的值，不是過擬合。Track2 從 25 降到 3.3，Track1 就是 0.068。',
    # 7 height scale
    '（約 40 秒）盲點二：單目沒有尺度，兩公里會慢慢飄。直覺是把官方 LoGeR 深度給 DROID 當先驗，結果反而從 3.3 變差到 11.5，因為 LoGeR 自己的尺度也在飄。'
    '右上是同一台相機，LoGeR 量到的高度一個 1.48、一個 0.82；右下整條路線，它的尺度誤差和量到的高度相關 0.958。'
    '相機鎖在車上，真實高度不會變，所以高度就是一把尺：每幀深度乘上高度中位數除以該幀高度，再交給 DROID，變成 2.481。外部模型不能直接信，要先用物理不變量校正。',
    # 8 opposite revisits
    '（約 40 秒）盲點四：DROID 的重訪要看到同一面。Track2 約 55% 的路來回各走一次，右上同一處的去程和回程視線完全相反，特徵配不起來，兩趟高度差到 0.8 公尺。'
    '影像配不起來，但幾何還在：我把兩趟各 45 幀的點雲拼成小地圖，用 GICP 對齊。關鍵是不全信：深度誤差讓沿線方向加倍偏差，實測全部同號偏 1.4 到 2 公尺，'
    '所以只用橫向和垂直。一半配對留著只拿來檢查，也一樣變好。1.466 降到 0.457，第一次低於 baseline。',
    # 9 DROID + full-res BA
    '（約 55 秒）盲點五：DROID 只在半解析度 720×464 估光流。把 DROID 解析度調高？我試過，軌跡幾乎不動，它是在更小的影像上訓練的。'
    '反過來，我自寫的全解析度 BA 局部很準，但它自己的初值在兩公里會壞。所以分工：DROID 加閉環和反向約束的軌跡當初值，決定大範圍形狀；'
    'BA 只在原解析度細修，初始重投影誤差只有 0.63 像素，閉環和反向約束也保留成邊。0.457 降到 0.254。'
    '最後兩小步：停車時沒有視差，BA 圖斷開、軌跡折彎，就借 DROID 的里程計補邊；SIFT 在柏油路和樹叢跨圈配對太少，加 SuperPoint、LightGlue 後跨圈軌跡變 5 倍，到 0.152。'
    '總結：DROID 是很好的前端，我做的是找出它在這條路線上看不到的地方，一個一個補起來。謝謝大家。',
]
slides = list(prs.slides)
assert len(slides) == len(NOTES) == 9
for s, n in zip(slides, NOTES):
    ns = s.notes_slide
    if ns.notes_text_frame is None:   # the deck's notes master has no body placeholder: clone slide 5's
        body = next(sh for sh in src5.notes_slide.placeholders if sh.placeholder_format.type == 2)
        ns.shapes._spTree.append(copy.deepcopy(body._element))
    ns.notes_text_frame.text = n

prs.save(dst)
# python-pptx declares the original jpgs only as per-part Overrides; restore the Default entry the source deck had
import shutil, zipfile
tmp = dst + '.tmp'
with zipfile.ZipFile(dst) as zi, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        data = zi.read(it.filename)
        if it.filename == '[Content_Types].xml' and b'Extension="jpg"' not in data:
            data = data.replace(b'<Default ', b'<Default Extension="jpg" ContentType="image/jpeg"/><Default ', 1)
        zo.writestr(it, data)
shutil.move(tmp, dst)
tot = 0
for i, n in enumerate(NOTES, 1):
    body = n.split('）', 1)[1]
    tot += len(body)
    print('slide %d: %d chars ~%.0f s' % (i, len(body), len(body) / 5.4))
print('total %d chars ~%.1f min at 5.4 chars/s (old deck pace)' % (tot, tot / 5.4 / 60))
