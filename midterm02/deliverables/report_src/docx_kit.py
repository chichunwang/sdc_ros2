"""Small python-docx toolkit that reproduces the Midterm01 report look (Word: DFKaiShu + Times New Roman + Cambria Math).

Inline markup in paragraph strings:
  *text*   italic (variables)        **text**  bold
  _{text}  subscript                 ^{text}   superscript
  `text`   monospace (paths, commands)
Display equations are built as OMML with the helpers at the bottom (rendered natively by Word and LibreOffice).
"""
import re
from copy import deepcopy

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.shared import Pt, Cm, RGBColor

CJK, LATIN, MONO, MATH = '標楷體', 'Times New Roman', 'Courier New', 'Cambria Math'
BODY_PT, CAPTION_PT, TABLE_PT = 11, 9, 9.5
HEAD_FILL, ROW_FILL, BORDER = 'E4ECF2', 'F7F9FA', 'D3DBE2'


def set_run_font(run, size=None, bold=None, italic=None, mono=False, color=None):
    run.font.name = MONO if mono else LATIN
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = OxmlElement('w:rFonts')
        rpr.insert(0, rfonts)
    for k in ('w:ascii', 'w:hAnsi', 'w:cs'):
        rfonts.set(qn(k), MONO if mono else LATIN)
    rfonts.set(qn('w:eastAsia'), CJK)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


TOKEN = re.compile(r'(\*\*.+?\*\*|\*[^*\s][^*]*?\*|_\{.+?\}|\^\{.+?\}|`.+?`)')


def add_marked(par, text, size=BODY_PT, bold=False, color=None):
    for piece in TOKEN.split(text):
        if not piece:
            continue
        kw = dict(size=size, bold=bold, color=color)
        if piece.startswith('**') and piece.endswith('**') and len(piece) > 4:
            piece, kw['bold'] = piece[2:-2], True
        elif piece.startswith('*') and piece.endswith('*') and len(piece) > 2:
            piece, kw['italic'] = piece[1:-1], True
        elif piece.startswith('_{') and piece.endswith('}'):
            r = par.add_run(piece[2:-1])
            set_run_font(r, **kw)
            r.font.subscript = True
            continue
        elif piece.startswith('^{') and piece.endswith('}'):
            r = par.add_run(piece[2:-1])
            set_run_font(r, **kw)
            r.font.superscript = True
            continue
        elif piece.startswith('`') and piece.endswith('`'):
            piece, kw['mono'] = piece[1:-1], True
            kw['size'] = size - 1.5
        r = par.add_run(piece)
        set_run_font(r, **kw)
    return par


def pformat(par, align='justify', before=0, after=6, line=18, keep_next=False, indent=None):
    pf = par.paragraph_format
    pf.alignment = {'justify': WD_ALIGN_PARAGRAPH.JUSTIFY, 'center': WD_ALIGN_PARAGRAPH.CENTER,
                    'left': WD_ALIGN_PARAGRAPH.LEFT}[align]
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    if line is None:
        pass
    elif line > 3:   # exact line pitch in points (uniform regardless of font metrics)
        pf.line_spacing = Pt(line)
        pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    else:
        pf.line_spacing = line
    pf.keep_with_next = keep_next
    if indent is not None:
        pf.left_indent = Cm(indent)
    pf.widow_control = True
    return par


class Report:
    def __init__(self):
        self.doc = Document()
        self.fig_n = 0
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.0)
        sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
        st = self.doc.styles['Normal']
        st.font.name, st.font.size = LATIN, Pt(BODY_PT)
        rpr = st.element.get_or_add_rPr()
        rf = rpr.find(qn('w:rFonts'))
        if rf is None:
            rf = OxmlElement('w:rFonts')
            rpr.insert(0, rf)
        rf.set(qn('w:eastAsia'), CJK)
        lang = OxmlElement('w:lang')
        lang.set(qn('w:val'), 'en-US')
        lang.set(qn('w:eastAsia'), 'zh-TW')
        rpr.append(lang)
        self.text_width_cm = 17.0

    # ---------------------------------------------------------------- text blocks
    def title(self, text):
        p = self.doc.add_paragraph()
        add_marked(p, text, size=22, bold=True)
        pformat(p, 'center', before=0, after=14, line=1.2)

    def meta(self, text):
        p = self.doc.add_paragraph()
        add_marked(p, text, size=BODY_PT)
        pformat(p, 'left', after=8, line=1.3)

    def h1(self, text, new_page=True):
        p = self.doc.add_paragraph()
        add_marked(p, text, size=17, bold=True)
        pformat(p, 'left', before=0, after=10, line=1.2, keep_next=True)
        p.paragraph_format.page_break_before = new_page
        self._outline(p, 0)
        return p

    def h2(self, text):
        p = self.doc.add_paragraph()
        add_marked(p, text, size=13, bold=True)
        pformat(p, 'left', before=8, after=6, line=1.2, keep_next=True)
        self._outline(p, 1)
        return p

    def _outline(self, p, level):
        ppr = p._p.get_or_add_pPr()
        ol = OxmlElement('w:outlineLvl')
        ol.set(qn('w:val'), str(level))
        ppr.append(ol)

    def para(self, text, size=BODY_PT, align='justify', after=7, keep_next=False):
        p = self.doc.add_paragraph()
        add_marked(p, text, size=size)
        pformat(p, align, after=after, keep_next=keep_next)
        return p

    def bullets(self, items, size=BODY_PT):
        for it in items:
            p = self.doc.add_paragraph()
            add_marked(p, '・' + it, size=size)
            pformat(p, 'justify', after=3, indent=0.4, line=18)
            p.paragraph_format.first_line_indent = Cm(-0.4)
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(7)

    def code(self, lines):
        for i, ln in enumerate(lines):
            p = self.doc.add_paragraph()
            r = p.add_run(ln)
            set_run_font(r, size=8.5, mono=True)
            pformat(p, 'left', after=(6 if i == len(lines) - 1 else 0), line=12, indent=0.3)

    def page_break(self):
        p = self.doc.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)

    # ---------------------------------------------------------------- figures
    def figure(self, path, caption, width_cm=17.0):
        self.fig_n += 1
        p = self.doc.add_paragraph()
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        pformat(p, 'center', before=4, after=4, line=None, keep_next=True)
        c = self.doc.add_paragraph()
        add_marked(c, '圖 %d　%s' % (self.fig_n, caption), size=CAPTION_PT)
        pformat(c, 'justify', after=10, line=14)
        return self.fig_n

    # ---------------------------------------------------------------- tables
    def table(self, rows, widths_cm, align=None, header=True, size=TABLE_PT, bold_rows=()):
        n_col = len(widths_cm)
        align = align or 'l' * n_col
        t = self.doc.add_table(rows=len(rows), cols=n_col)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        tblPr = t._tbl.tblPr
        borders = OxmlElement('w:tblBorders')
        for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            e = OxmlElement('w:' + side)
            e.set(qn('w:val'), 'single')
            e.set(qn('w:sz'), '4')
            e.set(qn('w:color'), BORDER)
            borders.append(e)
        look = tblPr.find(qn('w:tblLook'))
        mar = OxmlElement('w:tblCellMar')
        for side, v in (('top', 55), ('left', 110), ('bottom', 55), ('right', 110)):
            e = OxmlElement('w:' + side)
            e.set(qn('w:w'), str(v))
            e.set(qn('w:type'), 'dxa')
            mar.append(e)
        # schema order: ... tblInd, tblBorders, shd, tblLayout, tblCellMar, tblLook
        nxt = next((tblPr.find(qn(t_)) for t_ in ('w:shd', 'w:tblLayout', 'w:tblCellMar', 'w:tblLook')
                    if tblPr.find(qn(t_)) is not None), None)
        nxt.addprevious(borders) if nxt is not None else tblPr.append(borders)
        look.addprevious(mar) if look is not None else tblPr.append(mar)
        grid = t._tbl.tblGrid
        for gc, w in zip(grid.findall(qn('w:gridCol')), widths_cm):
            gc.set(qn('w:w'), str(int(w * 567)))
        for i, row in enumerate(rows):
            tr = t.rows[i]
            trPr = tr._tr.get_or_add_trPr()
            trPr.append(OxmlElement('w:cantSplit'))   # schema order: cantSplit before tblHeader
            if i == 0 and header:
                trPr.append(OxmlElement('w:tblHeader'))
            for j, txt in enumerate(row):
                cell = tr.cells[j]
                cell.width = Cm(widths_cm[j])
                tcPr = cell._tc.get_or_add_tcPr()
                fill = HEAD_FILL if (i == 0 and header) else (ROW_FILL if i % 2 == 0 else None)
                if fill:
                    shd = OxmlElement('w:shd')
                    shd.set(qn('w:val'), 'clear')
                    shd.set(qn('w:color'), 'auto')
                    shd.set(qn('w:fill'), fill)
                    tcPr.append(shd)
                va = OxmlElement('w:vAlign')
                va.set(qn('w:val'), 'center')
                tcPr.append(va)
                p = cell.paragraphs[0]
                add_marked(p, str(txt), size=size, bold=(i == 0 and header) or (i in bold_rows))
                a = {'l': 'left', 'r': 'left', 'c': 'center'}[align[j]]
                pformat(p, a, after=0, line=14)
                if align[j] == 'r':
                    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        sp = self.doc.add_paragraph()
        pformat(sp, 'left', after=4, line=0.8)
        return t

    # ---------------------------------------------------------------- equations
    def equation(self, omml):
        p = self.doc.add_paragraph()
        pformat(p, 'center', before=2, after=6, line=None)
        xml = ('<m:oMathPara %s><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr><m:oMath>%s</m:oMath>'
               '</m:oMathPara>' % (nsdecls('m', 'w'), omml))
        p._p.append(parse_xml(xml))
        return p

    def save(self, path):
        zoom = self.doc.settings.element.find(qn('w:zoom'))
        if zoom is not None and zoom.get(qn('w:percent')) is None:
            zoom.set(qn('w:percent'), '100')
        self.doc.core_properties.title = 'SDC Midterm02 Visual SLAM Report'
        self.doc.core_properties.author = '王祈淳'
        self.doc.save(str(path))


# ---------------------------------------------------------------- OMML helpers
def _esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def t(s, plain=False, bold=False):
    """Math run; plain=True for words/function names (upright)."""
    sty = '<m:sty m:val="%s"/>' % ('bi' if bold else 'p') if (plain or bold) else ''
    rpr = '<m:rPr>%s</m:rPr>' % sty if sty else ''
    return ('<m:r>%s<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">'
            '%s</m:t></m:r>' % (rpr, _esc(s)))


def W(s):
    """Upright text (function names, words)."""
    return t(s, plain=True)


def B(s):
    """Bold italic (vectors / matrices), as in the Midterm01 report."""
    return t(s, bold=True)


def sub(base, s):
    return '<m:sSub><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>' % (base, s)


def sup(base, s):
    return '<m:sSup><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>' % (base, s)


def subsup(base, s, p):
    return '<m:sSubSup><m:e>%s</m:e><m:sub>%s</m:sub><m:sup>%s</m:sup></m:sSubSup>' % (base, s, p)


def frac(n, d):
    return '<m:f><m:num>%s</m:num><m:den>%s</m:den></m:f>' % (n, d)


def sqrt(x):
    return '<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>%s</m:e></m:rad>' % x


def delim(x, beg='(', end=')'):
    return ('<m:d><m:dPr><m:begChr m:val="%s"/><m:endChr m:val="%s"/></m:dPr><m:e>%s</m:e></m:d>'
            % (_esc(beg), _esc(end), x))


def nary(chr_, lo, hi, body):
    hide_hi = '' if hi else '<m:supHide m:val="1"/>'
    return ('<m:nary><m:naryPr><m:chr m:val="%s"/><m:limLoc m:val="undOvr"/>%s</m:naryPr><m:sub>%s</m:sub>'
            '<m:sup>%s</m:sup><m:e>%s</m:e></m:nary>' % (chr_, hide_hi, lo, hi or '', body))


def lim_low(base, lo):
    return '<m:limLow><m:e>%s</m:e><m:lim>%s</m:lim></m:limLow>' % (base, lo)


def acc(x, ch='~'):
    return '<m:acc><m:accPr><m:chr m:val="%s"/></m:accPr><m:e>%s</m:e></m:acc>' % (_esc(ch), x)


def mat(rows):
    body = ''.join('<m:mr>%s</m:mr>' % ''.join('<m:e>%s</m:e>' % c for c in r) for r in rows)
    return '<m:m>%s</m:m>' % body


def sp():
    """Separator between two equations on one line (comma + two em spaces in one run, so it is not dropped)."""
    return t(',\u2003\u2003', plain=True)
