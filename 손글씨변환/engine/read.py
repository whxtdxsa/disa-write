"""Manuscript (PDF, docx, txt, md) -> draft lines. Formulas from their positions on the page; figures and tables become empty space."""
import re, zipfile
from pathlib import Path
from xml.etree import ElementTree
import pymupdf
import text as X

HEAD = re.compile(r'^(\d{1,2})\s*\.\s+(?=\S)')
ITEM = re.compile(r'^([①-⑳]|[·\-*]\s|\(\d{1,2}\)\s|\d{1,2}\.\s)')


class Char:
    def __init__(s, c, size, font, origin, box):
        s.c, s.size, s.math = c, size, 'Cambria' in font or 'Math' in font
        s.x, s.y, (s.x0, s.y0, s.x1, s.y1) = *origin, box

    mid = property(lambda s: (s.x0 + s.x1) / 2)


def chars(page):
    out = []
    for b in page.get_text('rawdict')['blocks']:
        for l in b.get('lines', []):
            for p in l['spans']:
                for c in p['chars']:
                    for v in X.plain(c['c']) or ' ':
                        out.append(Char(v, p['size'], p['font'], c['origin'], c['bbox']))
    return out


# ---------------------------------------------------------------- formulas
def linear(cs, bars):
    """Characters and fraction bars -> E=[σ//ε_0]"""
    cs = [c for c in cs if c.c != ' ']
    items, left, bars = [], list(cs), sorted(bars, key=lambda b: b[0] - b[2])
    while bars:
        x0, y, x1 = bars.pop(0)
        inside = [c for c in left if x0 - 1.5 <= c.mid <= x1 + 1.5]
        inner = [b for b in bars if b[0] >= x0 - 1 and b[2] <= x1 + 1]
        up, down = [c for c in inside if c.y < y + 1], [c for c in inside if c.y >= y + 1]
        bars = [b for b in bars if b not in inner]
        ub, db = [b for b in inner if b[1] < y], [b for b in inner if b[1] >= y]
        size = max((c.size for c in inside), default=10)
        if up and down:
            items.append((x0, x1, None, size, f'[{linear(up, ub)}//{linear(down, db)}]'))
        elif down:                                               # a line over something: the top of a root
            r = [c for c in left if c.c == '√' and c not in inside and abs(c.x1 - x0) < 5]
            items.append((r[0].x0 if r else x0, x1, None, size, f'√<{linear(down, db)}>'))
            left = [c for c in left if c not in r]
        else:
            continue
        left = [c for c in left if c not in inside]
    if left:
        size = max(c.size for c in left)
        ys = sorted(c.y for c in left if c.size > .9 * size)
        line = ys[len(ys) // 2]
        for c in left:
            dy = c.y - line
            kind = '' if c.size > .88 * size or abs(dy) < .8 else '_' if dy > 0 else '^'
            items.append((c.x0, c.x1, kind, c.size, c.c))
    items.sort(key=lambda i: i[0])
    out, n = '', 0
    while n < len(items):
        x0, x1, kind, size, t = items[n]
        if kind:
            run = [t]
            while n + 1 < len(items) and items[n + 1][2] == kind:
                n += 1
                run.append(items[n][4])
            t = ''.join(run)
            out += kind + (t if len(t) == 1 or kind == '^' and re.fullmatch(r'-?\d+', t) else f'<{t}>')
        else:
            if n and out[-1:] == ',' and x0 - items[n - 1][1] > 8:
                out += '    '
            out += t
        n += 1
    return out


def scripts(cs):
    """A line of body text; smaller raised or lowered characters become ^x and _x."""
    size = sorted(c.size for c in cs)[len(cs) // 2]
    line = sorted(c.y for c in cs if c.size > .9 * size)
    line, out, last = line[len(line) // 2], '', None
    for c in cs:
        kind = ''
        if c.c != ' ' and c.size < .9 * size and abs(c.y - line) > .8:
            kind = '_' if c.y > line else '^'
        if c.c == ' ':
            kind = last or ''
        if kind != (last or ''):
            out += '>' if last else ''
            out += kind + '<' if kind else ''
        out += c.c
        last = kind
    out += '>' if last else ''
    out = re.sub(r'([_^])<\s*(\S)\s*>', r'\1\2', out)
    return re.sub(r'\^<(-?\d+)\s*>', r'^\1', re.sub(r'([_^]<[^> ]+) +>', r'\1> ', out))


# ---------------------------------------------------------------- PDF
def pdf(path, folder):
    doc, lines, body, left_out = pymupdf.open(path), [], [], []
    every = [chars(p) for p in doc]
    flat = [c for cs in every for c in cs if c.c != ' ']
    if len(flat) < 30:
        raise SystemExit('글자가 들어 있지 않은 PDF입니다(스캔본). 원래 문서나 글이 든 PDF가 필요합니다.')
    normal = sorted(c.size for c in flat if not c.math)
    normal = max(set(round(v, 1) for v in normal), key=[round(v, 1) for v in normal].count)
    for p, (page, cs) in enumerate(zip(doc, every)):
        right = max(c.x1 for c in cs if c.c != ' ')
        W = page.rect.width
        bars, shapes = [], []
        for g in page.get_drawings():
            r = g['rect']
            if r.height < 1.6 and r.width < .6 * W:
                bars.append((r.x0, (r.y0 + r.y1) / 2, r.x1))
            if not (r.height < 1.6 and r.width >= .6 * W) and r.width < .98 * W:
                shapes.append(pymupdf.Rect(r.x0 - 1, r.y0 - 1, r.x1 + 1, r.y1 + 1))
        # bars of formulas have formula characters just above and below
        close = lambda b: [c for c in cs if c.math and b[0] - 6 <= c.mid <= b[2] + 6 and abs((c.y0 + c.y1) / 2 - b[1]) < 14]
        bars = [b for b in bars if close(b)]
        shapes = [r for r in shapes if not any(abs((r.y0 + r.y1) / 2 - b[1]) < 1 and r.x0 - 1 <= b[0] <= r.x1 for b in bars)]
        shapes += [pymupdf.Rect(i['bbox']) for i in page.get_image_info() if i['bbox'][3] - i['bbox'][1] > 20]
        # figures: neighbouring shapes taken together over the whole width of the page
        zones = []
        for r in sorted(shapes, key=lambda r: r.y0):
            if zones and r.y0 < zones[-1][1] + 14:
                zones[-1][1] = max(zones[-1][1], r.y1)
            else:
                zones.append([r.y0, r.y1])
        zones = [z for z in zones if z[1] - z[0] > 25]
        full = [c.y for c in cs if c.size >= normal - .6 and '가' <= c.c <= '힣']
        alone = [c for c in cs if c.size < normal - .6 and not c.math and not any(abs(c.y - y) < 6 for y in full)]
        for z in zones:
            for _ in range(3):                                   # labels and captions are smaller than the text
                for c in alone:
                    if c.y1 > z[0] - 8 and c.y0 < z[1] + 14:
                        z[0], z[1] = min(z[0], c.y0), max(z[1], c.y1)
            under = sorted((c for c in cs if c.c != ' ' and z[1] - 4 < c.y0 < z[1] + 24), key=lambda c: (round(c.y / 3), c.x))
            if re.match(r'\([a-z]\)', ''.join(c.c for c in under)):  # caption (a), (b)
                z[1] = max(c.y1 for c in under if abs(c.y - under[0].y) < 3)
        # rows of text by their baseline
        rest, found = [], []
        for c in cs:
            z = next((z for z in zones if z[0] - 1 <= (c.y0 + c.y1) / 2 <= z[1] + 1), None)
            if z is None:
                rest.append(c)
            elif c.c != ' ':
                left_out.append(c.c)
        for n, z in enumerate(zones):
            inside = [c for c in cs if z[0] <= c.y <= z[1] and c.c != ' ']
            table = sum(c.size > normal - .6 for c in inside) > .6 * max(1, len(inside)) and len(inside) > 8
            name = f"원본그림_{p + 1}_{n + 1}.png"
            page.get_pixmap(dpi=160, clip=(0, z[0] - 3, W, z[1] + 3)).save(folder / name)
            found.append((z[0], 'blank', f"[{'표' if table else '그림'} {round(z[1] - z[0] + 6)}] {name}"))
        math = sorted((c for c in rest if c.math and c.c != ' '), key=lambda c: c.y0)
        groups = []
        for c in math:
            if groups and c.y0 < groups[-1][1] - 1:
                groups[-1][1] = max(groups[-1][1], c.y1)
                groups[-1][2].append(c)
            else:
                groups.append([c.y0, c.y1, [c]])
        for y0, y1, g in groups:
            near = [c for c in rest if not c.math and c.c != ' ' and y0 < (c.y0 + c.y1) / 2 < y1]
            if sum('가' <= c.c <= '힣' for c in near) > 2:         # a formula font inside a sentence
                continue
            number = re.search(r'\(\d+\)$', ''.join(c.c for c in sorted(near, key=lambda c: c.x)))
            t = linear(g, [b for b in bars if y0 - 3 < b[1] < y1 + 3])
            found.append((y0, 'eq', '= ' + t + (f'    {number[0]}' if number else '')))
            gone = set(map(id, g)) | set(map(id, near))
            rest = [c for c in rest if id(c) not in gone and not (c.math and c.c == ' ' and y0 <= c.y <= y1)]
        rows = []
        for c in sorted((c for c in rest if c.size > .9 * normal), key=lambda c: c.y):
            if rows and c.y - rows[-1][0] < 3:
                rows[-1][1].append(c)
            else:
                rows.append([c.y, [c]])
        for c in (c for c in rest if c.size <= .9 * normal):
            r = min(rows, key=lambda r: abs(r[0] - c.y), default=None)
            if r and abs(r[0] - c.y) < 8:
                r[1].append(c)
            elif c.c != ' ':
                left_out.append(c.c)                             # page numbers, footnotes
        for y, r in rows:
            r.sort(key=lambda c: c.x)
            if not any(c.c != ' ' for c in r):
                continue
            ink = [c for c in r if c.c != ' ']
            found.append((y, 'text', (r, ink[0].x0, ink[-1].x1, max(c.size for c in ink), p, y, right, W)))
        lines += [(p, *f) for f in sorted(found, key=lambda f: f[0])]
    return assemble(lines, normal), ''.join(c.c for c in flat), ''.join(left_out)


def assemble(lines, normal):
    head, out, open_, words = dict(title='', sub='', other=[]), [], None, None
    texts = [scripts(f[3][0]).strip() for f in lines if f[2] == 'text']
    words = set(re.findall(r'[가-힣]+', ' '.join(t[t.find(' ') + 1:t.rfind(' ')] if t.count(' ') > 1 else '' for t in texts)))
    started = False
    for p, _, kind, v in lines:
        if kind != 'text':
            out.append(v)
            open_ = None
            started = True
            continue
        cs, x0, x1, size, page, y, right, W = v
        t = re.sub(r' +', ' ', scripts(cs)).strip()
        if HEAD.match(t) and (size > normal + .4 or len(t) < 30 and not re.search(r'다\.$', t) and not re.match(r'\d+\.\s', next((v for v in reversed(out) if v[:1] != '['), ''))):
            out.append('# ' + t)
            open_, started = None, True
            continue
        if not started:                                          # above the first heading: title, subtitle, number, name
            mid = abs((x0 + x1) / 2 - W / 2) < .12 * W
            if len(re.findall(r'\d', t)) >= 8 and '_' not in t:
                m = re.split(r'\s+(?=\S*\d{8,})', t, maxsplit=1)
                head['other'].append(m[-1]); t = m[0] if len(m) > 1 else ''
            if t:
                head['title' if not head['title'] else 'sub' if not head['sub'] and mid else 'other'] = \
                    t.strip(' -') if not head['title'] else t if not head['sub'] and mid else head['other'] + [t]
            continue
        if ITEM.match(t) or open_ is None or right - open_ > 2.2 * normal + 12 and out:
            out.append(re.sub(r'^[\-*]\s', '· ', t))
        else:                                                    # the paragraph goes on: was a word cut at the end of the line?
            a, b = re.search(r'[가-힣]*$', out[-1])[0], re.match(r'[가-힣]*', t)[0]
            cut = ' '
            if a and b:
                whole = a + b in words or any(w.startswith((a + b)[:len(a) + 1]) for w in words)
                apart = b in words or len(b) > 1 and any(w.startswith(b[:2]) for w in words)
                cut = '' if whole and not apart else ' ' if apart and not whole else '¦'
            elif re.search(r'[(\[/·]$', out[-1]) or re.match(r'[),.\]]', t):
                cut = ''
            out[-1] += cut + t
        open_ = x1
    return head, out


# ---------------------------------------------------------------- docx, txt, md
def docx(path, folder):
    w, m = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}', '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
    z = zipfile.ZipFile(path)
    if z.getinfo('word/document.xml').file_size > 50_000_000:
        raise SystemExit('문서가 너무 큽니다.')
    raw = z.read('word/document.xml')
    if b'<!DOCTYPE' in raw:
        raise SystemExit('열 수 없는 docx입니다.')

    def om(e):
        g = lambda n: ''.join(om(c) for x in e.findall(m + n) for c in x)
        s = lambda v: v if len(v) == 1 else f'<{v}>'
        k = e.tag.replace(m, '')
        if k == 't': return X.plain(e.text or '')
        if k == 'f': return f"[{g('num')}//{g('den')}]"
        if k == 'sSub': return g('e') + '_' + s(g('sub'))
        if k == 'sSup': return g('e') + '^' + s(g('sup'))
        if k == 'sSubSup': return g('e') + '_' + s(g('sub')) + '^' + s(g('sup'))
        if k == 'rad': return f"√<{g('e')}>"
        if k == 'd': return '(' + g('e') + ')'
        return ''.join(om(c) for c in e)

    def run(e):
        t = ''
        for c in e:
            if c.tag == m + 'oMath': t += '{' + om(c) + '}'
            elif c.tag == w + 't': t += c.text or ''
            elif c.tag == w + 'tab': t += ' '
            elif c.tag == w + 'r':
                v = c.find(f'{w}rPr/{w}vertAlign')
                s = run(c)
                t += ({'subscript': '_', 'superscript': '^'}.get(v.get(w + 'val'), '') + (s if len(s) == 1 else f'<{s}>')) if v is not None and s else s
            elif c.tag not in (w + 'pPr', w + 'rPr', m + 'oMathPara'): t += run(c)
        return t
    out, src = [], []
    for e in ElementTree.fromstring(raw).find(w + 'body'):
        if e.tag == w + 'tbl':
            out.append('[표 120]')
            continue
        if e.tag != w + 'p':
            continue
        para = e.find(f'.//{m}oMathPara')
        if para is not None:
            out.append('= ' + om(para).strip())
            src.append(om(para))
            continue
        t = run(e).strip()
        if any(True for _ in e.iter(w + 'drawing')):
            out.append('[그림 120]')
        if t:
            src.append(t)
            only = re.fullmatch(r'\{([^{}]*)\}\s*(\(\d+\))?', t)
            listed = e.find(f'{w}pPr/{w}numPr') is not None and not ITEM.match(t) and not HEAD.match(t)
            out.append('= ' + only[1] + (f'    {only[2]}' if only[2] else '') if only else ('· ' if listed else '') + t)
    return loose(out), ''.join(src), ''


def note(path, folder):
    raw = Path(path).read_text(encoding='utf-8-sig')
    t = [re.sub(r'\*\*(.+?)\*\*', r'\1', l.strip()) for l in raw.splitlines() if l.strip()]
    return loose([re.sub(r'^[\-*]\s', '· ', re.sub(r'^#+\s*', '', l)) if not l.startswith('= ') else l for l in t]), re.sub(r'(?m)^\s*(#+|[\-*]|=)\s|\*\*', '', raw), ''


def loose(lines):
    head, out = dict(title='', sub='', other=[]), []
    for t in lines:
        if HEAD.match(t) and len(t) < 30 and not t.endswith('다.'):
            out.append('# ' + t)
        elif not any(l.startswith('# ') for l in out) and not out and any(HEAD.match(v) for v in lines) and not t.startswith(('= ', '[')):
            if not head['title']: head['title'] = t.strip(' -')
            elif re.search(r'\d{8,}', t) or head['sub']: head['other'].append(t)
            else: head['sub'] = t
        else:
            out.append(t)
    return head, out


def read(path, folder):
    kind = {'.pdf': pdf, '.docx': docx, '.txt': note, '.md': note}.get(Path(path).suffix.lower())
    if not kind:
        raise SystemExit('PDF, docx, txt, md만 읽습니다. 한글(HWP) 파일은 PDF로 저장해 주세요.')
    return kind(path, folder)
