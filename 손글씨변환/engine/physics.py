"""물리: the whole manuscript in handwriting on new A4 pages. 초안.txt is the text that will be written."""
import collections, importlib.util, re, shutil, zlib
from pathlib import Path
import base
import numpy as np
import pymupdf
import hand as H
import read
import report as R
import report_page as P
import text as X

SCALE, PITCH, LEFT, WIDTH = .95, 25.5, 34., 514.
OWN = re.compile(r'일반\s*물리학\s*및\s*실험\s*\(2\)\s*(\S+)')       # the title that exists in the user's own writing
GUIDE = """// 이 파일에 적힌 대로 손글씨가 됩니다. 원본과 다른 곳을 고치고 저장하세요. '//'로 시작하는 줄은 쓰지 않습니다.
// # 1. 제목   · 항목   ① 항목   그 밖의 줄은 문단   = 수식    (번호)   [그림 높이]와 [표 높이]는 그만큼 비워 둡니다.
// {...} 안은 숫자와 수식입니다. 아래첨자 _x _<ab>, 위첨자 ^2 ^<-3>, 분수 [위//아래](수식 줄에서만), 근호 √<x>
// ¦ 는 줄 끝에서 낱말이 잘렸는지 알 수 없는 곳입니다. 붙이거나 띄운 뒤 ¦ 를 지우세요.
"""


def start(src, folder):
    (head, lines), source, left = read.read(src, folder)
    number = lambda l: re.match(r'((?:\d{1,2}\.|·)\s+|[①-⑳]\s*)(.*)', l)
    lines = [number(l)[1] + X.mark(number(l)[2]) if number(l) else l if l.startswith(('= ', '[그림', '[표')) else l[:2] + X.plain(l[2:]) if l.startswith('# ') else X.mark(l) for l in lines]
    top = [f"제목: {X.plain(head['title'])}", f"부제: {X.plain(head['sub'])}"]
    top += ['학번과 이름: ' + ('넣기' if re.search(r'\d{8,}', ' '.join(head['other'])) else '빼기')]
    (folder / '초안.txt').write_text(GUIDE + '\n'.join(top) + '\n---\n' + '\n'.join(lines) + '\n', encoding='utf8')
    (folder / '원본글.txt').write_text(source, encoding='utf8')
    (folder / '뺀글.txt').write_text(left + ''.join(X.plain(v) for v in head['other']), encoding='utf8')
    if src.suffix.lower() == '.pdf':
        for n, p in enumerate(pymupdf.open(src), 1):
            p.get_pixmap(dpi=110).save(folder / f'원본_{n}.png')


def parse(folder):
    """header, [(kind, indent, mark, text)]"""
    head, body = (folder / '초안.txt').read_text(encoding='utf-8-sig').split('\n---', 1)
    keep = lambda t: [l.rstrip() for l in t.splitlines() if l.strip() and not l.startswith('//')]
    head, B = dict(re.split(r':\s*', l, maxsplit=1) for l in keep(head)), []
    for l in keep(body.lstrip('-')):
        m = re.match(r'#\s*(\d+\s*\.)\s*(.+)', l)
        if m:
            B.append(('head', 0, m[1].replace(' ', ''), m[2]))
        elif l.startswith('= '):
            m = re.fullmatch(r'= *(.+?)(?:\s{2,}(\(\d+\)))?', l)
            B.append(('eq', 0, m[2] or '', m[1]))
        elif re.match(r'\[(그림|표) \d+\]', l):
            B.append(('blank', 0, l[1:].split()[0], int(re.search(r'\d+', l)[0])))
        elif re.match(r'\d{1,2}\.\s', l):
            m = re.match(r'(\d+\.)\s+(.+)', l)
            B.append(('p', 24, m[1], X.mark(m[2])))
        elif l[0] in P.CIRC + '·':
            B.append(('p', 24, l[0], X.mark(l[1:].strip())))
        elif l.startswith('#'):
            B.append(('head', 0, '', l[1:].strip()))
        else:
            B.append(('p', 12, '', X.mark(l)))
    return head, B


def last_word(head):
    m = OWN.search(head.get('제목', ''))
    return m and m[1]


def phrases(head, B):
    u, texts = R.UNIT * SCALE, []
    word = last_word(head)
    if word is None and head.get('제목'):
        texts.append(X.mark(head['제목']))
    elif word and word != '예비레포트':
        texts.append(word)
    if head.get('부제'):
        texts.append(head['부제'])
    for kind, ind, _, t in B:
        if kind == 'head':
            texts.append(X.mark(t))
        elif kind == 'p':
            texts += R.wrap(t, WIDTH - ind, u)
    return H.needed(texts, [t for k, _, _, t in B if k == 'eq'])


def check(folder):
    """[problem that stops the work], [thing to look at]"""
    stop, look = [], []
    head, B = parse(folder)
    raw = '\n'.join(l for l in (folder / '초안.txt').read_text(encoding='utf-8-sig').splitlines() if not l.startswith('//'))
    for l in raw.splitlines():
        if '¦' in l:
            stop.append('붙일지 띄울지 정해 주세요: ' + ', '.join(re.findall(r'\S*¦\S*', l)))
        if l.count('{') != l.count('}'):
            stop.append('중괄호가 맞지 않습니다: ' + l)
    for k, _, n, t in B:
        if k == 'eq':
            try:
                X.equation(t) if not X.unknown(t) else None
                look.append(f'수식 {n}: {t}')
                if '→' in t:
                    look.append('화살표 자리는 비워 둡니다. 직접 그려 주세요.')
            except ValueError as e:
                stop.append(str(e))
        if k == 'blank':
            look.append(f'{n}: 높이 {t}pt를 비워 둡니다.')
    # every character of the source has to be in the draft (outside figures)
    letters = lambda t: collections.Counter(c for c in X.small(X.plain(t)) if re.match(r"[\w가-힣=+×≈√%°]", c) and c != '_')
    a = letters((folder / '원본글.txt').read_text(encoding='utf8')) - letters((folder / '뺀글.txt').read_text(encoding='utf8'))
    b = letters(re.sub(r'\[(그림|표) \d+\].*|학번과 이름:.*|제목:|부제:|(?m:^= )|[{}]', '', raw))
    lost, new = a - b, b - a
    if lost: look.append('원본에는 있는데 초안에 없는 글자: ' + ' '.join(f'{c}×{n}' for c, n in lost.items()))
    if new: look.append('원본에 없는데 초안에 있는 글자: ' + ' '.join(f'{c}×{n}' for c, n in new.items()))
    left = (folder / '뺀글.txt').read_text(encoding='utf8')
    if left: look.append('그림, 표, 머리말에 있어서 옮기지 않은 글자: ' + left)
    look += signs([t for k, _, _, t in B if k == 'eq'] + [f for k, _, _, t in B if k in ('p', 'head') for f in X.formulas(X.mark(t))])
    look += common(phrases(head, B) + figure_phrases(folder))
    return stop, look


def figures(folder):
    f = folder / '그림.py'
    if not f.exists():
        return None
    spec = importlib.util.spec_from_file_location('figures', f)
    own = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(own)
    return own


def figure_phrases(folder):
    return list(getattr(figures(folder), 'PHRASES', []))


def signs(formulas):
    no = sorted({c for f in formulas for c in X.unknown(f) if not (c.isascii() and c.isalpha())})
    return ['내 획이 없고 모델도 못 쓰는 기호라 자리를 비워 둡니다. 직접 써 주세요: ' + ' '.join(no)] if no else []


def common(phrases):
    """Hints for both kinds of work."""
    look = []
    odd = sorted({c for t in phrases for c in t if not (X.have(c) or '가' <= c <= '힣' or c.isascii() or c in X.SUB or c in X.SUP)})
    one = [t for t in phrases if len(t) == 1 and not '가' <= t <= '힣']
    if odd: look.append('손글씨에 없는 기호라 확인이 필요합니다: ' + ' '.join(odd))
    if one: look.append('내 획이 없어 모델이 한 글자씩 쓰는 기호: ' + ' '.join(one))
    hard = [t for t in phrases if re.search('[격험축]', t)]
    if hard: look.append(f'잘 흐려지는 글자(격 험 축)가 든 구절 {len(hard)}개: ' + ' | '.join(hard[:12]))
    return look


CALM = .25      # how much the title and the name change from one document to the next


class Report(H.Hand):
    def __init__(s, bank):
        super().__init__(bank, SCALE)
        s.c.U, s.c.PITCH, s.c.LEFT, s.c.WIDTH = R.UNIT * SCALE, PITCH, LEFT, WIDTH
        s.doc, s.y = pymupdf.open(), 0.

    def heading(s, head):
        s.need(60)
        rng, word = P.rng, last_word(head)
        if word:
            s.own_title(word)
        elif head.get('제목'):
            t = X.mark(head['제목'])
            s.line(s.page, t, (P.W_ - R.room(t) * R.UNIT * 1.1) / 2, s.y + 13, 1.1)
        if '넣기' in head.get('학번과 이름', ''):
            s.own_name()
        if head.get('부제'):
            t = head['부제']
            s.say(t, (P.W_ - R.units(t) * R.UNIT) / 2 - 8 + rng.uniform(-8, 8), s.y + 42, 1.02)
        s.y += 72

    def own_title(s, word):
        """As report_page.Doc.top: pieces of the user's own title. Only slightly different every time (the user's wish)."""
        rng, k, cut = P.rng, P.W_ / 1440, s.cutter()
        x, rise = 178 + rng.uniform(-4, 4), rng.uniform(-.004, .004)
        for x0, x1, mid, gap in ((435, 457, 53, 0), (499, 533, 54, 17), (537, 565, 54, 1), (580, 664, 58, 11), (678, 704, 57, 9),
                                 (718, 767, 63, 12), (775, 812, 65, 3), (0, 0, 65, 16), (1018, 1032, 62, 14)):
            x += gap * rng.uniform(.93, 1.08)
            y = s.y + 13 + (mid - 59) * k * .15 + rise * (x - 300) + rng.uniform(-.45, .45)
            if x1:
                x = s.rewrite(cut(x0, x1, 22, 92), x, y, 1., CALM)
            elif word == '예비레포트':
                x = s.rewrite(P.Image.open(base.paths.WORDS / f'word_{rng.choice((13, 38, 39)):03d}.png').convert('L'), x, y, .47, CALM)
            else:
                x = s.say(word, x, y, 1.05)

    def cutter(s):
        from paper import flatten
        page = P.Image.open(base.paths.GLYPHS / '종이.jpeg').convert('L')
        return lambda x0, x1, y0, y1: flatten(page.crop((x0 - 3, y0, x1 + 3, y1)))

    def own_name(s):
        rng, cut = P.rng, s.cutter()
        x = 462 + rng.uniform(-3, 3)
        for d in H.remote.conf()['학번']:
            g, z = P.glyph(d), .86 * rng.uniform(.98, 1.02)
            s.ink(P.Box().add(g, 0, 0, z), x, s.y + 13 + rng.uniform(-.35, .35))
            x += g.w * z + rng.uniform(1.45, 1.75) + (1.2 if d == '1' else 0)
        x = 474 + rng.uniform(-3, 3)
        for x0, x1 in ((1146, 1178), (1192, 1217), (1226, 1256)):
            x = s.rewrite(cut(x0, x1, 75, 130), x, s.y + 32 + rng.uniform(-.4, .4), 1., CALM) + rng.uniform(4.8, 6.2)

    def paragraph(s, ind, mark, text):
        if re.match(r'\d', mark):
            s.need(PITCH)
            b = P.row(mark)
            s.ink(b, LEFT + ind - 6 - b.w + P.rng.uniform(-1, 1), s.y + PITCH / 2 + 4.6)
            mark = ''
        super().paragraph(ind, mark, text)

    def formula(s, t, number):
        b = X.equation(t)
        z = min(1, 470 / (b.w + 40))
        if z < 1:
            b = P.Box(w=b.w * z).add(b, 0, 0, z)
        h = b.bottom - b.top + 9
        s.need(h)
        x, y = (P.W_ - b.w) / 2 - 20 + P.rng.uniform(-22, 14) * z, s.y + 3 - b.top
        s.ink(b, max(20, x), y)
        if number:
            s.ink(P.row(number), min(x + b.w + 30, 545), y)
        s.y += h


def write(folder, bank, name):
    head, B = parse(folder)
    d = Report(bank)
    seed = zlib.crc32(name.encode())                             # every document moves a little differently
    P.rng.seed(seed)
    P.nrng = np.random.default_rng(seed)
    own = figures(folder)                                        # figures drawn by code: PHRASES and draw(doc, number)
    d.heading(head)
    n = 0
    for kind, ind, sign, t in B:
        if kind == 'head':
            d.need(PITCH * 2.6)
            d.y += 5
            if sign: d.ink(P.Box().add(P.row(sign), 0, 0, 1.15), LEFT - 6, d.y + PITCH / 2 + 5)
            d.line(d.page, X.mark(t), LEFT + 16, d.y + PITCH / 2, 1.06)
            d.y += PITCH + 2
        elif kind == 'eq':
            d.formula(t, sign)
        elif kind == 'blank':
            n += 1
            d.need(min(t, 700))
            y = d.y
            if own: own.draw(d, n)
            d.y = max(d.y, y + t)
        else:
            d.paragraph(ind, sign, t)
    out = base.DONE / f'{name}_손글씨.pdf'
    d.doc.save(out, garbage=4, deflate=True)
    return out, d.missing
