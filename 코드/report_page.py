"""Page layout of report.py: strokes, formulas, figures and model pictures on A4 pages."""
import json, math, pickle, random, sys
from pathlib import Path
import numpy as np
import pymupdf
from PIL import Image, ImageDraw
import paths
import pen
import report as R
from write_doc import clean, loosen

root = Path(__file__).resolve().parent
W_, H_ = 595, 842
CAP = 10.2      # height of a digit in pt
LINE = .62      # width of the pen in pt (real report .61-.72)
# bottom and top above the baseline in digit heights
low = {c: (0, .62) for c in 'mvrsnaeπσε'} | {'g': (-.55, .72), 'q': (-.5, .78), 'ρ': (-.42, .68), 'η': (-.4, .62), 'f': (-.3, .95), 'k': (0, 1.05), 'd': (0, 1.05), 'b': (0, 1.05),
       '(': (-.25, 1.12), ')': (-.25, 1.12), '/': (-.2, 1.1), '×': (.1, .58), '(a)': (-.15, .85), 'Q': (-.05, 1.08), "'": (.8, 1.15),
       'μ': (-.45, .66), 'φ': (-.42, .9), 'ω': (0, .62), 'α': (0, .62), 'τ': (0, .68), 'β': (-.4, .95), '∫': (-.5, 1.45), '±': (.02, .85)}
flat = {'=': (.36, .72), '-': (.36, .55), '~': (.36, .85), '+': (.36, .62)}
CIRC = '①②③④⑤⑥⑦⑧⑨⑩'


def table():
    """The user's own strokes for each symbol; new ones come from the tablet notes and are kept in glyphs2.pkl."""
    T = pickle.load(open(paths.GLYPHS / 'glyphs.pkl', 'rb'))
    T['b'], T['F'] = T['b'][:1], [T['F'][0][:3], T['F'][1][:3]]
    T['k'], T['7'], T['1'] = T['k'][:1], T['7'][:1], T['1'][1:]     # the others read as A, 1 and 7 at page size
    upright = lambda k, slant, wide: [np.c_[(np.asarray(q, float)[:, 0] + slant * np.asarray(q, float)[:, 1]) * wide, np.asarray(q, float)[:, 1]] for q in k]
    T['7'], T['k'] = [upright(k, .3, 1.45) for k in T['7']], [upright(k, .38, 1.2) for k in T['k']]
    T['η'] += [T['η2'][0], T['η2'][5]]
    return T | pickle.load(open(paths.GLYPHS / 'glyphs2.pkl', 'rb'))


T = table()
rng, nrng, last = random.Random(7), np.random.default_rng(7), {}


def smooth(q):
    return q if len(q) < 4 else np.vstack([q[:1], (q[:-2] + 2 * q[1:-1] + q[2:]) / 4, q[-1:]])


class Box:
    """Strokes around a baseline at y = 0 (y grows downwards)."""
    def __init__(s, strokes=(), w=0.):
        s.k, s.w = list(strokes), w
        s.pics = []                                              # [(picture, x, top, width, height)] for symbols without strokes

    def add(s, o, x=0., y=0., z=1.):
        s.k += [(q * z + [x, y], lw * (.7 + .3 * z)) for q, lw in o.k]
        s.pics += [(im, a * z + x, b * z + y, w * z, h * z) for im, a, b, w, h in o.pics]
        return s

    @property
    def top(s): return min([q[:, 1].min() for q, _ in s.k] + [p[2] for p in s.pics], default=0)

    @property
    def bottom(s): return max([q[:, 1].max() for q, _ in s.k] + [p[2] + p[4] for p in s.pics], default=0)


WRITTEN = {}    # symbol -> picture by the model, for symbols without strokes (손글씨변환)


def glyph(c):
    if c not in T and c in WRITTEN:
        im = WRITTEN[c]
        b, t = low.get(c, (-.35, .62) if c in 'pyμj' else (0, .62) if c in 'acionuwxzαωτκ' else (0, 1))
        h = (t - b) * CAP * rng.uniform(.95, 1.05)
        w = min(im.width * h / im.height, 1.5 * CAP)
        o = Box(w=w)
        o.pics = [(im, 0, -t * CAP, w, h)]
        return o
    if c in ".,·:'":
        dot = lambda x, y: (np.array([[x, y], [x + .5, y + .35]]), 1.3)
        return Box({'.': [dot(.4, -.6)], '·': [dot(1, -3.6)], ':': [dot(.6, -1.2), dot(.8, -5)], "'": [(np.array([[1.6, -11.4], [1.2, -10], [.6, -8.6]]), 1.)],
                    ',': [(np.array([[.9, -.9], [.8, .4], [.1, 1.6]]), 1.)]}[c], {'·': 3.4}.get(c, 2.2))
    if c == '≈':
        a, b = glyph('~'), glyph('~')
        return Box(w=a.w).add(a, 0, -1.6).add(b, 0, 1.6)
    if c in CIRC:
        return circled(CIRC.index(c) + 1)
    n = rng.choice([i for i in range(len(T[c])) if len(T[c]) == 1 or i != last.get(c)])
    last[c] = n
    p = np.concatenate(T[c][n]); lo, hi = p.min(0), p.max(0)
    if c in flat:
        mid, w = flat[c]
        z = w * CAP / (hi[0] - lo[0])
        off = [-lo[0], -(lo[1] + hi[1]) / 2 - mid * CAP / z]
    else:
        b, t = low.get(c, (0, 1))
        z = (t - b) * CAP / (hi[1] - lo[1]) * rng.uniform(.95, 1.05)
        off = [-lo[0], -hi[1] - b * CAP / z]
    return Box([((smooth(q) + off) * z, 1.) for q in T[c][n]], (hi[0] - lo[0]) * z)


def ring(own, wide=0.):
    """A circle as the hand draws it: never the same size, oval, slant, start and end. own: its random numbers."""
    u, q = own.uniform, np.linspace(0, 1, 48)
    t = u(-2.2, -1.2) - (2 * np.pi + u(-.25, .55)) * q           # counterclockwise; the end overlaps or stays a little open
    r = 1 + .045 * np.sin(2 * t + u(0, 6)) + .025 * np.sin(3 * t + u(0, 6)) + u(-.09, .11) * q
    x, y, a = (u(5.7, 6.9) + wide) * r * np.cos(t), u(6., 7.3) * r * np.sin(t), u(-.45, -.05)
    return np.c_[x * np.cos(a) - y * np.sin(a) + 6.8 + u(-.5, .5), x * np.sin(a) + y * np.cos(a) - 3.8 + u(-.5, .5)]


def circled(n):
    d, own = row(str(n), gap=.6), random.Random(f'{rng.random()} {rng.random()}')
    z = .78 if n < 10 else .66
    return Box([(ring(own, .8 * (n > 9)), 1.)], 14.4).add(d, 6.8 - d.w * z / 2, -.1, z)


def row(*parts, gap=1.1):
    """Strings and boxes side by side. _x = subscript, ^12 = superscript."""
    out, x = Box(), 0.
    for p in parts:
        if isinstance(p, Box):
            out.add(p, x); x += p.w + gap; continue
        i, prev = 0, ''
        while i < len(p):
            c = p[i]
            if c in '_^':
                j = i + 1
                if p[j:j + 1] == '<' and '>' in p[j:]:              # _<ab>, ^<-n>
                    e = p.index('>', j)
                    s = row(p[j + 1:e], gap=.8)
                    out.add(s, x - .4, 3.2 if c == '_' else -6.6, .62); x += s.w * .62 + 1.2
                    i, prev = e + 1, 's'; continue
                if c == '_': j += 1
                else:
                    while j < len(p) and p[j] in '-0123456789': j += 1
                s = row(p[i + 1:j], gap=.8)
                x += 2.8 if c == '^' and prev == '0' else -.3
                out.add(s, x, 3. if c == '_' else -5.8, .64); x += s.w * .64 + gap
                i, prev = j, 's'; continue
            if c == ' ':
                x += 4; i += 1; continue
            g = glyph(c)
            wide = 3.2 if c in '=≈' else 2. if c in '+×' or c == '-' and prev else 0
            unit = 3. if c in 'kmVCKPF' and (prev.isdigit() or prev == 's') and not p[i - 1] == ')' else 0
            x += wide + unit
            out.add(g, x, rng.uniform(-.4, .4)); x += g.w + gap + wide + (2.4 if c == ',' else 1.8 if c == '/' else 0)
            prev = c; i += 1
    out.w = max(0, x - gap)
    return out


def wob(a, b, amp=.45, lw=1.):
    a, b = np.array(a, float), np.array(b, float)
    L = math.dist(a, b); n = max(4, int(L / 5))
    t = np.linspace(0, 1, n)[:, None]
    normal = np.array([-(b - a)[1], (b - a)[0]]) / max(L, 1e-6)
    p1, p2 = rng.uniform(0, 6), rng.uniform(0, 6)
    d = amp * (np.sin(t * L / 38 + p1) + .5 * np.sin(t * L / 13 + p2))
    return a + (b - a) * t + normal * (d - d[0]), lw


def bar(own, w):
    """The line of a fraction as in the user's ballpoint report: one pull of the pen, a little slanted and bent, ends never alike.
    Not after Samsung Notes, whose tool straightens lines. own: its random numbers."""
    u = own.uniform
    x0, x1 = u(-2.4, 1.4), w + u(-1.4, 3.)
    L = x1 - x0
    rise = np.clip(L * np.tan(np.radians(u(-2.5, 7.) if L < 28 else u(-4., 2.5))), -3., 3.)      # short ones mostly go up
    q, bow, peak = np.linspace(0, 1, max(8, int(L / 3))), min(.025 * L, .9) * u(-1, 1), u(.35, .65)
    bend = 1 - np.where(q < peak, (q - peak) / peak, (q - peak) / (1 - peak)) ** 2
    return np.c_[x0 + L * q, -3.6 + u(-.35, .35) - rise * (q - .5) + bow * (bend - .5)]


def frac(a, b, z=.88):
    a, b = (row(v) if isinstance(v, str) else v for v in (a, b))
    w = max(a.w, b.w) * z + 5
    out = Box([(bar(random.Random(repr([rng.random() for _ in range(3)])), w), 1.)], w)
    out.add(a, (w - a.w * z) / 2, -6.4 - a.bottom * z, z)
    return out.add(b, (w - b.w * z) / 2, -.9 - b.top * z, z)


EQ = {
    'eq1': lambda: row('E=', frac('σ', 'ε_0'), '=', frac('Q', 'ε_0A'), ',    V=Ed', gap=2),
    'eq2': lambda: row('C=', frac('Q', 'V'), '=', frac('ε_0A', 'd'), gap=2),
    'eq3': lambda: row('F=Q', frac('E', '2'), '=', frac('ε_0AV^2', '2d^2'), gap=2),
    'eq4': lambda: row('C=', frac('2Fd', 'V^2'), '=', frac('2mgd', 'V^2'), gap=2),
    'eq5': lambda: row(frac('1', 'C'), '=', frac('1', 'C_1'), '+', frac('1', 'C_2'), Box(w=46), 'C=', frac('K_1K_2', 'K_1+K_2'), frac('ε_0A', "d'"), gap=2),
}


# ---------------------------------------------------------------- pages
class Doc:
    def __init__(s, folder, model):
        s.c, s.folder = R.load(folder), Path(folder)
        s.doc, s.page, s.y = pymupdf.open(), None, 0.
        s.pick = R.choose(folder, model, R.phrases(s.c))
        s.missing = []

    def need(s, h):
        if s.page is None or s.y + h > H_ - 36:
            s.page, s.y = s.doc.new_page(width=W_, height=H_), 40.

    def picture(s, cover, x, y):
        s.page.insert_image(pymupdf.Rect(x, y, x + cover.shape[1] / pen.PX, y + cover.shape[0] / pen.PX), stream=pen.png(cover, nrng, rng.gauss(0, .035)))

    def ink(s, box, x, base):
        """Strokes with uneven pressure that lift at the ends."""
        for im, a, b, w, h in box.pics:
            s.picture(pen.from_picture(im, w, h), x + a, base + b)
        if not box.k:
            return
        k = 3 * pen.PX
        p = np.concatenate([q for q, _ in box.k]); lo, hi = p.min(0) - 2, p.max(0) + 2
        w, h = (int(np.ceil(v * pen.PX)) * 3 for v in hi - lo)
        im = Image.new('L', (w, h), 0); d = ImageDraw.Draw(im)
        for q, lw in box.k:
            q = (q - lo) * k
            step = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
            if step[-1] < 1: q, step = np.vstack([q[0], q[0] + [2, 1]]), np.array([0., 2.])
            keep = np.r_[True, np.diff(step) > 0]; q, step = q[keep], step[keep]
            t = np.linspace(0, step[-1], max(2, int(step[-1] / 2)))
            xy = np.c_[np.interp(t, step, q[:, 0]), np.interp(t, step, q[:, 1])]
            press = 1 + .12 * np.sin(t / (k * rng.uniform(5, 9)) + rng.uniform(0, 6)) + .06 * np.sin(t / (k * 2.1) + rng.uniform(0, 6))
            lift = np.clip(.7 + t / (1.6 * k), 0, 1) * np.clip(.5 + (t[-1] - t) / (2.6 * k), 0, 1)
            r = lw * LINE / 2 * k * press * (lift if step[-1] > 3 * k else 1)
            for (a, b), v in zip(xy, r): d.ellipse((a - v, b - v, a + v, b + v), fill=255)
        s.picture(np.asarray(im.resize((w // 3, h // 3), Image.BOX), np.float32) / 255, x + lo[0], base + lo[1])

    def say(s, text, x, centre, scale=None, slope=0.):
        """One model phrase with its ink centre at `centre`; returns the right end."""
        scale = scale or s.c.SCALE
        w = R.units(text) * R.UNIT * scale * rng.uniform(.98, 1.03)
        if text not in s.pick:
            s.missing.append(text)
            s.page.insert_text((x, centre + 3), '#' * max(1, len(text) // 2), fontsize=8, color=(1, 0, 0))
            return x + w
        im = loosen(clean(Image.open(s.pick[text][0])), rng)
        if len(text) < 4:                                      # short words: keep their own proportions
            w = min(w, im.width * 19 * scale / im.height)
        slope += rng.gauss(0, .005)
        big = Image.new('L', (im.width, im.height + int(abs(slope) * im.width) + 2), 255)
        big.paste(im, (0, int(max(0, -slope) * im.width)))
        im = big.transform(big.size, Image.AFFINE, (1, 0, 0, -slope, 1, 0), Image.BICUBIC, fillcolor=255)
        k = min(w / im.width, 21 * scale / im.height)
        a = 255 - np.asarray(im, np.float32)
        mass = float((a.sum(1) * np.arange(len(a))).sum() / a.sum())
        y0 = centre + slope * im.width * k / 2 - mass * k + rng.uniform(-.7, .7)
        s.picture(pen.from_picture(im, im.width * k, im.height * k), x, y0)
        return x + im.width * k

    def paragraph(s, ind, mark, text):
        c = s.c
        for n, line in enumerate(R.wrap(text, c.WIDTH - ind, c.U)):
            s.need(c.PITCH)
            start = at = s.y + c.PITCH / 2
            slope, bend, phase = max(-.004, min(.012, rng.gauss(.004, .004))), rng.uniform(.3, 1.1), rng.uniform(0, 6)
            if n == 0 and mark:
                if mark == '·': s.ink(Box([(np.array([[0, 0], [.5, .4]]), 1.7)]), c.LEFT + 12, at)
                else: s.ink(glyph(mark), c.LEFT + ind - 21 + rng.uniform(-1, 1), at + 3.8)
            x = x0 = c.LEFT + ind + rng.uniform(-1.5, 2.5)
            for p in R.pieces(line):
                at = start + slope * (x - x0) + bend * (math.sin((x - x0) / 95 + phase) - math.sin(phase))
                if p is None: x += .5 * c.U * rng.uniform(.9, 1.7)
                elif p[0]:
                    b = row(p[1]); s.ink(b, x + 1.5, at + 4.6); x += b.w + 3
                else: x = s.say(p[1], x, at, slope=slope)
            if x > W_ - 14: print('long line', round(x), line)
            s.y += c.PITCH + rng.uniform(-1.3, 1.3)

    def rewrite(s, part, x, centre, zoom=1., wild=1.):
        """A cut-out of the user's own page written anew: other size, height, slant and slightly bent strokes. Returns the right end.
        wild: how much it may differ from the original."""
        from scipy import ndimage
        im = part.resize((part.width * 3, part.height * 3), Image.BICUBIC)
        a = np.pad(255 - np.asarray(im, np.float32), 24)
        h, w = a.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        slant, tilt = wild * rng.uniform(-.10, .10), wild * rng.uniform(-.035, .035)
        dy = 2.6 * pen.field(a.shape, 55, nrng) + tilt * (xx - w / 2)
        dx = 2.6 * pen.field(a.shape, 55, nrng) + slant * (yy - h / 2)
        a = ndimage.map_coordinates(a, [yy + dy, xx + dx], order=1)
        lab, n = ndimage.label(a > 60)
        size = np.r_[0, ndimage.sum(a > 60, lab, range(1, n + 1))]
        a = a * ~((size < 90) & (size > 0))[lab]                     # specks of the photo
        r, c = np.where(a > 100)
        a = a[r.min():r.max() + 1, c.min():c.max() + 1]
        k = W_ / 1440 / 3 * zoom
        kx, ky = k * (1 + wild * rng.uniform(-.06, .08)), k * (1 + wild * rng.uniform(-.07, .08))
        pic = Image.fromarray((255 - a.clip(0, 255)).astype(np.uint8))
        s.picture(pen.from_picture(pic, pic.width * kx, pic.height * ky, 0.), x, centre - pic.height * ky / 2)
        return x + pic.width * kx

    def top(s):
        """Title, number and name, written anew each time from the user's own writing (user decision of 2026-12-28); done on this PC only."""
        s.need(60)
        from paper import flatten
        page = Image.open(paths.GLYPHS / '종이.jpeg').convert('L')
        k = W_ / 1440
        cut = lambda x0, x1, y0, y1: flatten(page.crop((x0 - 3, y0, x1 + 3, y1)))
        x, rise = 178 + rng.uniform(-6, 6), rng.uniform(-.012, .012)
        # pieces of the title: left, right, usual centre height (px of the photo), space before in pt
        for x0, x1, mid, gap in ((435, 457, 53, 0), (499, 533, 54, 17), (537, 565, 54, 1), (580, 664, 58, 11), (678, 704, 57, 9),
                                 (718, 767, 63, 12), (775, 812, 65, 3), (0, 0, 65, 16), (1018, 1032, 62, 14)):
            x += gap * rng.uniform(.75, 1.3)
            y = s.y + 13 + (mid - 59) * k * .4 + rise * (x - 300) + rng.uniform(-2.2, 2.2)
            if x1:
                x = s.rewrite(cut(x0, x1, 22, 92), x, y)
            else:                                                # 예비레포트 from the word page the user likes best
                x = s.rewrite(Image.open(paths.WORDS / f'word_{rng.choice((13, 38, 39)):03d}.png').convert('L'), x, y, .47)
        x = 462 + rng.uniform(-4, 5)
        for d in paths.private('학번'):
            g = glyph(d)
            z = .86 * rng.uniform(.95, 1.05)
            s.ink(Box().add(g, 0, 0, z), x, s.y + 13 + rng.uniform(-1.2, 1.2))
            x += g.w * z + rng.uniform(1.2, 2.) + (1.2 if d == '1' else 0)      # a 1 must not touch its neighbour
        x = 474 + rng.uniform(-4, 6)
        for x0, x1 in ((1146, 1178), (1192, 1217), (1226, 1256)):
            x = s.rewrite(cut(x0, x1, 75, 130), x, s.y + 32 + rng.uniform(-1.8, 1.8)) + rng.uniform(3.5, 7.5)
        s.say('(축전기와 전기용량)', 215 + rng.uniform(-8, 8), s.y + 42, 1.02)
        s.y += 72

    def equation(s, name, number):
        b = EQ[name]()
        h = b.bottom - b.top + 9
        s.need(h)
        x, base = (W_ - b.w) / 2 - 20 + rng.uniform(-22, 14), s.y + 3 - b.top
        s.ink(b, x, base)
        s.ink(row(number), x + b.w + 30, base)
        s.y += h

    def figure(s):
        s.need(152)
        t, line = s.y + 8, lambda a, b, lw=1.25, amp=.6: s.ink(Box([wob(a, b, amp, lw)]), 0, 0)
        label = lambda v, x, y: s.ink(row(v), x, y)
        # (a) plates, balance; arrows E, F, d are left for the user
        line((112, t), (226, t + 1)); line((112, t + 62), (228, t + 61))
        label('+Q', 84, t + 5); label('-Q', 84, t + 67); label('E', 118, t + 36); label('F', 182, t + 34)
        label('d,', 250, t + 36); s.say('전압 V', 264, t + 32, .9)
        line((170, t + 62), (170, t + 74), 1.)
        for a, b in (((102, t + 74), (238, t + 73)), ((238, t + 73), (237, t + 101)), ((237, t + 101), (103, t + 102)), ((103, t + 102), (102, t + 73))): line(a, b, 1.)
        s.say('전자저울', 144, t + 88, .9)
        # (b) dielectric in the lower half
        line((352, t), (470, t - 1)); line((352, t + 72), (471, t + 73), 1.5)
        for a, b in (((353, t + 36), (470, t + 35)), ((470, t + 35), (469, t + 72)), ((353, t + 72), (353, t + 36))): line(a, b, 1.)
        for i in range(9): line((357 + 13 * i, t + 70), (363 + 13 * i, t + 60), .8, .1)
        e = s.say('공기', 385, t + 18, .9); label('C_1', e + 4, t + 22)
        e = s.say('유전체', 378, t + 49, .9); label('C_2', e + 4, t + 53)
        label("d'=3mm", 497, t + 22); label("d'=3mm", 497, t + 58)
        cy = t + 124
        label('(a)' if 0 else '(', 134, cy + 4); s.ink(glyph('a'), 138, cy + 4); s.ink(glyph(')'), 146, cy + 4); s.say('힘 측정', 158, cy, .95)
        label('(b)', 364, cy + 4); s.say('유전체 삽입', 388, cy, .95)
        s.y += 148


def build(folder, model):
    d = Doc(folder, model)
    c = d.c
    for kind, ind, mark, text in c.B:
        if kind == 'top': d.top()
        elif kind == 'head':
            d.need(c.PITCH * 2.6)
            d.y += 5
            d.ink(Box().add(row(mark), 0, 0, 1.15), c.LEFT - 6, d.y + c.PITCH / 2 + 5)
            d.say(text, c.LEFT + 16, d.y + c.PITCH / 2, 1.06)
            d.y += c.PITCH + 2
        elif kind == 'figure': d.figure()
        elif kind == 'eq': d.equation(text, mark)
        else: d.paragraph(ind, mark, text)
    out = d.folder / f'{c.NAME}_{model}.pdf'
    d.doc.save(out, garbage=4, deflate=True)
    for n, p in enumerate(d.doc, 1): p.get_pixmap(dpi=140).save(d.folder / f'page_{model}_{n}.png')
    bad = [(t, v[2]['wrong']) for t, v in d.pick.items() if not v[1]]
    print(out.name, len(d.doc), 'pages,', out.stat().st_size >> 10, 'KB; not written', len(d.missing), '; no candidate passed for', bad)
