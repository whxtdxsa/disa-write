"""New handwriting -> numbered lines. Photo, scan or PDF: ink found on the page. Samsung Notes (.sdocx): the pen strokes themselves."""
import base
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
import sdocx
from fonts import font
from paper import flatten

WIDE = 2200                                                      # px; every page is brought to this width


def pages(path, turn=0):
    """-> [(picture of the page, strokes or None), ...]"""
    if path.suffix.lower() == '.sdocx':
        for _, data in sdocx.pages(path):
            s, _ = sdocx.strokes(data)
            if s:
                x1, y1 = max(t[1][2] for t in s) + 10, max(t[1][3] for t in s) + 10
                yield sdocx.draw(s, (0, 0, x1, y1), 1, 1.6, 0), s
        return
    if path.suffix.lower() == '.pdf':
        import pymupdf
        for p in pymupdf.open(path):
            z = WIDE / p.rect.width
            x = p.get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace='gray')
            yield Image.frombytes('L', (x.width, x.height), x.samples), None
        return
    im = ImageOps.exif_transpose(Image.open(path)).convert('L')
    if turn:
        im = im.rotate(-turn, expand=True)                       # clockwise
    yield im.resize((WIDE, round(im.height * WIDE / im.width)), Image.LANCZOS), None


def rows(im):
    """Lines on a page: [x0, centre y at x0, x1, centre y at x1, height]. im has a white background."""
    lab, n = ndimage.label(np.asarray(im) < 150, np.ones((3, 3)))
    B = [(s[1].start, s[0].start, s[1].stop, s[0].stop) for s in ndimage.find_objects(lab)]
    big = [b for b in B if b[3] - b[1] >= 10 or b[2] - b[0] >= 10]
    if not big:
        return []
    h = float(np.median([max(b[3] - b[1], b[2] - b[0]) for b in big if b[2] - b[0] < WIDE / 8 and b[3] - b[1] < WIDE / 8] or [30]))
    C = [b for b in big if b[2] - b[0] < 9 * h and b[3] - b[1] < 3.5 * h]              # no rules, frames, drawings
    m = np.zeros(lab.shape, bool)
    for x0, y0, x1, y1 in C:
        c, r = (y0 + y1) / 2, max(2, (y1 - y0) * .2)
        m[int(max(0, c - r)):int(c + r) + 1, x0:int(x1 + 1.8 * h)] = True
    group, _ = ndimage.label(m)
    G = {}
    for b in C:
        G.setdefault(group[int((b[1] + b[3]) / 2), b[0]], []).append(b)
    L = [g for g in map(np.array, G.values()) if len(g)]
    done = False
    while not done:                                              # pieces of one line: overlapping, or beside each other with a wide gap
        done, L = True, sorted(L, key=lambda g: g[:, 0].min())
        fits = [fit(g, h) for g in L]
        for i, a in enumerate(fits):
            for j in range(i + 1, len(L)):
                b = fits[j]
                gap, tall = b[0] - a[2], max(a[4], b[4], h)
                at = a[3] if gap > 0 else a[1] + (a[3] - a[1]) * (b[0] - a[0]) / max(1, a[2] - a[0])
                if gap < 3 * h and abs(b[1] - at) < (.55 if gap < 0 else .35) * tall and max(a[4], b[4]) < 4 * h:
                    L[i] = np.vstack([L[i], L.pop(j)])
                    done = False
                    break
            if not done:
                break
    out = [f for f in fits if f[2] - f[0] >= 2.5 * h and f[4] > .5 * h]
    return sorted(out, key=lambda r: (r[1] + r[3], r[0]))


def fit(g, h):
    """Straight line through the strokes of one line of writing."""
    g = np.asarray(g, float)
    x0, x1 = g[:, 0].min(), g[:, 2].max()
    x, y, w = (g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2, (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    k = np.polyfit(x, y, 1, w=np.sqrt(w)) if x1 - x0 > 8 * h and len(g) > 3 else (0, np.average(y, weights=w))
    k = k if abs(k[0]) < .15 else (0, np.average(y, weights=w))
    off = np.abs(np.r_[g[:, 1] - np.polyval(k, x), g[:, 3] - np.polyval(k, x)])
    return [int(x0), int(np.polyval(k, x0)), int(x1), int(np.polyval(k, x1)), int(2 * np.percentile(off, 90) + 8)]


def cut(im, line):
    """The line, straightened; only strokes centred on it are kept."""
    x0, y0, x1, y1, h = line
    a, x0, x1 = np.asarray(im), max(0, int(x0) - 6), min(im.width - 1, int(x1) + 6)
    H, w = int(h * 1.5), x1 - x0
    out = np.full((H, w), 255, np.uint8)
    for k in range(w):
        top = round(y0 + (y1 - y0) * k / w - H / 2)
        col = a[max(0, top):max(0, top + H), x0 + k]
        out[max(0, -top):max(0, -top) + len(col), k] = col
    ink, n = ndimage.label(out < 170, np.ones((3, 3)))
    if not n:
        return None
    keep = np.zeros(n + 1, bool)
    for i, s in enumerate(ndimage.find_objects(ink), 1):
        size = max(s[0].stop - s[0].start, s[1].stop - s[1].start)
        keep[i] = abs((s[0].start + s[0].stop - H) / 2) <= .5 * h and size >= 4 and s[1].stop - s[1].start < .6 * w + 2 * h
    m = ndimage.binary_dilation(keep[ink], iterations=2)
    out = np.where(m, out, 255).astype(np.uint8)
    r, c = np.where(out < 170)
    return Image.fromarray(out[max(0, r.min() - 6):r.max() + 7, max(0, c.min() - 6):c.max() + 7]) if len(r) else None


def start(files, folder, turn=0):
    folder.mkdir(parents=True)
    L, info, n = [], [], 0
    for f in files:
        for im, strokes in pages(f, turn):
            n += 1
            (im if strokes else flatten(im)).save(folder / f'쪽_{n}.png')
            info.append(dict(쪽=n, 파일=f.name, 태블릿=bool(strokes)))
            if strokes:
                import pickle
                found = sdocx.lines(strokes)
                pickle.dump(found, open(folder / f'획_{n}.pkl', 'wb'))
                L += [dict(쪽=n, 줄=[round(v) for v in (b[0], (b[1] + b[3]) / 2, b[2], (b[1] + b[3]) / 2, b[3] - b[1])], 획=k, 글='') for k, (b, _) in enumerate(found)]
            else:
                L += [dict(쪽=n, 줄=r, 글='') for r in rows(Image.open(folder / f'쪽_{n}.png'))]
    for i, r in enumerate(L, 1):
        r['번호'] = i
    save(folder, dict(쪽들=info, 줄들=[dict(번호=r.pop('번호'), **r) for r in L]))
    return refresh(folder)


def save(folder, d):
    body = ',\n'.join('  ' + json.dumps(r, ensure_ascii=False) for r in d['줄들'])
    head = json.dumps(d['쪽들'], ensure_ascii=False)
    (folder / '줄.json').write_text(f'{{"쪽들": {head},\n "줄들": [\n{body}\n ]}}\n', encoding='utf8')


load = lambda folder: json.loads((folder / '줄.json').read_text(encoding='utf8'))


def refresh(folder):
    """Line pictures, numbered pages and check sheets after 줄.json was written or edited."""
    d = load(folder)
    out = folder / '줄'
    out.mkdir(exist_ok=True)
    for p in [*out.glob('*.png'), *folder.glob('번호_*.png'), *folder.glob('확인표_*.png')]:
        p.unlink()
    import pickle
    page = {}
    for info in d['쪽들']:
        n = info['쪽']
        page[n] = Image.open(folder / f'쪽_{n}.png').convert('L'), pickle.load(open(folder / f'획_{n}.pkl', 'rb')) if info['태블릿'] else None
        C = page[n][0].convert('RGB')
        z = max(1, 1600 / C.width)
        C = C.resize((round(C.width * z), round(C.height * z)), Image.LANCZOS)
        g = ImageDraw.Draw(C)
        for r in d['줄들']:
            if r['쪽'] == n:
                x0, y0, x1, y1, h = (v * z for v in r['줄'])
                g.line([(x0, y0 - h / 2), (x1, y1 - h / 2), (x1, y1 + h / 2), (x0, y0 + h / 2), (x0, y0 - h / 2)], fill='red', width=2)
                g.text((max(0, x0 - 34), y0 - 12), str(r['번호']), fill='blue', font=font(24))
        C.thumbnail((1700, 2400))
        C.save(folder / f'번호_{n}.png')
    good = []
    for r in d['줄들']:
        im, strokes = page[r['쪽']]
        pic = sdocx.render(strokes[r['획']]) if strokes and '획' in r else cut(im, r['줄'])
        if pic is None:
            print(f"{r['번호']}번에는 글씨가 없습니다.")
            continue
        pic.save(out / f"{r['번호']:03d}.png")
        if r['글'] != '버림':
            good.append(r)
    for k in range(0, len(good), 14):
        part = good[k:k + 14]
        C = Image.new('RGB', (1500, 98 * len(part)), 'white')
        g = ImageDraw.Draw(C)
        for j, r in enumerate(part):
            g.text((6, 98 * j + 4), f"{r['번호']}. {r['글'] or '(아직 안 적음)'}", fill='blue', font=font(18))
            x = Image.open(out / f"{r['번호']:03d}.png")
            q = min(62 / x.height, 1480 / x.width)
            C.paste(x.resize((max(1, int(x.width * q)), max(1, int(x.height * q))), Image.LANCZOS), (6, 98 * j + 30))
        C.save(folder / f'확인표_{k // 14 + 1}.png')
    return len(d['줄들'])
