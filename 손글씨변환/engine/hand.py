"""The user's handwriting: phrase bank, choice among candidates, review sheets and drawing."""
import json, math, re, shutil, tempfile, time, zlib
from pathlib import Path
import base, remote
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pen
import report as R
import report_page as P
from write_doc import clean
import text as X

GLYPH = P.glyph


def ring(x, y, r):
    t = np.linspace(-1.8, 4.7, 24) + P.rng.uniform(-.3, .3)
    return np.c_[x + r * np.cos(t), y + r * 1.05 * np.sin(t)], .9


def glyph(c):
    if c == '→':                                                 # the user draws arrows by hand
        return P.Box(w=24.)
    if c == '°':
        return P.Box([ring(1.8, -9.2, 1.5)], 3.6)
    if c == '%':
        return P.Box([ring(2.2, -7.6, 1.8), (np.array([[8.6, -9.8], [5, -4.6], [1.6, .3]]), 1.), ring(8.2, -1.8, 1.8)], 10.2)
    if c not in P.T and c not in P.WRITTEN and not X.have(c):    # the model cannot write Greek letters: room for the user
        return P.Box(w=9.)
    return GLYPH(c)


P.glyph = glyph
KEEP = 4            # candidates kept per phrase


class Bank:
    """저장고/MODEL_STYLE: bank.json {phrase: [candidate, best first]} and the pictures. Written once, used in every document."""
    def __init__(s, style, model=None):
        s.model, s.style = model or remote.conf()['모델'], style
        s.dir = base.BANK / f'{s.model}_{style}'
        s.dir.mkdir(parents=True, exist_ok=True)
        s.file = s.dir / 'bank.json'
        s.data = json.loads(s.file.read_text(encoding='utf8')) if s.file.exists() else {}
        s.used = {}

    def save(s):
        tmp = s.file.with_suffix('.tmp')
        tmp.write_text(json.dumps(s.data, ensure_ascii=False, indent=0), encoding='utf8')
        tmp.replace(s.file)

    def picture(s, t, n=0):
        return Image.open(s.dir / s.data[t][n]['file'])

    def __contains__(s, t):
        return bool(s.data.get(t))

    def get(s, phrases, local=False, again=False):
        """Has the missing phrases written. again: more candidates for all of them."""
        phrases = list(dict.fromkeys(phrases))
        todo = phrases if again else [t for t in phrases if t not in s]
        print(f'{len(phrases)}구절 가운데 {len(phrases) - len(todo)}개는 저장고에 있습니다.', flush=True)
        if not todo:
            return
        remote.guard(todo)
        seed = 42 + 10 * max((s.data[t][0].get('round', 0) + 1 for t in todo if t in s), default=0)
        job = dict(model=s.model, style=s.style, phrases=todo, seed=seed)
        out = Path(tempfile.mkdtemp(prefix='new_', dir=s.dir))
        (remote.on_pc if local else remote.on_server)(job, out)
        s.take(out, (seed - 42) // 10)
        lost = [t for t in todo if t not in s]
        if lost:
            raise RuntimeError(f'글씨가 만들어지지 않은 구절: {lost}')
        shutil.rmtree(out)

    def take(s, folder, turn=0):
        """Ranks new candidates together with the kept ones, by the rule of report.choose."""
        from improve_report import Space
        import judge as J
        real = np.load(J.O / 'real/feat.npz')
        space = Space([real[k] for k in real.files if k.startswith('trainphys_' if s.style == 'phys' else 'trainlab_')], 8)
        data, feat, new = {}, {}, {}
        for f in folder.glob('[0-9]*.json'):
            data |= json.loads(f.read_text(encoding='utf8'))
            z = np.load(f.with_suffix('.npz'))
            feat |= {k: z[k] for k in z.files}
        for k, d in data.items():
            c = d.get('clear', [])
            new.setdefault(d['phrase'], []).append(dict(
                key=f'{turn}_{k}', src=k, good=d['good'], read=d.get('read', 0.), round=turn,
                legible=float(np.mean([min(v, 3) - 2 * max(0, .5 - v) for _, v in c])) if c else 0.,
                weak=''.join(d['phrase'][i] for i, v in c if v < .5), wrong=d.get('wrong', ''), low=min(d['word'][0], d['letter'][0]),
                near=float(space([feat[k]])) if k in feat and len(feat[k]) >= 12 else 0.))
        lock = s.dir / 'lock'                                    # two documents may be written at the same time
        for _ in range(600):
            try:
                lock.mkdir()
                break
            except FileExistsError:
                time.sleep(.1)
        else:
            raise RuntimeError(f'저장고가 잠겨 있습니다. 다른 작업이 없으면 {lock} 폴더를 지우세요.')
        try:
            s.data = json.loads(s.file.read_text(encoding='utf8')) if s.file.exists() else {}
            s.merge(new, folder)
            s.save()
        finally:
            lock.rmdir()

    def merge(s, new, folder):
        for t, c in new.items():
            old = s.data.get(t, [])
            c = [dict(x, file=None) for x in c] + old
            ok = [x for x in c if x['good']]
            if ok:
                top = max(x['read'] for x in ok) - .05
                a = [x for x in ok if x['read'] >= top]
                best = max(x['legible'] for x in a) - .15
                first = sorted((x for x in a if x['legible'] >= best), key=lambda x: x['near'])
                rest = sorted((x for x in ok if x not in first), key=lambda x: (-(x['read'] >= top), -x['legible']))
                c = first + rest
            else:
                c = sorted(c, key=lambda x: -x['low'])
            c = sorted(c, key=lambda x: not x.get('eye'))[:KEEP]
            for x in c:
                if x['file'] is None:
                    name = f"{zlib.crc32(t.encode()):08x}_{x['key']}.png"
                    shutil.copyfile(folder / f"{x.pop('src')}.png", s.dir / name)
                    x['file'] = name
            for x in old:
                if x not in c:
                    (s.dir / x['file']).unlink(missing_ok=True)
            s.data[t] = c

    def pick(s, t, n):
        c = s.data[t]
        c.insert(0, c.pop(n))
        for x in c:
            x.pop('eye', None)
        c[0]['eye'] = True
        s.save()

    def sheet(s, phrases, folder):
        """확인표_N.png: the asked text, the chosen writing (a) and the next best (b, c, d)."""
        font, bold = (ImageFont.truetype(f'C:/Windows/Fonts/{f}.ttf', 15) for f in ('malgun', 'malgunbd'))
        for f in folder.glob('확인표_*.png'):
            f.unlink()
        for page, a in enumerate(range(0, len(phrases), 16)):
            part = phrases[a:a + 16]
            im = Image.new('RGB', (1560, 82 * len(part)), 'white')
            d = ImageDraw.Draw(im)
            for n, t in enumerate(part):
                y, c = 82 * n, s.data[t]
                x = c[0]
                note = ('검사 통과 못 함  ' if not x['good'] else '') + (f"비슷한 글자: {x['wrong']}  " if x['wrong'] else '') + (f"흐릿함: {x['weak']}" if x['weak'] else '')
                d.line((0, y, 1560, y), fill=(200, 200, 200))
                d.text((6, y + 3), f'{a + n + 1}  {t}', font=bold, fill=(0, 50, 170))
                d.text((620, y + 3), note if not x.get('eye') else '눈으로 고름', font=font, fill=(200, 40, 0))
                for j in range(min(3, len(c))):
                    p = clean(s.picture(t, j))
                    k = min(46 / p.height, 480 / p.width)
                    im.paste(p.resize((max(1, int(p.width * k)), max(1, int(p.height * k))), Image.LANCZOS), (30 + 515 * j, y + 28))
                    d.text((8 + 515 * j, y + 40), 'abc'[j], font=font, fill=(120, 120, 120))
            im.save(folder / f'확인표_{page + 1}.png')
        return (len(phrases) + 15) // 16


class Hand(P.Doc):
    """Draws mixed text on any page: phrases from the bank, {...} from the user's strokes."""
    def __init__(s, bank, scale=1.):
        import types
        s.c, s.bank, s.page, s.missing = types.SimpleNamespace(SCALE=scale), bank, None, []
        s.pick = {t: (bank.dir / c[0]['file'], c[0]['good'], c[0]) for t, c in bank.data.items() if c}
        P.WRITTEN.clear()
        P.WRITTEN.update({t: clean(bank.picture(t)) for t in bank.data if len(t) == 1 and t.isascii() and bank.data[t]})
        P.rng.seed(7)

    def line(s, page, text, x, centre, scale=1.):
        rng, start, x0 = P.rng, centre, x
        s.page = page
        slope, bend, phase = max(-.004, min(.012, rng.gauss(.003, .004))), rng.uniform(.3, 1.), rng.uniform(0, 6)
        for p in R.pieces(text):
            at = start + slope * (x - x0) + bend * (math.sin((x - x0) / 95 + phase) - math.sin(phase))
            if p is None:
                x += .5 * R.UNIT * scale * rng.uniform(.9, 1.5)
            elif p[0]:
                b = P.row(p[1])
                s.ink(P.Box().add(b, 0, 0, scale), x + 1.5, at + 4.6 * scale)
                x += b.w * scale + 3
            else:
                x = s.say(p[1], x, at, scale, slope)
        return x


def needed(texts, equations=()):
    """Phrases for the model from marked texts, and single symbols without strokes."""
    t = [p[1] for l in texts for p in R.pieces(l) if p and not p[0]]
    signs = set().union(*[X.symbols(f) for l in texts for f in X.formulas(l)], *[X.symbols(e) for e in equations])
    return list(dict.fromkeys(t + sorted(signs)))
