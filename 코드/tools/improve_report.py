"""Old choice against new choice; called by improve.py report. Lines are chosen with one half of the real training lines and
scored with the other half, so a choice is not rewarded for matching the very lines it was chosen with."""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import json
import numpy as np
from PIL import Image, ImageDraw
import judge as J
import paths
from improve import O, SEEDS, style_of
EMPTY, TOL = .25, 1.20  # as in write_line.py; importing that would load the model

WORD, LETTER = 5., 0.  # real lines: word 8.6 and up (32 of 32), letter above 0 in 29 of 32; v8d lines without a word: 0.7 and below
KINDS = ('phys', 'hw8', 'hold')


class Space:
    """Window features of real lines, whitened; distance of a set of windows to them."""
    def __init__(self, lines, w):
        T = np.concatenate([J.windows(z, w) for z in lines])
        self.w, self.mu = w, T.mean(0)
        _, sv, vt = np.linalg.svd(T - self.mu, full_matrices=False)
        d, n = min(48, len(sv)), len(T) ** .5
        self.P = vt[:d].T / (sv[:d] / n + .1 * sv[0] / n)
        rng = np.random.default_rng(0)
        Z = (T - self.mu) @ self.P
        self.Z = Z[rng.permutation(len(Z))[:2000]]
        q = self.Z[:500]
        self.g = np.median(((q[:, None] - q[None]) ** 2).sum(-1))

    def __call__(self, lines):
        X = np.concatenate([(J.windows(z, self.w) - self.mu) @ self.P for z in lines])
        rng = np.random.default_rng(0)
        return 1000 * J.mmd(X[rng.permutation(len(X))[:2000]], self.Z, self.g)


def ok(d):
    return d['done'] and d['empty'] >= EMPTY and d['word'][0] > WORD and d['letter'][0] > LETTER


def old_choice(c):
    """write_line.choose, on the five candidates it would have had."""
    c = {k: d for k, d in c.items() if k.endswith(f'_{SEEDS[0]}')}
    done = {k: d for k, d in c.items() if d['done']} or c
    limit = min(EMPTY, .8 * max(d['empty'] for d in done.values()))
    c = {k: d for k, d in done.items() if d['empty'] >= limit}
    best = min(d['text'] for d in c.values()) * TOL
    return min((k for k in c if c[k]['text'] <= best), key=lambda k: c[k]['style'])


def new_choice(c, feat, space):
    good = {k: d for k, d in c.items() if ok(d)}
    if not good:  # nothing passes: the least bad one, and say so
        return max(c, key=lambda k: min(c[k]['word'][0], c[k]['letter'][0])), False
    top = max(d['read'] for d in good.values()) - .05
    return min((k for k in good if good[k]['read'] >= top), key=lambda k: space([feat[k + '_fix']])), True


def load(model):
    data, feat = {}, {}
    for kind in KINDS:
        data |= json.loads((O / model / f'{kind}.json').read_text(encoding='utf8'))
        z = np.load(O / model / f'{kind}.npz')
        feat |= {k: z[k] for k in z.files}
    return data, feat


def report(models):
    real = np.load(J.O / 'real/feat.npz')
    sets, picks = J_sets(), {}
    for kind in KINDS:
        train = [k for k in real.files if k.startswith('trainphys_' if kind == 'phys' else 'trainlab_')]
        choose = Space([real[k] for k in train[::2]], 8)
        judge8, judge24 = (Space([real[k] for k in train[1::2]], w) for w in (8, 24))
        show = lambda name, z, f, note='': print(f'{name:22s} like {judge8(z):5.1f} {judge24(z):5.1f}   stroke/ink/slant/width/pieces/grey '
                                                + ' '.join(f'{v:.2f}' for v in np.mean(f, 0)) + '  ' + note)
        print(f'\n== {kind}')
        keys = [k for k in real.files if k.startswith(kind + '_')]
        show('real', [real[k] for k in keys], [real['F_' + k] for k in keys])
        for m in models:
            data, feat = load(m)
            old, new, none = [], [], 0
            for n in range(len(sets[kind][0])):
                c = {k: d for k, d in data.items() if k.startswith(f'{kind}_{n:02d}_')}
                old.append(old_choice(c))
                k, passed = new_choice(c, feat, choose)
                new.append(k)
                none += not passed
            picks[m, kind] = old, new
            flagged = sum(not ok(d) for k, d in data.items() if k.startswith(kind + '_'))
            total = sum(k.startswith(kind + '_') for k in data)
            miss = lambda ks: f'read {100 * np.mean([data[k]["read"] for k in ks]):.1f}% flagged {[int(k.split("_")[1]) + 1 for k in ks if not ok(data[k])]}'
            show(f'{m} old', [feat[k] for k in old], [feat['F_' + k] for k in old], miss(old))
            show(f'{m} old + fix', [feat[k + '_fix'] for k in old], [feat['F_' + k + '_fix'] for k in old])
            show(f'{m} new', [feat[k + '_fix'] for k in new], [feat['F_' + k + '_fix'] for k in new],
                 miss(new) + f'  (candidates flagged {flagged}/{total}, no good one for {none} lines)')
    sheet(models, sets, picks)


def J_sets():
    """Texts and image paths without loading the model."""
    import random
    root = J.root
    read = lambda p: [json.loads(t) for t in (root / p / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]
    rows, order = read(paths.train()), list(range(196))
    random.Random(7).shuffle(order)
    hold = [rows[i] for i in sorted(order[:20]) if rows[i]['source'] == 'lab']
    return {k: ([r['text'] for r in rs], [root / p / r['file_name'] for r in rs])
            for k, rs, p in (('hold', hold, paths.train()), ('hw8', read(paths.HW8), paths.HW8), ('phys', read(paths.PHYS), paths.PHYS))}


def sheet(models, sets, picks):
    from fonts import font
    from style_metrics import normal
    F, H = font(16), 54
    for kind in KINDS:
        texts, paths = sets[kind]
        rows = [('real', None)] + [(f'{m} {w}', (m, i)) for m in models for i, w in enumerate(('old', 'new'))]
        h = 26 + H * len(rows)
        C = Image.new('L', (1290, h * len(texts)), 255)
        g = ImageDraw.Draw(C)
        for n, t in enumerate(texts):
            g.line((0, h * n, 1290, h * n), fill=120)
            g.text((5, h * n + 3), f'{n + 1}  {t}', fill=0, font=F)
            for j, (name, src) in enumerate(rows):
                y = h * n + 26 + H * j
                p = paths[n] if src is None else O / src[0] / (picks[src[0], kind][src[1]][n] + ('_fix' if src[1] else '') + '.png')
                x = Image.fromarray(normal(Image.open(p)))
                z = min(48 / x.height, 1170 / x.width)
                C.paste(x.resize((int(x.width * z), int(x.height * z)), Image.LANCZOS), (110, y))
                g.text((5, y + 12), name, fill=0, font=F)
        C.save(O / f'compare_{kind}.png')
