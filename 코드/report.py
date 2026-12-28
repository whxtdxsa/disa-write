"""Lay out a report in the user's handwriting on blank A4 pages.

Sentences are pictures written by the model; formulas, numbers and figures are the user's own tablet strokes.
A document is a folder with content.py (see runs/doc/실험2_예비보고서). Arrows are left blank: the user draws them.

  python report.py FOLDER phrases             -> phrases.json, the texts the model has to write
  python report.py FOLDER write MODEL K N [STAGE]    -> candidates (on the server; part K of N)
  python report.py FOLDER build MODEL         -> FOLDER/<name>.pdf and page_*.png
"""
import importlib.util, json, math, pickle, random, re, sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
sys.path.append(str(root / 'tools'))
units = lambda t: sum(.45 if c == ' ' else .3 if c in '.,·:;' else 1 if '가' <= c <= '힣' else .62 for c in t)
UNIT = 11.2             # pt per Hangul character in the real report


def load(folder):
    spec = importlib.util.spec_from_file_location('content', Path(folder) / 'content.py')
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    c.U = UNIT * c.SCALE
    return c


# ---------------------------------------------------------------- text
def chunks(line, limit=24):
    if len(line) <= limit or ' ' not in line:
        return [line]
    mid = min((i for i, c in enumerate(line) if c == ' '), key=lambda i: abs(i - len(line) / 2))
    return chunks(line[:mid], limit) + chunks(line[mid + 1:], limit)


def plain(t):
    return re.sub(r'\{([^}]*)\}', lambda m: re.sub(r'[_^<>]', '', m[1]), t)


def room(t):
    """Width of a line; symbols stand wider than letters in a sentence."""
    f = re.findall(r'\{([^}]*)\}', t)
    zeros = sum(re.sub(r'[_^](<[^>]*>|.)', '', p).count('0') for p in f)     # a full-size 0 is 1.21 wide, not .78; a small one is right
    return units(plain(t)) + sum(.4 + .25 * units(re.sub(r'[_^<>]', '', p)) for p in f) + .44 * zeros


def wrap(text, width, u):
    out, cur = [], ''
    for word in re.findall(r'(?:\{[^}]*\}|[^ {])+', text):      # no break inside {...}
        if cur and room(cur + ' ' + word) * u > width:
            out.append(cur)
            cur = word
        else:
            cur = (cur + ' ' + word).strip()
    return out + [cur]


def pieces(line):
    """[(is formula, text) or None for a space]"""
    out = []
    for p in re.split(r'(\{[^}]*\})', line):
        if not p.strip():
            if out and p:
                out.append(None)
            continue
        if p[0] == '{':
            out.append((True, p[1:-1]))
            continue
        if p[0] == ' ':
            out.append(None)
        for n, c in enumerate(chunks(p.strip())):
            if n:
                out.append(None)
            out.append((False, c))
        if p[-1] == ' ':
            out.append(None)
    return out


def phrases(c):
    t = list(c.LABELS)
    for kind, ind, _, text in c.B:
        if kind == 'head':
            t.append(text)
        if kind in ('p', 'title'):
            t += [p[1] for l in wrap(text, c.WIDTH - ind, c.U) for p in pieces(l) if p and not p[0]]
    return list(dict.fromkeys(t))


# ---------------------------------------------------------------- writing (server)
REFS, SEEDS = [1255, 1256, 1261, 1254, 1244], (42, 43)
WORD, LETTER, EMPTY = 5., 0., .25                               # as in improve_report.py


def write(folder, model, k, n, stage=0):
    """Stage 0: every phrase with every reference line. Stage 1: more seeds, only for phrases without a good candidate."""
    import torch
    import fastgen
    import improve as I
    import judge as J
    import study as s
    from safetensors.torch import load_file
    from style_metrics import emptiest, features
    from PIL import Image
    D = Path(folder) / 'cand' / model
    D.mkdir(parents=True, exist_ok=True)
    todo = list(enumerate(json.loads((Path(folder) / 'phrases.json').read_text(encoding='utf8'))))
    seeds = SEEDS[:1]
    redo = Path(folder) / 'redo.json'                            # phrases picked by eye for more candidates
    more = json.loads(redo.read_text(encoding='utf8')) if redo.exists() else []
    if stage:
        seeds = tuple(range(42 + 2 * stage, 45 + 2 * stage))
        known = {}
        for f in D.glob('*.json'):
            known |= json.loads(f.read_text(encoding='utf8'))
        todo = [(i, t) for i, t in todo if t in more or not any(good(d) for d in known.values() if d['phrase'] == t)]
    todo = todo[k::n]
    print(len(todo), 'phrases', flush=True)
    if not todo:
        return
    s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
    s.set_adapter(s.OUT / f'{model}.safetensors')
    s.STRENGTH, s.CFG = 1.0, 1.3
    data, feat = {}, {}
    todo.sort(key=lambda t: len(t[1]))                          # equal lengths together: no waiting for the longest
    for ref in REFS:
        for seed in seeds:
            torch.manual_seed(seed)
            with torch.no_grad():
                s.style_latent = s.latent(s.load(s.rows[ref - 1]))
            s.STYLE_TEXT = s.rows[ref - 1]['text']
            for a in range(0, len(todo), 16):
                part = todo[a:a + 16]
                for (i, t), (im, done) in zip(part, fastgen.generate([t for _, t in part])):
                    key = f'{i:03d}_{ref}_{seed}'
                    empty = emptiest(im)
                    im = I.fix(im, 'phys')
                    im.save(D / f'{key}.png')
                    data[key] = dict(phrase=t, done=done, empty=float(empty))
    print('made', flush=True)
    I.scorer()
    for key, d in data.items():
        t, im = d['phrase'], Image.open(D / f'{key}.png').convert('RGB')
        feat[key] = J.window_latent(im, False)
        feat['F_' + key] = features(im, t)
        d['word'], d['letter'] = I.missing(im, t)
        ch = J.swaps(t)
        worst = {}
        if ch:
            e = J.text_errors(im, [t] + [c for _, c in ch])
            for (i, _), v in zip(ch, e[1:]):
                worst[i] = min(worst.get(i, 1e9), float(v - e[0]))
        d['wrong'] = ''.join(t[i] for i, v in worst.items() if v <= 0)
        d['read'] = float(np.mean([v > 0 for v in worst.values()])) if worst else 1.
    tag = f'{stage}_{k}_{n}'
    (D / f'{tag}.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
    np.savez(D / f'{tag}.npz', **feat)
    print('ALLOK', flush=True)


SHORT = {'ㅓ': 'ㅣ', 'ㅏ': 'ㅣ', 'ㅕ': 'ㅓ', 'ㅑ': 'ㅏ', 'ㅜ': 'ㅡ', 'ㅗ': 'ㅡ', 'ㅛ': 'ㅗ', 'ㅠ': 'ㅜ', 'ㅝ': 'ㅜ'}   # the same letter without its short stroke
JUNG = 'ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ'


def weak(text):
    """[(position, text with that syllable read without its short stroke)]: 전 -> 진, 축 -> 측, 격 -> 걱, 충 -> 층, 절 -> 질"""
    out = []
    for i, c in enumerate(text):
        if '가' <= c <= '힣':
            n = ord(c) - 0xAC00
            v = SHORT.get(JUNG[n // 28 % 21])
            if v:
                out.append((i, text[:i] + chr(0xAC00 + n // 588 * 588 + JUNG.index(v) * 28 + n % 28) + text[i + 1:]))
    return out


def clear(folder, model, k, n):
    """How much better does each syllable with a short stroke fit than its look-alike? For all candidates that lack it."""
    import improve as I
    import judge as J
    import study as s
    from PIL import Image
    from safetensors.torch import load_file
    D, data, have = Path(folder) / 'cand' / model, {}, {}
    for f in D.glob('[0-9]*.json'):
        data |= json.loads(f.read_text(encoding='utf8'))
    for f in D.glob('clear_*.json'):
        have |= json.loads(f.read_text(encoding='utf8'))
    todo = sorted(set(data) - set(have))[k::n]
    s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
    I.scorer()
    out = {}
    for key in todo:
        t = data[key]['phrase']
        w = weak(t)
        e = J.text_errors(Image.open(D / f'{key}.png').convert('RGB'), [t] + [x for _, x in w]) if w else [0]
        out[key] = [[i, round(float(v - e[0]), 2)] for (i, _), v in zip(w, e[1:])]
    if out:
        (D / f'clear_{len(have)}_{k}.json').write_text(json.dumps(out), encoding='utf8')
    print('clear', len(out), flush=True)


def good(d):
    return d['done'] and d['empty'] >= EMPTY and d['word'][0] > WORD and d['letter'][0] > LETTER


def choose(folder, model, phrase_list):
    """{phrase: (file, passed, data)}: readable first, then closest to the real report's writing."""
    from improve_report import Space
    import judge as J
    D, data, feat = Path(folder) / 'cand' / model, {}, {}
    for f in D.glob('[0-9]*.json'):
        data |= json.loads(f.read_text(encoding='utf8'))
        z = np.load(f.with_suffix('.npz'))
        feat |= {k: z[k] for k in z.files}
    real = np.load(J.O / 'real/feat.npz')
    space = Space([real[k] for k in real.files if k.startswith('trainphys_')], 8)
    f = D / 'picks.json'                                         # chosen by eye: {phrase: candidate}
    eye = json.loads(f.read_text(encoding='utf8')) if f.exists() else {}
    sharp = {}
    for f in D.glob('clear_*.json'):
        sharp |= json.loads(f.read_text(encoding='utf8'))
    # each syllable counts up to 3 (real lines reach 0-2); syllables that look like another one count most
    legible = lambda k: float(np.mean([min(v, 3) - 2 * max(0, .5 - v) for _, v in sharp[k]])) if sharp.get(k) else 0.
    out = {}
    for t in phrase_list:
        c = {k: d for k, d in data.items() if d['phrase'] == t}
        if not c:
            continue
        ok = {k: d for k, d in c.items() if good(d)}
        if ok:
            top = max(d['read'] for d in ok.values()) - .05
            near = lambda k: space([feat[k]]) if len(feat[k]) >= 12 else 0.
            c = [k for k in ok if ok[k]['read'] >= top]
            best = max(map(legible, c)) - .15
            k = min((k for k in c if legible(k) >= best), key=near)
        else:
            k = max(c, key=lambda k: min(c[k]['word'][0], c[k]['letter'][0]))
        k = eye.get(t, k)
        out[t] = D / f'{k}.png', good(data[k]), data[k]
    return out


if __name__ == '__main__':
    folder, what = Path(sys.argv[1]).resolve(), sys.argv[2]      # study.py changes the working folder
    if what == 'phrases':
        c = load(folder)
        p = phrases(c)
        (Path(folder) / 'phrases.json').write_text(json.dumps(p, ensure_ascii=False, indent=0), encoding='utf8')
        print(len(p), 'phrases,', sum(map(len, p)), 'characters')
        print(' | '.join(p))
    elif what == 'clear':
        clear(folder, sys.argv[3], *map(int, sys.argv[4:]))
    elif what == 'write':
        write(folder, sys.argv[3], *map(int, sys.argv[4:]))
    else:
        from report_page import build
        build(folder, sys.argv[3])
