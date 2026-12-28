"""Better choice among candidates, and correction of stroke width and the stray first dot. No training.

  python tools/improve.py check NAME ...     -> omission test on the images of judge.py ('real' = real lines)
  python tools/improve.py make MODEL SET     -> 10 candidates per line, measured: runs/study/improve/MODEL/
  python tools/improve.py report MODEL ...                        -> old choice against new choice

missing()  Would the image fit better if one to three neighbouring words (or one letter) were left out of the text?
           Then that part was probably not written. Punctuation and lone symbols such as arrows are not tested.
fix()      Drops a tiny mark before the first letter and thins strokes that are wider than the real pen.
"""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from style_metrics import emptiest, features, normal

root = Path(__file__).resolve().parent.parent
import paths
O = paths.TESTS  # candidates made by fastgen.py; the first, slower run is one folder up
REFS = dict(chem=[202, 201, 207, 27, 12], phys=[1255, 1256, 1261, 1254, 1244])  # rows of dataset_v8
SEEDS = (42, 43)
STROKE = dict(chem=2.46, phys=2.01)  # mean of the real training lines
style_of = lambda kind: 'phys' if kind == 'phys' else 'chem'


# ---------------------------------------------------------------- correction
def undot(im):
    a = np.array(im.convert('L'))
    lab, n = ndimage.label(a < 150, np.ones((3, 3)))
    if n < 3:
        return im.convert('L')
    sl = sorted(enumerate(ndimage.find_objects(lab), 1), key=lambda t: t[1][1].start)
    (i, s), h = sl[0], a.shape[0]
    top, bottom = np.where((a < 150).any(1))[0][[0, -1]]
    k = (bottom - top + 1) / 64
    if s[1].stop - s[1].start <= 6 * k and s[0].stop - s[0].start <= 6 * k and sl[1][1][1].start >= s[1].stop:
        a[:, :s[1].stop + 1] = 255
    return Image.fromarray(a)


def thin(im, target, text='가'):
    """Shrink strokes evenly until their mean width is `target` px at 64 px line height. Never thickens."""
    a = normal(im)
    width = lambda x: features(Image.fromarray(x), text)[0]
    if width(a) <= target:
        return Image.fromarray(a)
    big = np.asarray(Image.fromarray(a).resize((a.shape[1] * 4, 256), Image.Resampling.BICUBIC)).astype(float)
    steps = [big] + [ndimage.maximum_filter(big, footprint=np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r + .3) for r in (1, 2, 3)]

    def at(r):
        i = min(int(r), 2)
        x = steps[i] + (steps[i + 1] - steps[i]) * (r - i)
        return np.asarray(Image.fromarray(x.clip(0, 255).astype(np.uint8)).resize((a.shape[1], 64), Image.Resampling.BOX))
    lo, hi = 0., 2.  # at most half a pixel per side, so thin strokes survive
    for _ in range(6):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if width(at(mid)) > target else (lo, mid)
    return Image.fromarray(at(hi))


def fix(im, style):
    return thin(undot(im), STROKE[style])


# ---------------------------------------------------------------- omission test
def shorter(text):
    """[(left out, text without it), ...]"""
    words, out = text.split(' '), []
    real = [bool(re.search(r'[0-9A-Za-z가-힣]', w)) for w in words]
    for n in (1, 2, 3):
        for i in range(len(words) - n + 1):
            if n < len(words) and real[i] | real[i + n - 1]:
                out.append((' '.join(words[i:i + n]), ' '.join(words[:i] + words[i + n:])))
    for i, c in enumerate(text):
        if re.match(r'[0-9A-Za-z가-힣]', c):
            out.append((c, text[:i] + text[i + 1:]))
    return out


def missing(im, text):
    """Smallest gain of the full text over a shorter one, for words and for single letters; below 0 = left out."""
    from judge import text_errors
    s = shorter(text)
    e = text_errors(im, [text] + [t for _, t in s])
    d = e[1:] - e[0]
    word = np.array([len(p) > 1 for p, _ in s])
    get = lambda m: [round(float(d[m].min()), 2), s[int(np.where(m)[0][d[m].argmin()])][0]] if m.any() else [99., '']
    return get(word), get(~word)


def scorer():
    import study as s
    s.set_adapter(s.OUT / 'ref_v5.safetensors')
    s.STRENGTH = 1.0


def check(names):
    import judge as J
    import study as s
    from safetensors.torch import load_file
    s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
    scorer()
    O.mkdir(parents=True, exist_ok=True)
    for name in names:
        out = {k: missing(im, t) for k, t, im in J.images(name)}
        (O / f'check_{name}.json').write_text(json.dumps(out, ensure_ascii=False), encoding='utf8')
        print('checked', name, flush=True)


# ---------------------------------------------------------------- candidates
def generate(model, kind):
    """All lines of a set with every reference line, one batch per reference line and seed."""
    import torch
    import fastgen
    import judge as J
    import study as s
    from safetensors.torch import load_file
    s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
    D, texts = O / model, J.sets()[kind][0]
    s.set_adapter(s.OUT / f'{model}.safetensors')
    s.STRENGTH, s.CFG = 1.0, 1.3  # as in write_line.py
    for ref in REFS[style_of(kind)]:
        for seed in SEEDS:
            torch.manual_seed(seed)
            with torch.no_grad():
                s.style_latent = s.latent(s.load(s.rows[ref - 1]))
            s.STYLE_TEXT = s.rows[ref - 1]['text']
            for n, (im, done) in enumerate(fastgen.generate(texts)):
                p = D / f'{kind}_{n:02d}_{ref}_{seed}'
                im.save(f'{p}.png')
                if not done:
                    Path(f'{p}.unfinished').touch()
                fix(im, style_of(kind)).save(f'{p}_fix.png')


def make(model, kind):
    D, style = O / model, style_of(kind)
    D.mkdir(parents=True, exist_ok=True)
    generate(model, kind)
    import judge as J
    import study as s
    from pick import text_loss
    from safetensors.torch import load_file
    from write_line import style_distance
    s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
    texts, data, feat = J.sets()[kind][0], {}, {}
    s.set_adapter(s.OUT / f'{model}.safetensors')
    for ref in REFS[style]:
        for seed in SEEDS:
            for n, t in enumerate(texts):
                k = f'{kind}_{n:02d}_{ref}_{seed}'
                im = Image.open(D / f'{k}.png')
                data[k] = dict(done=not (D / f'{k}.unfinished').exists(), empty=emptiest(im), style=style_distance(im, t))
    print('made', flush=True)
    s.STRENGTH = 0.0
    for k in data:
        data[k]['text'] = text_loss(Image.open(D / f'{k}.png').convert('RGB'), texts[int(k.split('_')[1])])
    scorer()
    for k, d in data.items():
        t = texts[int(k.split('_')[1])]
        for tail in ('', '_fix'):
            im = Image.open(D / f'{k}{tail}.png').convert('RGB')
            feat[k + tail] = J.window_latent(im, False)
            feat['F_' + k + tail] = features(im, t)
        d['word'], d['letter'] = missing(im, t)  # measured on the corrected image
        ch = J.swaps(t)
        e = J.text_errors(im, [t] + [c for _, c in ch])
        worst = {}
        for (i, _), v in zip(ch, e[1:]):
            worst[i] = min(worst.get(i, 1e9), v - e[0])
        d['read'] = float(np.mean([v > 0 for v in worst.values()]))
    (D / f'{kind}.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
    np.savez(D / f'{kind}.npz', **feat)
    print('OK', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check(sys.argv[2:])
    elif sys.argv[1] == 'make':
        make(*sys.argv[2:])
    else:
        from improve_report import report
        report(sys.argv[2:])
