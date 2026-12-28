"""Choose reference line, CFG and adapter strength against real HW8 lines.

  python tools/tune_style.py run ROWS COND [COND ...]     COND = ref,cfg,strength[,adapter]   ref = 'cur' or a line number
  python tools/tune_style.py report ROWS TITLE COND ...
"""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

from style_metrics import NAMES, features

root = Path(__file__).resolve().parent.parent
import paths
OUT = paths.TESTS / 'tune'
hw8 = [json.loads(t) for t in (paths.HW8 / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]
train = [json.loads(t) for t in (paths.train() / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]
real = np.array([features(Image.open(paths.HW8 / r['file_name']), r['text']) for r in hw8])
SD = real.std(0)


def candidates():
    import random
    order = list(range(196))
    random.Random(7).shuffle(order)
    hold = set(order[:20])
    out = []
    for i, r in enumerate(train):
        if i in hold or not r['source'].startswith('lab') or not 9 <= len(r['text']) <= 24:
            continue
        f = features(Image.open(paths.train() / r['file_name']), r['text'])
        out.append((float(np.mean(np.minimum(np.abs(f - real.mean(0)) / SD, 5))), i + 1, r['text']))
    return sorted(out)


def path(cond, n):
    return OUT / cond.replace(',', '_') / f'{n:02d}.png'


def run(ids, conds):
    import torch
    import study
    from safetensors.torch import load_file
    study.m.vae.load_state_dict(load_file(str(study.OUT / os.environ.get('DISA_VAE', 'vae_user.safetensors'))))
    base = (study.STYLE_TEXT, study.style_latent)
    loaded = None
    for cond in conds:
        ref, cfg, strength, *rest = cond.split(',')
        adapter = rest[0] if rest else 'v2-e6'
        if adapter != loaded:
            study.set_adapter(study.OUT / f'{adapter}.safetensors')
            loaded = adapter
        study.CFG, study.STRENGTH = float(cfg), float(strength)
        if ref == 'cur':
            study.STYLE_TEXT, study.style_latent = base
        else:
            r = train[int(ref) - 1]
            torch.manual_seed(42)
            with torch.no_grad():
                study.style_latent = study.latent(study.load(r))
            study.STYLE_TEXT = r['text']
        for n in ids:
            img, done = study.generate(hw8[n - 1]['text'], 42)
            path(cond, n).parent.mkdir(parents=True, exist_ok=True)
            img.save(path(cond, n))
            if not done:
                print('  did not stop:', cond, n, flush=True)
        print('done', cond, flush=True)


def report(ids, title, conds):
    print(f"{'condition':22s} dist  " + ' '.join(f'{n:>7s}' for n in NAMES))
    print(f"{'REAL HW8':22s}  -    " + ' '.join(f'{v:7.3f}' for v in real[[n - 1 for n in ids]].mean(0)))
    for c in conds:
        f = np.array([features(Image.open(path(c, n)), hw8[n - 1]['text']) for n in ids])
        d = np.abs(f - real[[n - 1 for n in ids]]) / SD
        print(f'{c:22s} {np.minimum(d, 5).mean():.2f}  ' + ' '.join(f'{v:7.3f}' for v in f.mean(0)))
    from PIL import ImageDraw
    from fonts import font as korean
    font = korean(15)
    H = 60
    sheet = Image.new('RGB', (1100, len(ids) * (28 + (len(conds) + 1) * H)), 'white')
    d = ImageDraw.Draw(sheet)
    y = 0
    for n in ids:
        d.text((4, y + 4), hw8[n - 1]['text'], font=font, fill=(0, 60, 180))
        y += 28
        for name, p in [('실제', paths.HW8 / hw8[n - 1]['file_name'])] + [(c, path(c, n)) for c in conds]:
            im = Image.open(p).convert('RGB')
            k = min(52 / im.height, 940 / im.width)
            sheet.paste(im.resize((int(im.width * k), int(im.height * k)), Image.Resampling.LANCZOS), (155, y))
            d.text((4, y + 16), name, font=font, fill=(90, 90, 90))
            y += H
    sheet.save(OUT / f'{title}.png')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'candidates':
        for s, i, t in candidates()[:12]:
            print(i, round(s, 2), t)
    else:
        ids = [int(x) for x in sys.argv[2].split(',')]
        run(ids, sys.argv[3:]) if sys.argv[1] == 'run' else report(ids, sys.argv[3], sys.argv[4:])
