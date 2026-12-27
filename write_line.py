"""Generate each sentence with several reference lines and keep the best one.

  python write_line.py ADAPTER STRENGTH ROWS     # ROWS = HW8 line numbers, e.g. 1,3,6

Choice rule: drop candidates whose text match is clearly worse than the best one,
then take the one closest to the average HW8 stroke, slant, width and connectedness.
"""
import json, os, sys
import numpy as np
import study as s
from safetensors.torch import load_file
from pick import text_loss
from style_metrics import features
from tune_style import OUT, SD, hw8, real, train

REFS = [202, 201, 207, 27, 12]  # line numbers in dataset_v2 (HW1-7)
CFG = 1.3
USE = [0, 2, 3, 4]  # stroke, slant, width, pieces
TOL = 1.20  # chosen on HW8 rows 2, 5, 12, 14


def style_distance(im, text):
    d = np.abs(features(im, text) - real.mean(0)) / SD
    return float(np.minimum(d[USE], 4).mean())


def candidates(text, strength):
    import torch
    out = []
    for ref in REFS:
        torch.manual_seed(42)
        with torch.no_grad():
            s.style_latent = s.latent(s.load(train[ref - 1]))
        s.STYLE_TEXT, s.CFG, s.STRENGTH = train[ref - 1]['text'], CFG, strength
        im, done = s.generate(text, 42)
        s.STRENGTH = 0.0  # score with the untouched base model
        out.append(dict(ref=ref, image=im, text=text_loss(im, text) if done else 9.0, style=style_distance(im, text)))
    return out


def choose(cands):
    limit = min(c['text'] for c in cands) * TOL
    return min((c for c in cands if c['text'] <= limit), key=lambda c: c['style'])


if __name__ == '__main__':
    adapter, strength, ids = sys.argv[1], float(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')]
    s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
    s.set_adapter(s.OUT / f'{adapter}.safetensors')
    for n in ids:
        text = hw8[n - 1]['text']
        cands = candidates(text, strength)
        best = choose(cands)
        for c in cands:
            folder = OUT / f'{c["ref"]}_{CFG}_{strength}_{adapter}'
            folder.mkdir(parents=True, exist_ok=True)
            c['image'].save(folder / f'{n:02d}.png')
        folder = OUT / f'pick_{adapter}_{strength}'
        folder.mkdir(parents=True, exist_ok=True)
        best['image'].save(folder / f'{n:02d}.png')
        print(n, 'chose', best['ref'], [(c['ref'], round(c['text'], 3), round(c['style'], 2)) for c in cands], flush=True)
