"""Runs on the GPU server (or slowly on this PC): writes and scores candidates for a list of phrases.

  python compose.py FOLDER K N      FOLDER/job.json = {model, style, phrases, seed}; this process takes every N-th phrase from K

Same tests as report.py, but faster: one model load for both rounds, candidates with missing words are dropped before
the long letter comparison, and the encoded comparison texts are shared by all candidates of a phrase.
"""
import json, sys, time
from pathlib import Path
root = next(q for p in Path(__file__).resolve().parents for q in (p, p / '코드') if (q / 'fastgen.py').exists())
sys.path[:0] = [str(root), str(root / 'tools')]
import numpy as np
from PIL import Image

folder, K, N = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3])
import torch
import fastgen
import improve as I
import judge as J
import report as R
import study as s
from safetensors.torch import load_file
from style_metrics import emptiest, features
from torchvision.transforms.functional import to_tensor

job = json.loads((folder / 'job.json').read_text(encoding='utf8'))
enc_cache = {}


def errors(im, texts, ref=202, size=48):
    """judge.text_errors with the text encoder run once per phrase."""
    enc = lambda x: s.m.vae.encode(s.m.normalize(to_tensor(x))[None].to(s.aux)).latent_dist.mean[0].permute(2, 1, 0).flatten(1)[None]
    with torch.inference_mode():
        s.dec.eval()
        if 'prefix' not in enc_cache:
            enc_cache['prefix'] = torch.cat([s.m.sos.weight[None], s.m.query_emb(enc(s.load(s.rows[ref - 1]))), s.m.sog.weight[None]], 1)
        prefix = enc_cache['prefix']
        y, out = enc(s.prep(im)), []
        x = torch.cat([prefix, s.m.query_emb(y)], 1)
        for k in range(0, len(texts), size):
            part = tuple(texts[k:k + size])
            if part not in enc_cache:
                tok = s.m.tokenizer([s.rows[ref - 1]['text'] + '<sog>' + t for t in part], return_tensors='pt', padding=True).to(s.aux)
                enc_cache[part] = s.m.T5.encoder(**tok).last_hidden_state, tok.attention_mask
            e, mask = enc_cache[part]
            p = s.dec(inputs_embeds=x.expand(len(part), -1, -1).to(s.dev, s.dtype), encoder_hidden_states=e.to(s.dev, s.dtype),
                      encoder_attention_mask=mask.to(s.dev), use_cache=False).last_hidden_state
            p = p[:, prefix.size(1) - 1:-1].to(s.aux, torch.float32) * s.SCALE
            out += (s.m.t5_to_vae(p) - y).square().sum((1, 2)).tolist()
    return np.array(out)


def score(t, im, d):
    """Fills d with the same numbers as report.write and report.clear."""
    gaps = I.shorter(t)
    e = errors(im, [t] + [x for _, x in gaps])
    g, word = e[1:] - e[0], np.array([len(p) > 1 for p, _ in gaps], bool)
    low = lambda m: [round(float(g[m].min()), 2), gaps[int(np.where(m)[0][g[m].argmin()])][0]] if m.any() else [99., '']
    d['word'], d['letter'] = low(word), low(~word)
    d['good'] = bool(R.good(d))
    if not d['good']:
        return
    near, short = J.swaps(t), R.weak(t)
    e = errors(im, [t] + [x for _, x in near] + [x for _, x in short])
    v, worst = e[1:] - e[0], {}
    for (i, _), x in zip(near, v):
        worst[i] = min(worst.get(i, 1e9), float(x))
    d['wrong'] = ''.join(t[i] for i, x in worst.items() if x <= 0)
    d['read'] = float(np.mean([x > 0 for x in worst.values()])) if worst else 1.
    d['clear'] = [[i, round(float(x), 2)] for (i, _), x in zip(short, v[len(near):])]


def make(todo, seeds, data, feat):
    t0 = time.time()
    s.set_adapter(s.OUT / f"{job['model']}.safetensors")
    s.STRENGTH, s.CFG = 1.0, 1.3
    todo, new = sorted(todo, key=lambda t: len(t[1])), []
    for ref in job.get('refs') or I.REFS[job['style']]:
        for seed in seeds:
            torch.manual_seed(seed)
            with torch.no_grad():
                s.style_latent = s.latent(s.load(s.rows[ref - 1]))
            s.STYLE_TEXT = s.rows[ref - 1]['text']
            for a in range(0, len(todo), 16):
                part = todo[a:a + 16]
                for (i, t), (im, done) in zip(part, fastgen.generate([t for _, t in part])):
                    key = f'{i:03d}_{ref}_{seed}'
                    data[key] = dict(phrase=t, done=bool(done), empty=float(emptiest(im)))
                    I.fix(im, job['style']).save(folder / f'{key}.png')
                    new.append(key)
    t1 = time.time()
    I.scorer()
    for key in sorted(new):                                      # candidates of one phrase follow each other
        d = data[key]
        if len(enc_cache) > 40:
            enc_cache.clear()
        d['good'] = False
        if not d['done'] or d['empty'] < R.EMPTY:
            d['word'] = d['letter'] = [-99., '']
            continue
        im = Image.open(folder / f'{key}.png').convert('RGB')
        score(d['phrase'], im, d)
        feat[key], feat['F_' + key] = J.window_latent(im, False), features(im, d['phrase'])
    print(f'{len(todo)} phrases, {len(new)} candidates: writing {t1 - t0:.0f}s, scoring {time.time() - t1:.0f}s', flush=True)


t0 = time.time()
s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
todo, data, feat, seed = list(enumerate(job['phrases']))[K::N], {}, {}, job.get('seed', 42)
print(f'loaded {time.time() - t0:.0f}s', flush=True)
if todo:
    make(todo, [seed], data, feat)
    best = lambda t: max((min([v for _, v in d['clear']], default=9) for d in data.values() if d['phrase'] == t and d['good']), default=None)
    none = [x for x in todo if best(x[1]) is None]
    dull = [x for x in todo if best(x[1]) is not None and best(x[1]) < .5]
    if none and not job.get('quick'):
        make(none, [seed + 2, seed + 3, seed + 4], data, feat)
    if dull and not job.get('quick'):                            # a short stroke that is hard to see: one more try
        make(dull, [seed + 1], data, feat)
(folder / f'{K}.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
np.savez(folder / f'{K}.npz', **feat)
print(f'ALLOK {time.time() - t0:.0f}s', flush=True)
