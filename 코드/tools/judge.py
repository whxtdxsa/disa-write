"""New evaluation: is it readable, and does it look like the user's real writing?  Real lines are scored the same way as controls.

  python tools/judge.py make NAME ...      -> runs/study/judge_fast/NAME/SET_NN_REF.png (finished images are kept)
  python tools/judge.py score NAME ...     -> read.json, feat.npz   ('real' = the real lines)
  python tools/judge.py report A B ...
Sets (never used for training): hold = held-out chemistry rows, hw8 = HW8, phys = held-out physics report lines.

read  Every syllable (or digit) is swapped for a similar-looking one. How often does the image fit the true text better than
      all swaps? The scorer is told both texts, so unlike the old text score it does not reward the average handwriting.
like  Distance (MMD) between windows of the image and windows of real training lines of the same kind; 0 = same distribution.
      Real images pass through the VAE first, so decoder traces do not give the generated ones away.
"""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import json, os, random, sys, zlib
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent.parent
import paths
O = paths.REAL  # images made in batches (fastgen.py); runs/study/judge holds the older one-by-one images
SCORERS = ('base', 'ref_v5')
CHO, JUNG = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ', 'ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ'
JONG = ' ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ'
NEAR = [dict(ㄱ='ㅋㄴ', ㄲ='ㄱㄸ', ㄴ='ㄷㄱ', ㄷ='ㄴㄹㅌ', ㄸ='ㄷㅌ', ㄹ='ㄷㅌ', ㅁ='ㅇㅂ', ㅂ='ㅁㅍ', ㅃ='ㅂㅍ', ㅅ='ㅈㅇ', ㅆ='ㅅㅉ', ㅇ='ㅁㅎ',
             ㅈ='ㅅㅊ', ㅉ='ㅈㅆ', ㅊ='ㅈㅎ', ㅋ='ㄱㅌ', ㅌ='ㄷㄹ', ㅍ='ㅂㅁ', ㅎ='ㅇㅊ'),
        dict(ㅏ='ㅑㅓㅣ', ㅐ='ㅔㅏ', ㅑ='ㅏㅕ', ㅒ='ㅐㅖ', ㅓ='ㅕㅏㅣ', ㅔ='ㅐㅓ', ㅕ='ㅓㅑ', ㅖ='ㅔㅕ', ㅗ='ㅛㅜㅡ', ㅘ='ㅏㅝ', ㅙ='ㅐㅘ', ㅚ='ㅣㅟ', ㅛ='ㅗㅠ',
             ㅜ='ㅠㅗㅡ', ㅝ='ㅓㅘ', ㅞ='ㅔㅝ', ㅟ='ㅣㅚ', ㅠ='ㅜㅛ', ㅡ='ㅜㅗ', ㅢ='ㅣㅡ', ㅣ='ㅓㅏ'),
        {' ': 'ㄴㅇ', 'ㄱ': 'ㄴㅋ', 'ㄴ': 'ㄱㅇ', 'ㄹ': 'ㄴㅁ', 'ㅁ': 'ㅇㅂ', 'ㅂ': 'ㅁㅇ', 'ㅅ': 'ㅈㅆ', 'ㅆ': 'ㅅㅈ', 'ㅇ': 'ㅁㄴ', 'ㅈ': 'ㅅㅊ', 'ㅊ': 'ㅈㅅ',
         'ㅋ': 'ㄱㅌ', 'ㅌ': 'ㄷㅋ', 'ㅍ': 'ㅂㅌ', 'ㅎ': 'ㅊㅇ', 'ㄷ': 'ㄴㅌ', 'ㅀ': 'ㄹㄶ', 'ㄶ': 'ㄴㅀ', 'ㅄ': 'ㅂㅅ', 'ㄺ': 'ㄹㄱ', 'ㄻ': 'ㄹㅁ', 'ㄼ': 'ㄹㅂ',
         'ㄵ': 'ㄴㅈ', 'ㄲ': 'ㄱㅋ', 'ㄾ': 'ㄹㅌ'}]


def swaps(text):
    """[(position, changed text), ...]; the same for every model."""
    rng, out = random.Random(zlib.crc32(text.encode())), []
    for i, c in enumerate(text):
        new = []
        if '가' <= c <= '힣':
            n = ord(c) - 0xAC00
            part = [n // 588, n // 28 % 21, n % 28]
            for k, names in enumerate((CHO, JUNG, JONG)):
                near = NEAR[k].get(names[part[k]])
                if near:
                    q = list(part)
                    q[k] = names.index(rng.choice(near))
                    new.append(chr(0xAC00 + q[0] * 588 + q[1] * 28 + q[2]))
        elif c.isdigit() and c.isascii():
            new = rng.sample([d for d in '0123456789' if d != c], 2)
        out += [(i, text[:i] + d + text[i + 1:]) for d in new]
    return out


def sets():
    """{set: (texts, image paths, reference row numbers counted from 1)}"""
    import study as s
    from PIL import Image  # noqa: F401
    read = lambda d: [json.loads(t) for t in (root / d / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]
    hold = [i for i in s.HOLD if s.rows[i]['source'] == 'lab']
    hw8 = read(paths.HW8)
    out = dict(hold=([s.rows[i]['text'] for i in hold], [s.data / s.rows[i]['file_name'] for i in hold], [202, 201, 12]),
               hw8=([r['text'] for r in hw8], [paths.HW8 / r['file_name'] for r in hw8], [202, 201, 12]))
    if paths.PHYS.exists():
        ph = read(paths.PHYS)
        refs = json.loads((paths.PHYS / 'refs.json').read_text())
        out['phys'] = ([r['text'] for r in ph], [paths.PHYS / r['file_name'] for r in ph], refs)
    return out


def make(names):
    import torch
    import fastgen
    import study as s
    from safetensors.torch import load_file
    s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
    for name in names:
        adapter, _, cfg = name.partition('@')  # v7c@1.6 = adapter v7c with CFG 1.6
        s.set_adapter(s.OUT / f'{adapter}.safetensors')
        s.STRENGTH, s.CFG = 1.0, float(cfg or 1.3)
        (O / name).mkdir(parents=True, exist_ok=True)
        for kind, (texts, _, refs) in sets().items():
            for ref in refs:
                torch.manual_seed(42)
                with torch.no_grad():
                    s.style_latent = s.latent(s.load(s.rows[ref - 1]))
                s.STYLE_TEXT = s.rows[ref - 1]['text']
                paths = [O / name / f'{kind}_{n:02d}_{ref}.png' for n in range(len(texts))]
                if all(p.exists() for p in paths):
                    continue
                for p, (im, done) in zip(paths, fastgen.generate(texts)):
                    im.save(p)
                    if not done:
                        print('did not stop', p, flush=True)
        print('made', name, flush=True)


def images(name):
    from PIL import Image
    for kind, (texts, paths, refs) in sets().items():
        for n, t in enumerate(texts):
            if name == 'real':
                yield f'{kind}_{n:02d}', t, Image.open(paths[n]).convert('RGB')
            else:
                for ref in refs:
                    yield f'{kind}_{n:02d}_{ref}', t, Image.open(O / name / f'{kind}_{n:02d}_{ref}.png').convert('RGB')


def text_errors(im, texts, ref=202, size=48):
    """Summed latent error of the image for each text, without random noise."""
    import torch
    import study as s
    from torchvision.transforms.functional import to_tensor
    enc = lambda x: s.m.vae.encode(s.m.normalize(to_tensor(x))[None].to(s.aux)).latent_dist.mean[0].permute(2, 1, 0).flatten(1)[None]
    with torch.no_grad():
        s.dec.eval()
        prefix = torch.cat([s.m.sos.weight[None], s.m.query_emb(enc(s.load(s.rows[ref - 1]))), s.m.sog.weight[None]], 1)
        y, out = enc(s.prep(im)), []
        x = torch.cat([prefix, s.m.query_emb(y)], 1)
        for k in range(0, len(texts), size):
            part = [s.rows[ref - 1]['text'] + '<sog>' + t for t in texts[k:k + size]]
            tok = s.m.tokenizer(part, return_tensors='pt', padding=True).to(s.aux)
            e = s.m.T5.encoder(**tok).last_hidden_state
            p = s.dec(inputs_embeds=x.expand(len(part), -1, -1).to(s.dev, s.dtype), encoder_hidden_states=e.to(s.dev, s.dtype),
                      encoder_attention_mask=tok.attention_mask.to(s.dev), use_cache=False).last_hidden_state
            p = p[:, prefix.size(1) - 1:-1].to(s.aux, torch.float32) * s.SCALE
            out += (s.m.t5_to_vae(p) - y).square().sum((1, 2)).tolist()
    return np.array(out)


def window_latent(im, roundtrip):
    import torch
    import study as s
    from style_metrics import normal
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    with torch.no_grad():
        for _ in range(2 if roundtrip else 1):
            x = Image.fromarray(normal(im)).convert('RGB')
            x = x.crop((0, 0, (x.width + 7) // 8 * 8, 64)) if x.width % 8 == 0 else x.resize(((x.width + 7) // 8 * 8, 64))
            z = s.m.vae.encode(s.m.normalize(to_tensor(x))[None].to(s.aux)).latent_dist.mean
            if roundtrip:
                im, roundtrip = s.to_gray(s.m.vae.decode(z).sample), False
        return z[0].permute(2, 1, 0).flatten(1).cpu().numpy()  # columns x 8


def score(names):
    import torch
    import study as s
    from safetensors.torch import load_file
    from PIL import Image
    from style_metrics import features
    s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
    for name in names:
        (O / name).mkdir(parents=True, exist_ok=True)
        feat, read = {}, {}
        items = list(images(name))
        for k, t, im in items:
            feat[k] = window_latent(im, name == 'real')
            feat['F_' + k] = features(im, t)
        if name == 'real':
            for i in s.POOL:
                kind = s.rows[i]['source']
                if kind.startswith('lab') and kind not in ('lab_ch24', 'lab_note', 'lab_dict'):
                    k = ('trainphys' if kind.startswith('lab_phys') else 'trainlab') + f'_{i}'
                elif kind in ('planner', 'note'):  # other tools or years: should look further away
                    k = f'other_{i}'
                else:
                    continue
                im = Image.open(s.data / s.rows[i]['file_name']).convert('RGB')
                feat[k] = window_latent(im, True)
                feat['F_' + k] = features(im, s.rows[i]['text'])
        np.savez(O / name / 'feat.npz', **feat)
        for scorer in SCORERS:
            s.set_adapter(None if scorer == 'base' else s.OUT / f'{scorer}.safetensors')
            s.STRENGTH = 0.0 if scorer == 'base' else 1.0
            for k, t, im in items:
                ch = swaps(t)
                e = text_errors(im, [t] + [c for _, c in ch])
                worst = {}
                for (i, _), v in zip(ch, e[1:]):
                    worst[i] = min(worst.get(i, 1e9), v - e[0])
                read.setdefault(k, {})[scorer] = {str(i): round(float(v), 3) for i, v in worst.items()}
        (O / name / 'read.json').write_text(json.dumps(read))
        print('scored', name, flush=True)


def windows(z, w, step=2):
    return np.stack([z[i:i + w].ravel() for i in range(0, len(z) - w + 1, step)]) if len(z) >= w else np.zeros((0, w * z.shape[1]))


def mmd(X, Y, g):
    k = lambda a, b: np.exp(-((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T) / g)
    xx, yy = k(X, X), k(Y, Y)
    n, m = len(X), len(Y)
    return (xx.sum() - n) / n / (n - 1) + (yy.sum() - m) / m / (m - 1) - 2 * k(X, Y).mean()


def report(names):
    rng = np.random.default_rng(0)
    F = {a: np.load(O / a / 'feat.npz') for a in ['real', *names]}
    R = {a: json.loads((O / a / 'read.json').read_text()) for a in ['real', *names]}
    kinds = [k for k in ('hold', 'hw8', 'phys') if any(x.startswith(k + '_') for x in R['real'])]
    result = {}
    for kind in kinds:
        train = [k for k in F['real'].files if k.startswith('trainphys_' if kind == 'phys' else 'trainlab_')]
        print(f'\n== {kind}: {sum(k.startswith(kind) for k in R["real"])} lines, compared with {len(train)} real training lines')
        fits = {}
        for w in (8, 24):
            T = np.concatenate([windows(F['real'][k], w) for k in train])
            mu, (u, sv, vt) = T.mean(0), np.linalg.svd(T - T.mean(0), full_matrices=False)
            d = min(48, len(sv))
            proj = vt[:d].T / (sv[:d] / np.sqrt(len(T)) + .1 * sv[0] / np.sqrt(len(T)))
            Z = (T - mu) @ proj
            Z = Z[rng.permutation(len(Z))[:3000]]
            q = Z[:500]
            g = np.median(((q[:, None] - q[None]) ** 2).sum(-1))
            fits[w] = (mu, proj, Z, g)
        stat = np.array([F['real']['F_' + k] for k in train])
        rows = [('real', 'real', kind)] + [(a, a, kind) for a in names] + ([('old/other', 'real', 'other')] if kind != 'phys' else [('chem', 'real', 'trainlab')])
        for label, a, pre in rows:
            keys = [k for k in F[a].files if k.startswith(pre + '_')]
            like = []
            for w, (mu, proj, Z, g) in fits.items():
                X = np.concatenate([windows(F[a][k], w) for k in keys])
                X = (X - mu) @ proj
                like.append(1000 * mmd(X[rng.permutation(len(X))[:3000]], Z, g))
            st = np.array([F[a]['F_' + k] for k in keys]).mean(0)
            z = np.abs(st - stat.mean(0)) / stat.std(0)
            line = f'{label:12s} like {like[0]:6.1f} {like[1]:6.1f}  style {z[[0, 2, 3, 4]].mean():.2f}'
            rd = {}
            if pre == kind:
                for sc in SCORERS:
                    per = {}
                    for k in keys:
                        v = list(R[a][k][sc].values())
                        per.setdefault(k.split('_')[1], []).append(np.mean(np.array(v) > 0))
                    rd[sc] = np.array([np.mean(per[k]) for k in sorted(per)])
                    line += f'  read[{sc}] {100 * rd[sc].mean():5.1f}%'
                result[kind, a] = rd
            print(line + '   stroke/ink/slant/width/pieces/grey ' + ' '.join(f'{v:.2f}' for v in st))
        for a in names[1:]:
            d = result[kind, a]['ref_v5'] - result[kind, names[0]]['ref_v5']
            b = np.sort([rng.choice(d, len(d)).mean() for _ in range(4000)]) * 100
            print(f'   read {a} - {names[0]}: {100 * d.mean():+.1f} [{b[100]:+.1f}, {b[3899]:+.1f}]')


if __name__ == '__main__':
    dict(make=make, score=score, report=report)[sys.argv[1]](sys.argv[2:])
