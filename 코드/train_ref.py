"""Continue the LoRA with a different real line as style reference at every step.

  python train_ref.py STEPS START OUT [LR] [options]     -> OUT.safetensors, OUT.jsonl beside the other adapters
  example: DISA_NEW=2027-01-diary python train_ref.py 1000 v10c n1a 1e-4 --batch 8 --mix new=.25,phys=.25,lab=.2,ink=.15,words=.1,other=.05

START 'base' starts from the untouched model. --mix sets how often each kind of line is practised; the shares are
scaled to add up to 1. Kinds: lab (chemistry), ink (all tablet strokes), other, and optionally chem2 (the recent
chemistry note), math (English lines), phys (physics report on paper) and words (favourite words), which are then taken out of ink or lab.
Lines with arrows are left out (user decision of 2026-12-28: arrows are drawn by hand); DISA_ARROWS=1 brings them back.
Held-out rows are never used as target or reference; HW8 and HW9 are not in the dataset.
"""
import argparse, json, math, os, random, re, sys, time
import torch
from torch.nn import functional as F
import study as s

MATH = ('ink_Top', 'ink_BasicAnalysis', 'ink_PDE', 'ink_FA', 'ink_SDE')
kind = lambda i: s.rows[i]['source']
ARROWS = os.environ.get('DISA_ARROWS') == '1'
POOL = [i for i in s.POOL if ARROWS or not re.search('[←-⇿]', s.rows[i]['text'])]
phys = [i for i in POOL if kind(i).startswith('lab_phys')]  # only practised when --mix names it
lab = [i for i in POOL if kind(i).startswith('lab') and i not in set(phys)]
ink = [i for i in POOL if kind(i).startswith('ink')]  # redrawn tablet strokes
LAB, INK = set(lab), set(ink)
NEW = set(filter(None, os.environ.get('DISA_NEW', '').split(',')))  # batches added by 추가학습; practised as 'new' in --mix
new = [i for i in POOL if s.rows[i].get('batch') in NEW]
words = [i for i in POOL if kind(i) == 'words']  # the user's favourite words (dataset_v9), only when --mix names it
other = [i for i in POOL if i not in LAB | INK | set(phys) | set(words)]
special = dict(new=new, phys=phys, words=words, chem2=[i for i in ink if kind(i).startswith('ink_Chem2')], math=[i for i in ink if kind(i).startswith(MATH)])
short = lambda i: 8 <= len(s.rows[i]['text']) <= 26
ink_refs = [i for i in ink if short(i)]
# The Ch 24 photo has thicker strokes, so its lines are only paired with each other.
photo = {i for i in lab if kind(i) == 'lab_ch24'}
refs = [i for i in lab if short(i) and i not in photo]
photo_refs = [i for i in sorted(photo) if short(i)]
PHYS, phys_refs = set(phys + words), [i for i in phys if short(i)]  # word lines are written after a physics line, as in a report
phys_hold = []
if phys:  # validation lines, added after POOL was made, so they are never drawn
    for t in (s.paths.PHYS / 'metadata.jsonl').read_text(encoding='utf8').splitlines():
        row = json.loads(t)
        phys_hold.append(len(s.rows))
        s.rows.append(dict(row, file_name=str(s.paths.PHYS / row['file_name']), source='eval_phys'))
    phys_ref = json.loads((s.paths.PHYS / 'refs.json').read_text())[0] - 1
lat = {}


def latent(i):
    if i not in lat:
        with torch.no_grad():
            lat[i] = s.latent(s.load(s.rows[i]))
    return lat[i]


def batch_loss(items, noise=0):
    """Mean loss of [(row, reference row, drop the text?), ...]. Lines are padded on the right; the decoder only
    looks to the left, so padding changes nothing as long as it is left out of the loss."""
    with torch.no_grad():
        prefix = [torch.cat([s.m.sos.weight[None], s.m.query_emb(latent(ref)), s.m.sog.weight[None]], 1) for _, ref, _ in items]
        y = [latent(i) for i, _, _ in items]
        seen = [v + noise * torch.rand(1).item() * v.std() * torch.randn_like(v) for v in y] if noise else y  # what is read, not the target
        x = [torch.cat([p, s.m.query_emb(v)], 1)[0] for p, v in zip(prefix, seen)]
        x = torch.nn.utils.rnn.pad_sequence(x, batch_first=True)
        tok = s.m.tokenizer([s.rows[ref]['text'] + '<sog>' + s.rows[i]['text'] for i, ref, _ in items],
                            return_tensors='pt', padding=True).to(s.aux)
        emb = s.m.T5.shared(tok.input_ids)
        drop = torch.tensor([d for _, _, d in items], device=s.aux)[:, None, None]
        emb = torch.where(drop, s.m.uncond_embedding.weight, emb)
        enc = s.m.T5.encoder(inputs_embeds=emb, attention_mask=tok.attention_mask).last_hidden_state
    out = s.dec(inputs_embeds=x.to(s.dev, s.dtype), encoder_hidden_states=enc.to(s.dev, s.dtype),
                encoder_attention_mask=tok.attention_mask.to(s.dev), use_cache=False).last_hidden_state
    total = 0
    for j in range(len(items)):
        n = prefix[j].size(1)
        p = out[j:j + 1, n - 2:n + y[j].size(1)].to(s.aux, torch.float32) * s.SCALE
        labels = torch.full((p.size(1),), 2, dtype=torch.long, device=s.aux)
        labels[0], labels[-1] = 0, 1
        total = total + F.mse_loss(s.m.t5_to_vae(p[:, 1:-1]), y[j]) + F.cross_entropy(s.m.t5_to_special(p[0]), labels)
    return total / len(items)


@torch.no_grad()
def evaluate():
    s.dec.eval()
    hold = [i for i in s.HOLD if kind(i) == 'lab']
    mean = lambda ids, ref: round(sum(batch_loss([(i, ref, False)]).item() for i in ids) / len(ids), 4)
    out = dict(holdout=mean(hold, 201))  # index 201 = line 202
    if phys_hold:
        out['holdout_phys'] = mean(phys_hold, phys_ref)
    return out


def groups(mix=None):
    """[(share, rows), ...] in drawing order."""
    if not mix:
        mix = 'lab=.6,ink=.32,other=.08' if ink else 'lab=.85,other=.15'
    share = {k: float(v) for k, v in (t.split('=') for t in mix.split(','))}
    if set(share) - {'lab', 'ink', 'other', *special}:
        sys.exit(f'unknown kind in --mix {mix}')
    named = {i for k in special if k in share for i in special[k]}
    rows = dict(lab=lab, ink=[i for i in ink if i not in named], other=other, **special)
    if any(v > 0 and not rows[k] for k, v in share.items()):
        sys.exit(f'--mix {mix}: no rows of one kind in this dataset')
    total = sum(share.values())
    return [(v / total, rows[k]) for k, v in share.items() if v > 0]


def draw(rng, mix, drop):
    u, at = rng.random(), 0
    for share, rows in mix:
        at += share
        if u < at:
            break
    i = rng.choice(rows)
    ref = rng.choice([r for r in (photo_refs if i in photo else phys_refs if i in PHYS else ink_refs if i in INK else refs) if r != i])
    return i, ref, rng.random() < drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('steps', type=int)
    ap.add_argument('start')
    ap.add_argument('out')
    ap.add_argument('lr', type=float, nargs='?', default=1.5e-4)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--rank', type=int, help='default: rank of START (8 for base)')
    ap.add_argument('--targets', default='', help='extra layers, e.g. k,o,wi,wo; q and v are always there')
    ap.add_argument('--mix')
    ap.add_argument('--drop', type=float, default=.1, help='share of lines trained without text')
    ap.add_argument('--noise', type=float, default=0, help='largest noise on the handwriting the decoder reads, in latent SD')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    path = s.OUT / f'{a.out}.safetensors'
    if path.exists() and not a.overwrite:
        sys.exit(f'{path} exists; choose another name or add --overwrite')
    mix, rng = groups(a.mix), random.Random(a.seed)
    extra = {t for t in a.targets.split(',') if t}
    if extra - set(s.LAYERS):
        sys.exit(f'--targets can be {", ".join(s.LAYERS)}')
    s.set_adapter(None if a.start == 'base' else s.OUT / f'{a.start}.safetensors', a.rank, {'q', 'v'} | extra)
    opt = torch.optim.AdamW(s.params, lr=a.lr, foreach=False)
    start, log = time.time(), path.with_suffix('.jsonl')
    print('rows per kind', [(round(v, 3), len(r)) for v, r in mix], 'references', len(refs), 'adapter', s.shape_now, 'on', s.dev, flush=True)

    def record(step):
        rec = dict(step=step, **evaluate(), minutes=round((time.time() - start) / 60, 1),
                   peak_MiB=torch.cuda.max_memory_allocated() >> 20 if s.GPU else None)
        print(rec, flush=True)
        with log.open('a', encoding='utf8') as f:
            f.write(json.dumps(rec) + '\n')

    log.write_text(json.dumps(dict(vars(a), arrows=ARROWS, data=len(s.rows))) + '\n', encoding='utf8')
    record(0)
    for step in range(a.steps):
        s.dec.train()
        opt.param_groups[0]['lr'] = a.lr * min(1, (step + 1) / 30) * (.05 + .95 * (1 + math.cos(math.pi * step / a.steps)) / 2)
        opt.zero_grad(set_to_none=True)
        batch_loss([draw(rng, mix, a.drop) for _ in range(a.batch)], a.noise).backward()
        torch.nn.utils.clip_grad_norm_(s.params, 1., error_if_nonfinite=True)
        opt.step()
        if (step + 1) % max(1, a.steps // 5) == 0 or step + 1 == a.steps:
            record(step + 1)
            s.save_adapter(path)
    print('DONE')


if __name__ == '__main__':
    main()
