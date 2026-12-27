"""Continue the LoRA with a different real line as style reference at every step.

  python train_ref.py STEPS   (DISA_DATA=dataset_v2)  ->  runs/study/ref.safetensors
Held-out rows are never used as target or reference; HW8 and HW9 are not in the dataset.
"""
import json, math, random, sys, time
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
import study as s

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
LR, DROP = 1.5e-4, .1
rng = random.Random(1)
lab = [i for i in s.POOL if s.rows[i]['source'].startswith('lab')]
other = [i for i in s.POOL if i not in set(lab)]
refs = [i for i in lab if 8 <= len(s.rows[i]['text']) <= 26]
print('lab', len(lab), 'other', len(other), 'references', len(refs), flush=True)
lat = {}


def latent(i):
    if i not in lat:
        with torch.no_grad():
            lat[i] = s.latent(s.load(s.rows[i]))
    return lat[i]


def loss_of(i, ref, drop=False):
    with torch.no_grad():
        prefix = torch.cat([s.m.sos.weight[None], s.m.query_emb(latent(ref)), s.m.sog.weight[None]], 1)
        y = latent(i)
        tok = s.m.tokenizer(s.rows[ref]['text'] + '<sog>' + s.rows[i]['text'], return_tensors='pt')
        if drop:
            emb = s.m.uncond_embedding.weight.expand(1, tok.input_ids.size(1), -1)
            enc = s.m.T5.encoder(inputs_embeds=emb, attention_mask=tok.attention_mask).last_hidden_state
        else:
            enc = s.m.T5.encoder(**tok).last_hidden_state
        x = torch.cat([prefix, s.m.query_emb(y)], 1)
    p = s.dec(inputs_embeds=x.to(s.dev, s.dtype), encoder_hidden_states=enc.to(s.dev, s.dtype),
              encoder_attention_mask=tok.attention_mask.to(s.dev), use_cache=False).last_hidden_state
    p = p[:, prefix.size(1) - 2:].to('cpu', torch.float32) * s.SCALE
    labels = torch.full((p.size(1),), 2, dtype=torch.long)
    labels[0], labels[-1] = 0, 1
    return F.mse_loss(s.m.t5_to_vae(p[:, 1:-1]), y) + F.cross_entropy(s.m.t5_to_special(p[0]), labels)


@torch.no_grad()
def evaluate():
    s.dec.eval()
    hold = [i for i in s.HOLD if s.rows[i]['source'] == 'lab']
    return round(sum(loss_of(i, 201).item() for i in hold) / len(hold), 4)  # index 201 = line 202


s.set_adapter(s.OUT / 'v2-e6.safetensors')
opt = torch.optim.AdamW(s.params, lr=LR, foreach=False)
start = time.time()
print('step 0 holdout(lab, ref 202)', evaluate(), flush=True)
for step in range(STEPS):
    s.dec.train()
    opt.param_groups[0]['lr'] = LR * min(1, (step + 1) / 30) * (.05 + .95 * (1 + math.cos(math.pi * step / STEPS)) / 2)
    i = rng.choice(lab if rng.random() < .85 else other)
    ref = rng.choice([r for r in refs if r != i])
    opt.zero_grad(set_to_none=True)
    loss_of(i, ref, rng.random() < DROP).backward()
    torch.nn.utils.clip_grad_norm_(s.params, 1., error_if_nonfinite=True)
    opt.step()
    if (step + 1) % (STEPS // 5) == 0:
        print('step', step + 1, 'holdout', evaluate(), 'min', round((time.time() - start) / 60, 1), flush=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in s.weights.items()}, str(s.OUT / 'ref.safetensors'))
print('DONE')
