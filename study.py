"""Learning-curve study and before/after generation for the Disa Write LoRA.

  python study.py train   # hold out 20 rows, vary epochs and data size
  python study.py gen     # generate comparison sheets

Model setup, LoRA layout, prompt and loss follow test_lora.py.
"""
import os, sys, json, time, random, math
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root / 'pilot')
sys.path.insert(0, str(Path.cwd()))
os.environ.update(HF_HOME=str(root / '.hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_tensor
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from model.modeling_eruku import ErukuForConditionalGeneration, ink_bbox_crop

OUT = root / 'runs' / 'study'
OUT.mkdir(parents=True, exist_ok=True)
STYLE_TEXT = '옥살산 이온의 몰 수는'
CFG = 1.30
STRENGTH = 1.0  # adapter strength; 1.0 = as trained
GPU = torch.cuda.is_available() and os.environ.get('DISA_CPU') != '1'  # writing works on either; train on a GPU
dev, dtype = ('cuda', torch.bfloat16) if GPU else ('cpu', torch.float32)
torch.manual_seed(42)
torch.set_num_threads(min(6, os.cpu_count() or 2))
if GPU:
    torch.cuda.set_per_process_memory_fraction(min(.82, 3200 * 2**20 / torch.cuda.mem_get_info()[1]), 0)


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, 8, bias=False, device=dev)
        self.b = nn.Linear(8, base.out_features, bias=False, device=dev)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + (2 * STRENGTH * self.b(self.a(x.float()))).to(x.dtype)


m = ErukuForConditionalGeneration.from_pretrained('model', local_files_only=True, use_safetensors=True).float().eval().requires_grad_(False)
dec = m.T5.decoder
dec.embed_tokens = None
dec.to(device=dev, dtype=dtype)
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
loras = []
for name, layer in list(dec.named_modules()):
    if name.endswith(('Attention.q', 'Attention.v')):
        parent, attr = name.rsplit('.', 1)
        wrapped = LoRA(layer)
        setattr(dec.get_submodule(parent), attr, wrapped)
        loras.append(wrapped)
weights = {k: v for k, v in dec.named_parameters() if v.requires_grad}
params = list(weights.values())
assert sum(t.numel() for t in params) == 1572864
SCALE = m.T5.model_dim ** -.5


def reset_lora():
    torch.manual_seed(42)
    for l in loras:
        nn.init.kaiming_uniform_(l.a.weight, a=math.sqrt(5))
        nn.init.zeros_(l.b.weight)


def set_adapter(path):
    """None = base model (LoRA output is zero)."""
    if path is None:
        reset_lora()
        return
    saved = load_file(str(path))
    assert set(saved) == set(weights)
    with torch.no_grad():
        for k, v in weights.items():
            v.copy_(saved[k])


data = root / os.environ.get('DISA_DATA', 'dataset_v1') / 'train'
rows = [json.loads(t) for t in (data / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]


def prep(im):
    im = ink_bbox_crop(im.convert('RGB'))
    return im.resize((max(8, int(64 * im.width / im.height)), 64), Image.Resampling.LANCZOS)


def load(row):
    with Image.open(data / row['file_name']) as im:
        return prep(im)


def latent(im):
    return m.get_model_inputs([to_tensor(im)], im.width)['decoder_inputs_embeds']


style = prep(Image.open('reference.png').crop((207, 0, 430, 64)))
with torch.no_grad():
    style_latent = latent(style)
    prefix = torch.cat([m.sos.weight[None], m.query_emb(style_latent), m.sog.weight[None]], 1)

order = list(range(196))  # rows added later always go to training
random.Random(7).shuffle(order)
HOLD, POOL = sorted(order[:20]), order[20:] + list(range(196, len(rows)))

# ---------------------------------------------------------------- training
cache = {}


def features(i):
    if i not in cache:
        with torch.no_grad():
            y = latent(load(rows[i]))
            tok = m.tokenizer(STYLE_TEXT + '<sog>' + rows[i]['text'], return_tensors='pt')
            enc = m.T5.encoder(**tok).last_hidden_state
            x = torch.cat([prefix, m.query_emb(y)], 1)
        cache[i] = (y, x, enc, tok.attention_mask)
    return cache[i]


def loss_of(i):
    y, x, enc, mask = features(i)
    pred = dec(inputs_embeds=x.to(dev, dtype), encoder_hidden_states=enc.to(dev, dtype),
               encoder_attention_mask=mask.to(dev), use_cache=False).last_hidden_state
    pred = pred[:, prefix.size(1) - 2:].to('cpu', torch.float32) * SCALE
    labels = torch.full((pred.size(1),), 2, dtype=torch.long)
    labels[0] = 0
    labels[-1] = 1
    return F.mse_loss(m.t5_to_vae(pred[:, 1:-1]), y) + F.cross_entropy(m.t5_to_special(pred[0]), labels)


@torch.no_grad()
def evaluate(ids):
    dec.eval()
    return sum(loss_of(i).item() for i in ids) / len(ids)


def fit(tag, train_ids, epochs, eval_every, save_at, lr=1e-4, decay=False):
    reset_lora()
    opt = torch.optim.AdamW(params, lr=lr, foreach=False)
    probe = train_ids[:20]
    rng = random.Random(42)
    steps = 0
    log = OUT / f'{tag}.jsonl'
    log.write_text('', encoding='utf8')
    start = time.perf_counter()

    def record(ep):
        rec = dict(run=tag, rows=len(train_ids), epoch=ep, steps=steps, holdout=round(evaluate(HOLD), 4),
                   train=round(evaluate(probe), 4), minutes=round((time.perf_counter() - start) / 60, 2))
        print(rec, flush=True)
        with log.open('a', encoding='utf8') as f:
            f.write(json.dumps(rec) + '\n')

    record(0)
    for ep in range(1, epochs + 1):
        dec.train()
        ids = list(train_ids)
        rng.shuffle(ids)
        for i in ids:
            if decay:  # cosine to 5 %
                t = steps / (epochs * len(ids))
                opt.param_groups[0]['lr'] = lr * (.05 + .95 * (1 + math.cos(math.pi * t)) / 2)
            opt.zero_grad(set_to_none=True)
            loss_of(i).backward()
            nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            steps += 1
        if ep % eval_every == 0 or ep in save_at:
            record(ep)
        if ep in save_at:
            save_file({k: v.detach().cpu().contiguous() for k, v in weights.items()}, str(OUT / f'{tag}-e{ep}.safetensors'))


def train():
    fit('rows176', POOL, 10, 1, {1, 3, 10})
    fit('rows88', POOL[:88], 20, 2, {20})
    print('TRAIN DONE', flush=True)


# ---------------------------------------------------------------- generation
@torch.inference_mode()
def generate(text, seed, check_cache=False):
    """Same autoregressive loop as ErukuForConditionalGeneration.generate, with a KV cache."""
    torch.manual_seed(seed)
    dec.eval()
    tok = m.tokenizer(STYLE_TEXT + '<sog>' + text, return_tensors='pt')
    mask = tok.attention_mask
    cond = m.T5.encoder(**tok).last_hidden_state
    uncond_in = m.uncond_embedding.weight.expand(1, tok.input_ids.size(1), -1)
    uncond = m.T5.encoder(inputs_embeds=uncond_in, attention_mask=mask).last_hidden_state
    encs = [e.to(dev, dtype) for e in (cond, uncond)]
    caches = [EncoderDecoderCache(DynamicCache(), DynamicCache()) for _ in encs]
    mask = mask.to(dev)
    new = torch.cat([m.sos.weight[None], m.query_emb(style_latent)], 1)
    history = [new]
    z, special = [style_latent], [3] * style_latent.size(1)
    for step in range(min(512, 40 + 14 * len(text))):
        outs = []
        for k in range(2):
            out = dec(inputs_embeds=new.to(dev, dtype), encoder_hidden_states=encs[k], encoder_attention_mask=mask,
                      past_key_values=caches[k], use_cache=True)
            caches[k] = out.past_key_values
            outs.append(out.last_hidden_state[:, -1:].to('cpu', torch.float32) * SCALE)
        if check_cache and step == 12:
            full = dec(inputs_embeds=torch.cat(history, 1).to(dev, dtype), encoder_hidden_states=encs[0],
                       encoder_attention_mask=mask, use_cache=False).last_hidden_state[:, -1:].to('cpu', torch.float32) * SCALE
            sim = F.cosine_similarity(full.flatten(), outs[0].flatten(), dim=0).item()
            print('KV cache check: cosine', round(sim, 6), flush=True)
            assert sim > .995
        c, u = outs
        output = u + (c - u) * CFG
        kind = m.t5_to_special(output).argmax(-1).item()
        latent_col = m.t5_to_vae(output)
        if kind == 0:
            new = m.sog.weight[None]
            special.append(0)
        elif kind == 1:
            special.append(1)
            z.append(latent_col)
            break
        else:
            new = m.query_emb(latent_col)
            special.append(2)
        z.append(latent_col)
        history.append(new)
    ended = special[-1] == 1
    z = torch.cat(z, 1)
    sp = torch.tensor(special)
    n_style = style_latent.size(1)
    sog_at = (sp == 0).nonzero().flatten()
    start = int(sog_at[0]) + 1 if len(sog_at) else n_style
    keep = (sp == 2) | (sp == 3)
    made = keep.clone()
    made[:start] = False
    keep |= sp == 1
    if not made.any():
        return Image.new('L', (64, 64), 255), ended
    img = torch.clamp(m.vae.decode(m.z_rearrange(z[:, keep])).sample, -1, 1)
    q = m.config.slices_per_query
    img = m._trim_white(img[..., int(keep[:start].sum()) * q * 8:])
    return to_gray(img), ended


def to_gray(img):
    a = ((torch.clamp(img, -1, 1) + 1) * 127.5)[0].mean(0)
    return Image.fromarray(a.byte().numpy(), mode='L')


@torch.inference_mode()
def vae_roundtrip(im):
    x = m.normalize(to_tensor(im))[None]
    return to_gray(m.vae.decode(m.vae.encode(x).latent_dist.mode()).sample)


def shape(im):
    """aspect ratio and ink fraction after cropping to ink."""
    a = np.array(ink_bbox_crop(im.convert('RGB')).convert('L'))
    return a.shape[1] / a.shape[0], float((a < 180).mean())


def sheet(cases, columns, path, cell=(760, 64)):
    font = ImageFont.truetype(r'C:\Windows\Fonts\malgun.ttf', 18)
    w, h = cell
    label = 190
    block = 34 + len(columns) * (h + 8)
    canvas = Image.new('RGB', (label + w + 10, block * len(cases) + 10), 'white')
    d = ImageDraw.Draw(canvas)
    for n, (title, images) in enumerate(cases):
        y = 10 + n * block
        d.line([(0, y - 5), (canvas.width, y - 5)], fill=(180, 180, 180), width=2)
        d.text((8, y), title, font=font, fill=(0, 60, 160))
        y += 34
        for col in columns:
            d.text((8, y + 18), col, font=font, fill=(90, 90, 90))
            im = images.get(col)
            if im is None:
                d.text((label, y + 18), '(없음)', font=font, fill=(160, 160, 160))
            else:
                if im.width > w:
                    im = im.resize((w, max(1, int(im.height * w / im.width))), Image.Resampling.LANCZOS)
                canvas.paste(im.convert('RGB'), (label, y))
            y += h + 8
    canvas.save(path)


def gen(only=None):
    """only: generate just one model's images (base, e1, e10); None: reuse saved images and build sheets."""
    models = {
        '학습 전': None,
        '1에포크': root / 'runs/20261227-132152/adapter.safetensors',
        '10에포크': OUT / 'rows176-e10.safetensors',
    }
    new_texts = [
        '전압을 측정하였다.',
        '용액의 색이 점점 옅어졌다.',
        '평형 상수는 온도에 따라 달라진다.',
        '0.1M NaOH 수용액 25mL를 넣었다.',
        '오늘 저녁에는 도서관에서 복습하기',
    ]
    known = {r['text'] for r in rows}
    assert not known & set(new_texts)
    held = [i for i in HOLD if 10 <= len(rows[i]['text']) <= 32][:5]
    jobs = [('new', t, None) for t in new_texts] + [('held', rows[i]['text'], i) for i in held]
    results = [dict() for _ in jobs]
    ended = {k: 0 for k in models}
    checked = False
    keys = dict(base='학습 전', e1='1에포크', e10='10에포크')
    for label, path in models.items():
        if only and label != keys[only]:
            continue
        if only:
            set_adapter(path)
        for n, (kind, text, i) in enumerate(jobs):
            # The 1-epoch adapter was trained on all 196 rows, so it has seen the held-out rows.
            if kind == 'held' and label == '1에포크':
                continue
            if not only:
                with Image.open(OUT / f'gen_{n:02d}_{label}.png') as saved:
                    results[n][label] = saved.copy()
                continue
            t = time.perf_counter()
            img, done = generate(text, 42, check_cache=not checked)
            checked = True
            ended[label] += done
            results[n][label] = img
            img.save(OUT / f'gen_{n:02d}_{label}.png')
            print(label, n, 'width', img.width, 'ended', done, round(time.perf_counter() - t, 1), 's', flush=True)
    if only:
        print('ENDED normally', ended[keys[only]], 'GEN DONE', only, flush=True)
        return
    stats = {}
    for n, (kind, text, i) in enumerate(jobs):
        if kind != 'held':
            continue
        real = load(rows[i])
        results[n]['실제 필기'] = real
        results[n]['VAE 상한'] = vae_roundtrip(real)
        base_aspect, base_ink = shape(real)
        for label in ('VAE 상한', '학습 전', '10에포크'):
            a, ink = shape(results[n][label])
            stats.setdefault(label, []).append((a / base_aspect, ink, base_ink))
    new_cases = [(t, results[n]) for n, (k, t, _) in enumerate(jobs) if k == 'new']
    held_cases = [(t, results[n]) for n, (k, t, _) in enumerate(jobs) if k == 'held']
    sheet(new_cases, ['학습 전', '1에포크', '10에포크'], OUT / 'compare_new.png')
    sheet(held_cases, ['실제 필기', 'VAE 상한', '학습 전', '10에포크'], OUT / 'compare_held.png')
    for label, v in stats.items():
        print('STAT', label, 'width/real', round(float(np.mean([x[0] for x in v])), 2),
              'ink', round(float(np.mean([x[1] for x in v])), 3), 'real ink', round(float(np.mean([x[2] for x in v])), 3))
    print('SHEETS DONE', flush=True)


NEW_TEXTS = [
    '전압을 측정하였다.',
    '용액의 색이 점점 옅어졌다.',
    '평형 상수는 온도에 따라 달라진다.',
    '0.1M NaOH 수용액 25mL를 넣었다.',
    '흡광도는 용액의 농도에 비례한다.',
    '오늘 저녁에는 도서관에서 복습하기',
]


def gen2(name, adapter, vae, strength):
    """Generate one condition: new sentences, then held-out rows."""
    global STRENGTH
    STRENGTH = float(strength)
    assert not {r['text'] for r in rows} & set(NEW_TEXTS)
    set_adapter(OUT / f'{adapter}.safetensors')
    if vae != 'orig':
        m.vae.load_state_dict(load_file(str(OUT / f'{vae}.safetensors')))
    folder = OUT / 'gen2' / name
    folder.mkdir(parents=True, exist_ok=True)
    held = [i for i in HOLD if 8 <= len(rows[i]['text']) <= 34][:6]
    ended = 0
    for n, text in enumerate(NEW_TEXTS + [rows[i]['text'] for i in held]):
        img, done = generate(text, 42, check_cache=n == 0)
        ended += done
        img.save(folder / f'{n:02d}.png')
    print(name, 'ended', ended, 'of', n + 1, flush=True)


def sheet2(*names):
    held = [i for i in HOLD if 8 <= len(rows[i]['text']) <= 34][:6]
    get = lambda name, n: Image.open(OUT / 'gen2' / name / f'{n:02d}.png').copy()
    sheet([(t, {c: get(c, n) for c in names}) for n, t in enumerate(NEW_TEXTS)], names, OUT / 'gen2/new.png')
    k = len(NEW_TEXTS)
    sheet([(rows[i]['text'], {'실제 필기': load(rows[i]), **{c: get(c, k + n) for c in names}}) for n, i in enumerate(held)],
          ['실제 필기', *names], OUT / 'gen2/held.png')
    for c in names:
        v = [(shape(get(c, k + n)), shape(load(rows[i]))) for n, i in enumerate(held)]
        print(c, 'width/real', round(float(np.mean([a[0] / b[0] for a, b in v])), 2),
              'ink', round(float(np.mean([a[1] for a, _ in v])), 3), 'real', round(float(np.mean([b[1] for _, b in v])), 3))


if __name__ == '__main__':
    if sys.argv[1] in ('gen2', 'sheet2'):
        globals()[sys.argv[1]](*sys.argv[2:])
    elif sys.argv[1] == 'half':
        # Half the data; compare with rows176 at equal updates (epoch 10 here = epoch 5 there).
        fit('half88', POOL[:88], 10, 2, {10})
    elif sys.argv[1] == 'v2':
        for tag in ('rows176-e1', 'rows176-e10'):
            set_adapter(OUT / f'{tag}.safetensors')
            print('old adapter', tag, 'on corrected holdout', round(evaluate(HOLD), 4), flush=True)
        fit('v2', POOL, 6, 1, {6}, lr=2e-4, decay=True)
    elif sys.argv[1] == 'train':
        train()
    else:
        gen(*sys.argv[2:3])
