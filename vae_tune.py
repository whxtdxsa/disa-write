"""Fine-tune only the VAE decoder on the user's handwriting.

The encoder stays frozen, so latents (and the T5/LoRA trained on them) stay valid.
Usage: python vae_tune.py [seconds]
"""
import json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw
from safetensors.torch import save_file

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'pilot'))
from model.modeling_eruku import ink_bbox_crop

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60
GAN = float(sys.argv[2]) if len(sys.argv) > 2 else .1
OUT = root / 'runs/study'
data = root / 'dataset_v2/train'
rows = [json.loads(t) for t in (data / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]
order = list(range(196))
random.Random(7).shuffle(order)  # same split as study.py
HOLD, POOL = sorted(order[:20]), order[20:] + list(range(196, len(rows)))
torch.manual_seed(42)
rng = random.Random(42)


def load(i, scale=1.0):
    im = ink_bbox_crop(Image.open(data / rows[i]['file_name']).convert('RGB'))
    w = max(64, int(64 * im.width / im.height * scale)) // 8 * 8
    a = np.asarray(im.resize((w, 64), Image.Resampling.LANCZOS).convert('L'), np.float32)
    return torch.from_numpy(a / 127.5 - 1)[None]


vae = AutoencoderKL.from_pretrained(root / 'pilot/HERIUN/emuru_vae_korean').cuda().requires_grad_(False)
trainable = [p for mod in (vae.decoder, vae.post_quant_conv) for p in mod.parameters()]
for p in trainable:
    p.requires_grad_(True)
opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4)


class Patch(torch.nn.Module):
    """Small patch discriminator: punishes the grey smears an L1 loss leaves."""
    def __init__(self):
        super().__init__()
        sn = torch.nn.utils.parametrizations.spectral_norm
        c = [1, 48, 96, 192]
        self.layers = torch.nn.ModuleList(sn(torch.nn.Conv2d(a, b, 4, 2, 1)) for a, b in zip(c, c[1:]))
        self.head = sn(torch.nn.Conv2d(c[-1], 1, 3, 1, 1))

    def forward(self, x):
        feats = []
        for l in self.layers:
            x = F.leaky_relu(l(x), .2)
            feats.append(x)
        return self.head(x), feats


disc = Patch().cuda()
opt_d = torch.optim.AdamW(disc.parameters(), lr=4e-4, betas=(.5, .9))
encode = lambda x: vae.encode(x.expand(-1, 3, -1, -1)).latent_dist
images = {i: load(i).cuda() for i in HOLD}


@torch.no_grad()
def evaluate():
    l1, f1 = [], []
    for x in images.values():
        y = vae.decode(encode(x[None]).mode()).sample.clamp(-1, 1)
        l1.append((y - x).abs().mean().item() / 2)
        a, b = x[0] < 0, y[0, 0] < 0
        f1.append((2 * (a & b).sum() / (a.sum() + b.sum()).clamp(min=1)).item())
    return round(float(np.mean(l1)), 4), round(float(np.mean(f1)), 4)


def batch(size=12, width=320):
    out = []
    for _ in range(size):
        x = pool[rng.choice(POOL)][rng.randrange(3)]
        if x.shape[-1] < width:
            x = F.pad(x, (0, width - x.shape[-1]), value=1.0)
        s = rng.randrange(0, x.shape[-1] - width + 1)
        out.append(x[..., s:s + width])
    return torch.stack(out).cuda()


pool = {i: [load(i, s) for s in (0.92, 1.0, 1.08)] for i in POOL}
before = {i: vae.decode(encode(x[None]).mode()).sample.detach().clamp(-1, 1).cpu() for i, x in images.items()}
print('rows', len(POOL), 'holdout', len(HOLD), 'step 0 (L1, ink F1)', evaluate(), flush=True)
start, step, best = time.time(), 0, None
next_eval = start + seconds / 8
while time.time() - start < seconds:
    frac = (time.time() - start) / seconds
    for g in opt.param_groups:
        g['lr'] = 2e-4 * min(1, step / 50 + .02) * (1 - .9 * frac)
    x = batch()
    with torch.no_grad():
        z = encode(x).sample()
        z = z + torch.randn_like(z) * z.std() * .05
    y = vae.decode(z).sample
    weight = 1 + 3 * (x < .5).float()
    loss = (weight * (y - x).abs()).mean()
    for k in (2, 4):  # stroke placement at coarser scales
        loss = loss + (F.avg_pool2d(y, k) - F.avg_pool2d(x, k)).abs().mean()
    dx = lambda t: t[..., 1:] - t[..., :-1]
    dy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    loss = loss + .5 * ((dx(y) - dx(x)).abs().mean() + (dy(y) - dy(x)).abs().mean())
    if frac > .2:
        opt_d.zero_grad(set_to_none=True)
        (F.relu(1 - disc(x)[0]).mean() + F.relu(1 + disc(y.detach())[0]).mean()).backward()
        opt_d.step()
        score, fake = disc(y)
        with torch.no_grad():
            real = disc(x)[1]
        loss = loss + GAN * (-score.mean() + 2 * sum((a - b).abs().mean() for a, b in zip(fake, real)))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.)
    opt.step()
    step += 1
    if time.time() >= next_eval:
        next_eval += seconds / 8
        print('step', step, 'loss', round(loss.item(), 4), 'holdout', evaluate(), flush=True)
print('final step', step, 'holdout', evaluate(), 'peak MiB', torch.cuda.max_memory_allocated() >> 20)
state = {k: v.detach().cpu().contiguous() for k, v in vae.state_dict().items()}
save_file(state, str(OUT / 'vae_user.safetensors'))

show = [i for i in HOLD if images[i].shape[-1] < 700][:7]
sheet = Image.new('L', (720, len(show) * 215), 255)
d = ImageDraw.Draw(sheet)
with torch.no_grad():
    for n, i in enumerate(show):
        x = images[i]
        after = vae.decode(encode(x[None]).mode()).sample.clamp(-1, 1).cpu()
        for k, t in enumerate((x.cpu(), before[i][0], after[0])):
            a = ((t[0] + 1) * 127.5).byte().numpy()
            sheet.paste(Image.fromarray(a), (5, n * 215 + k * 68))
        d.line([(0, n * 215 + 209), (720, n * 215 + 209)], fill=150)
sheet.save(OUT / 'vae_compare.png')
