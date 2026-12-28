"""Model, adapter, data rows and generation shared by training and writing.

Prompt and loss follow test_lora.py. The first experiments (learning curves, sheets) are in old/first_study.py.

Environment variables (all optional):
  DISA_DATA    an older data folder, e.g. dataset_v7 (default: the current training set, see paths.py)
  DISA_CPU=1   ignore the GPU
  DISA_ROOMY   1 or 0: VAE and text encoder on the GPU, no gradient checkpointing, no memory cap.
               Default: on when the GPU has 10 GB or more. Off = the 4 GB notebook layout.
  DISA_MEM     largest GPU memory in MiB this program may take (shared servers)
"""
import os, sys, json, random, math, re
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import paths
os.chdir(paths.BASE)
sys.path.insert(0, str(Path.cwd()))
sys.path.append(str(root / 'tools'))  # judge, improve, tune_style, ...
os.environ.update(HF_HOME=str(root / '.hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from PIL import Image
from torchvision.transforms.functional import to_tensor
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from model.modeling_eruku import ErukuForConditionalGeneration, ink_bbox_crop

OUT = paths.MODELS
OUT.mkdir(parents=True, exist_ok=True)
STYLE_TEXT = '옥살산 이온의 몰 수는'
CFG = 1.30
STRENGTH = 1.0  # adapter strength; 1.0 = as trained
GPU = torch.cuda.is_available() and os.environ.get('DISA_CPU') != '1'  # writing works on either; train on a GPU
dev, dtype = ('cuda', torch.bfloat16) if GPU else ('cpu', torch.float32)
MEMORY = torch.cuda.mem_get_info()[1] / 2**20 if GPU else 0  # MiB
ROOMY = GPU and os.environ.get('DISA_ROOMY', '1' if MEMORY >= 10000 else '0') == '1'
aux = dev if ROOMY else 'cpu'  # where the VAE, the text encoder and the output heads live (always FP32)
torch.manual_seed(42)
torch.set_num_threads(min(6, os.cpu_count() or 2))
if GPU:
    cap = float(os.environ.get('DISA_MEM', 0)) or (MEMORY if ROOMY else 3200)
    torch.cuda.set_per_process_memory_fraction(min(1. if ROOMY else .82, cap / MEMORY), 0)


class LoRA(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False, device=dev)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=dev)
        nn.init.zeros_(self.b.weight)

    @property
    def weight(self):  # T5's feed-forward layer looks at wo.weight.dtype
        return self.base.weight

    def forward(self, x):  # alpha = 2 * rank, so a wider adapter keeps the same scale
        return self.base(x) + (2 * STRENGTH * self.b(self.a(x.float()))).to(x.dtype)


m = ErukuForConditionalGeneration.from_pretrained('model', local_files_only=True, use_safetensors=True).float().eval().requires_grad_(False)
dec = m.T5.decoder
dec.embed_tokens = None
m.to(aux)
dec.to(device=dev, dtype=dtype)
if not ROOMY:
    dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
LAYERS = ('q', 'v', 'k', 'o', 'wi', 'wo')  # attention (self and cross) and feed-forward layers
loras, weights, params, shape_now = [], {}, [], None


def wrap(rank=8, targets=('q', 'v')):
    """Put fresh LoRA layers on the decoder. Replaces `params`, so make the optimizer afterwards."""
    global loras, weights, params, shape_now
    targets = tuple(sorted(targets, key=LAYERS.index))
    if shape_now == (rank, targets):
        return
    for name, layer in list(dec.named_modules()):
        if isinstance(layer, LoRA):
            parent, attr = name.rsplit('.', 1)
            setattr(dec.get_submodule(parent), attr, layer.base)
    loras = []
    for name, layer in list(dec.named_modules()):
        if re.search(rf'(Attention|DenseReluDense)\.({"|".join(targets)})$', name):
            parent, attr = name.rsplit('.', 1)
            loras.append(LoRA(layer, rank))
            setattr(dec.get_submodule(parent), attr, loras[-1])
    weights = {k: v for k, v in dec.named_parameters() if v.requires_grad}
    params = list(weights.values())
    shape_now = (rank, targets)


wrap()
SCALE = m.T5.model_dim ** -.5


def reset_lora():
    torch.manual_seed(42)
    for l in loras:
        nn.init.kaiming_uniform_(l.a.weight, a=math.sqrt(5))
        nn.init.zeros_(l.b.weight)


def set_adapter(path, rank=None, targets=()):
    """None = base model (LoRA output is zero). Rank and layers are read from the file.
    A larger rank or more layers can be asked for: the added part starts at zero, so the output does not change."""
    if path is None:
        wrap(rank or 8, targets or ('q', 'v'))
        reset_lora()
        return
    saved = load_file(str(path))
    had = next(v.shape[0] for k, v in saved.items() if k.endswith('.a.weight'))
    rank = rank or had
    if rank < had:
        raise ValueError(f'{path} has rank {had}; it cannot be cut to {rank}')
    wrap(rank, {k.split('.')[-3] for k in saved} | set(targets))
    if set(saved) - set(weights):
        raise ValueError(f'{path} does not fit this model')
    if rank > had or len(saved) < len(weights):
        reset_lora()
    with torch.no_grad():
        for k, v in saved.items():
            if k.endswith('.a.weight'):
                weights[k][:had] = v.to(dev)
            else:
                weights[k][:, :had] = v.to(dev)


def save_adapter(path):
    save_file({k: v.detach().cpu().contiguous() for k, v in weights.items()}, str(path))


data = paths.train()
rows = [json.loads(t) for t in (data / 'metadata.jsonl').read_text(encoding='utf8').splitlines()]


def prep(im):
    im = ink_bbox_crop(im.convert('RGB'))
    return im.resize((max(8, int(64 * im.width / im.height)), 64), Image.Resampling.LANCZOS)


def load(row):
    with Image.open(data / row['file_name']) as im:
        return prep(im)


def latent(im):
    """Same as m.get_model_inputs, but the noise is drawn on the CPU: one seed gives the same latent on every PC."""
    d = m.vae.encode(m.normalize(to_tensor(im))[None].to(aux)).latent_dist
    z = d.mean + d.std * torch.randn(d.mean.shape).to(aux)
    return z[0].permute(2, 1, 0).flatten(1)[None]


style = prep(Image.open('reference.png').crop((207, 0, 430, 64)))
with torch.no_grad():
    style_latent = latent(style)
    prefix = torch.cat([m.sos.weight[None], m.query_emb(style_latent), m.sog.weight[None]], 1)

order = list(range(196))  # rows added later always go to training
random.Random(7).shuffle(order)
HOLD, POOL = sorted(order[:20]), order[20:] + list(range(196, len(rows)))

cache = {}  # latents of reference lines, used by pick.py


# ---------------------------------------------------------------- generation
@torch.inference_mode()
def generate(text, seed, check_cache=False):
    """Same autoregressive loop as ErukuForConditionalGeneration.generate, with a KV cache."""
    torch.manual_seed(seed)
    dec.eval()
    tok = m.tokenizer(STYLE_TEXT + '<sog>' + text, return_tensors='pt').to(aux)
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
            outs.append(out.last_hidden_state[:, -1:].to(aux, torch.float32) * SCALE)
        if check_cache and step == 12:
            full = dec(inputs_embeds=torch.cat(history, 1).to(dev, dtype), encoder_hidden_states=encs[0],
                       encoder_attention_mask=mask, use_cache=False).last_hidden_state[:, -1:].to(aux, torch.float32) * SCALE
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
    img = torch.clamp(m.vae.decode(m.z_rearrange(z[:, keep.to(aux)])).sample, -1, 1)
    q = m.config.slices_per_query
    img = m._trim_white(img[..., int(keep[:start].sum()) * q * 8:])
    return to_gray(img), ended


def to_gray(img):
    a = ((torch.clamp(img, -1, 1) + 1) * 127.5)[0].mean(0)
    return Image.fromarray(a.byte().cpu().numpy(), mode='L')
