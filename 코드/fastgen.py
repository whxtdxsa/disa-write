"""Batched version of study.generate: many texts with one style line in one pass (all rows start at the same column).

  python fastgen.py     -> timing against study.generate
"""
import time
import torch
import study as s  # also makes tools/ importable
from transformers.cache_utils import DynamicCache, EncoderDecoderCache


@torch.inference_mode()
def generate(texts):
    """[(image, finished), ...] with the current s.style_latent, s.STYLE_TEXT, s.CFG and adapter."""
    from PIL import Image
    m, dec, n = s.m, s.dec, len(texts)
    dec.eval()
    tok = m.tokenizer([s.STYLE_TEXT + '<sog>' + t for t in texts], return_tensors='pt', padding=True).to(s.aux)
    mask = tok.attention_mask
    cond = m.T5.encoder(**tok).last_hidden_state
    blank = m.uncond_embedding.weight.expand(n, tok.input_ids.size(1), -1)
    enc = torch.cat([cond, m.T5.encoder(inputs_embeds=blank, attention_mask=mask).last_hidden_state]).to(s.dev, s.dtype)
    mask = mask.repeat(2, 1).to(s.dev)
    cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    new = torch.cat([m.sos.weight[None], m.query_emb(s.style_latent)], 1).expand(n, -1, -1)
    limit = torch.tensor([min(512, 40 + 14 * len(t)) for t in texts], device=s.aux)
    kinds, cols, end = [], [], torch.full((n,), -1, device=s.aux)
    for step in range(int(limit.max())):
        out = dec(inputs_embeds=new.repeat(2, 1, 1).to(s.dev, s.dtype), encoder_hidden_states=enc, encoder_attention_mask=mask,
                  past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        c, u = (out.last_hidden_state[:, -1:].to(s.aux, torch.float32) * s.SCALE).chunk(2)
        o = u + (c - u) * s.CFG
        kind, col = m.t5_to_special(o).argmax(-1)[:, 0], m.t5_to_vae(o)
        kinds.append(kind)
        cols.append(col)
        end = torch.where((end < 0) & (kind == 1), step, end)
        new = torch.where((kind == 0)[:, None, None], m.sog.weight[None].expand(n, -1, -1), m.query_emb(col))
        if step % 8 == 7 and ((end >= 0) | (step + 1 >= limit)).all():
            break
    kinds, cols, result = torch.stack(kinds, 1).cpu(), torch.cat(cols, 1), []
    ns, q = s.style_latent.size(1), m.config.slices_per_query
    for i in range(n):  # from here on as in study.generate
        stop = int(end[i])
        ended = 0 <= stop < int(limit[i])
        last = stop + 1 if ended else min(int(limit[i]), kinds.size(1))
        sp = torch.cat([torch.full((ns,), 3), kinds[i, :last]])
        z = torch.cat([s.style_latent, cols[i:i + 1, :last]], 1)
        sog = (sp == 0).nonzero().flatten()
        start = int(sog[0]) + 1 if len(sog) else ns
        keep = (sp == 2) | (sp == 3)
        made = keep.clone()
        made[:start] = False
        keep |= sp == 1
        if not made.any():
            result.append((Image.new('L', (64, 64), 255), ended))
            continue
        img = torch.clamp(m.vae.decode(m.z_rearrange(z[:, keep.to(s.aux)])).sample, -1, 1)
        result.append((s.to_gray(m._trim_white(img[..., int(keep[:start].sum()) * q * 8:])), ended))
    return result


if __name__ == '__main__':
    from pathlib import Path
    import improve as I
    import judge as J
    from safetensors.torch import load_file
    t0 = time.time()
    s.m.vae.load_state_dict(load_file(str(s.OUT / 'vae_user.safetensors')))
    s.set_adapter(s.OUT / 'v7c.safetensors')
    s.CFG = 1.3
    torch.manual_seed(42)
    with torch.no_grad():
        s.style_latent = s.latent(s.load(s.rows[201]))
    s.STYLE_TEXT = s.rows[201]['text']
    texts = J.sets()['hw8'][0]
    tick = lambda: (torch.cuda.synchronize(), time.time())[1]
    D = s.paths.TESTS / 'timing'
    D.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(), 'load', round(time.time() - t0, 1), flush=True)
    for n in (1, 11):
        a = tick(); im, _ = s.generate(texts[n], 42); b = tick()
        one = generate([texts[n]])[0][0]; c = tick()
        im.save(D / f'one_{n}.png'); one.save(D / f'joined_{n}.png')
        print(f'line {n + 1}: now {b - a:.1f}s  text and no-text joined {c - b:.1f}s  width {im.width} {one.width}', flush=True)
    a = tick(); out = generate(texts); b = tick()
    print(f'14 lines at once {b - a:.1f}s, unfinished {sum(not d for _, d in out)}, peak {torch.cuda.max_memory_allocated() >> 20} MiB', flush=True)
    for n, (im, _) in enumerate(out):
        im.save(D / f'batch_{n}.png')
    a = tick(); f = I.fix(out[1][0], 'phys'); b = tick(); print(f'fix {b - a:.2f}s')
    I.scorer()
    im = f.convert('RGB')
    a = tick(); I.missing(im, texts[1]); b = tick(); J.text_errors(im, [texts[1]] + [x for _, x in J.swaps(texts[1])]); c = tick()
    print(f'omission test {b - a:.1f}s  swap test {c - b:.1f}s')
