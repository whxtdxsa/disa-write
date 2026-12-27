"""Score how well an image matches a text with the model itself, and pick the best of several candidates.

  python pick.py check     # do corrected labels beat the wrong v1 labels?
"""
import json, sys
from pathlib import Path
import torch
from torch.nn import functional as F
import study as s


@torch.no_grad()
def text_loss(im, text, ref=201):
    """Latent error when the model is told `text`; lower = the strokes fit the text better."""
    s.dec.eval()
    if (ref, 'z') not in s.cache:
        s.cache[(ref, 'z')] = s.latent(s.load(s.rows[ref]))
    prefix = torch.cat([s.m.sos.weight[None], s.m.query_emb(s.cache[(ref, 'z')]), s.m.sog.weight[None]], 1)
    torch.manual_seed(0)
    y = s.latent(s.prep(im))
    tok = s.m.tokenizer(s.rows[ref]['text'] + '<sog>' + text, return_tensors='pt')
    enc = s.m.T5.encoder(**tok).last_hidden_state
    x = torch.cat([prefix, s.m.query_emb(y)], 1)
    p = s.dec(inputs_embeds=x.to(s.dev, s.dtype), encoder_hidden_states=enc.to(s.dev, s.dtype),
              encoder_attention_mask=tok.attention_mask.to(s.dev), use_cache=False).last_hidden_state
    p = p[:, prefix.size(1) - 1:-1].to('cpu', torch.float32) * s.SCALE
    return F.mse_loss(s.m.t5_to_vae(p), y).item()


if __name__ == '__main__':
    read = lambda d: [json.loads(t) for t in (s.root / d / 'train/metadata.jsonl').read_text(encoding='utf8').splitlines()]
    old, new = read('dataset_v1'), read('dataset_v2')
    pairs = [i for i in range(196) if old[i]['text'] != new[i]['text']]
    for adapter, strength in ((None, 0.0), ('v2-e6', 1.0)):
        s.set_adapter(None if adapter is None else s.OUT / f'{adapter}.safetensors')
        s.STRENGTH = strength
        wins, lost = 0, []
        for i in pairs:
            im = s.load(s.rows[i])
            a, b = text_loss(im, new[i]['text']), text_loss(im, old[i]['text'])
            wins += a < b
            if a >= b:
                lost.append(i + 1)
        print(adapter or 'base', 'corrected label wins', wins, 'of', len(pairs), 'lost', lost, flush=True)
