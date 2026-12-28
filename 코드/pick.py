"""Score how well an image matches a text with the model itself, and pick the best of several candidates.
"""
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
    tok = s.m.tokenizer(s.rows[ref]['text'] + '<sog>' + text, return_tensors='pt').to(s.aux)
    enc = s.m.T5.encoder(**tok).last_hidden_state
    x = torch.cat([prefix, s.m.query_emb(y)], 1)
    p = s.dec(inputs_embeds=x.to(s.dev, s.dtype), encoder_hidden_states=enc.to(s.dev, s.dtype),
              encoder_attention_mask=tok.attention_mask.to(s.dev), use_cache=False).last_hidden_state
    p = p[:, prefix.size(1) - 1:-1].to(s.aux, torch.float32) * s.SCALE
    return F.mse_loss(s.m.t5_to_vae(p), y).item()
