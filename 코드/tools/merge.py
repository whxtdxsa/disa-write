"""Mix adapters without training: the effect of the result is the weighted sum of the effects of the parts.

  python tools/merge.py OUT v7c=.5 v8d=.5     (LoRA layers put side by side, so the rank is the sum of the ranks)
"""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

import paths
O = paths.MODELS
parts = [(load_file(str(O / f'{n}.safetensors')), float(w)) for n, w in (t.split('=') for t in sys.argv[2:])]
keys = set(parts[0][0])
assert all(set(p) == keys for p, _ in parts), 'the adapters cover different layers'
out = {k: torch.cat([p[k] for p, _ in parts]) if k.endswith('.a.weight') else torch.cat([p[k] * w for p, w in parts], 1) for k in keys}
save_file({k: v.contiguous() for k, v in out.items()}, str(O / f'{sys.argv[1]}.safetensors'))
k = next(k for k in keys if k.endswith('.a.weight'))
b = k[:-8] + 'b.weight'
want = sum(w * p[b] @ p[k] for p, w in parts)
print(sys.argv[1], 'rank', out[k].shape[0], 'largest error', float((out[b] @ out[k] - want).abs().max()))
