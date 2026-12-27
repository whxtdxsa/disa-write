import os,sys,json,time,random,argparse,math
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root/'pilot')
sys.path.insert(0,str(Path.cwd()))
os.environ.update(HF_HOME=str(root/'.hf'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from PIL import Image
from torchvision.transforms.functional import to_tensor
from model.modeling_eruku import ErukuForConditionalGeneration,ink_bbox_crop
p=argparse.ArgumentParser()
p.add_argument('--cpu-check',action='store_true')
p.add_argument('--epoch',action='store_true')
p.add_argument('--low',action='store_true')
args=p.parse_args()
gpu=not args.cpu_check
torch.manual_seed(42)
torch.set_num_threads(min(6,os.cpu_count() or 2))
if gpu:
 if not torch.cuda.is_available():sys.exit('CUDA unavailable. Run 01_SETUP.cmd and check NVIDIA driver.')
 if not torch.cuda.is_bf16_supported(including_emulation=False):sys.exit('Native BF16 unavailable. Check NVIDIA driver and selected GPU.')
 free,total=torch.cuda.mem_get_info()
 print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,'free/total MiB',free>>20,total>>20)
 torch.cuda.set_per_process_memory_fraction(min(.82,3200*2**20/total),0)
 torch.cuda.reset_peak_memory_stats()
dev='cuda' if gpu else 'cpu'
dtype=torch.bfloat16
class LoRA(nn.Module):
 def __init__(self,base):
  super().__init__()
  self.base=base
  self.a=nn.Linear(base.in_features,8,bias=False,device=dev)
  self.b=nn.Linear(8,base.out_features,bias=False,device=dev)
  nn.init.zeros_(self.b.weight)
 def forward(self,x):
  return self.base(x)+(2*self.b(self.a(x.float()))).to(x.dtype)
start=time.perf_counter()
m=ErukuForConditionalGeneration.from_pretrained('model',local_files_only=True,use_safetensors=True).float().eval().requires_grad_(False)
# Keep the frozen VAE, encoder, image projections and losses in CPU FP32.
# Decoder input embeddings are supplied explicitly. Untie the unused shared lookup.
dec=m.T5.decoder
dec.embed_tokens=None
dec.to(device=dev,dtype=dtype)
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
for name,layer in list(dec.named_modules()):
 if name.endswith(('Attention.q','Attention.v')):
  parent,attr=name.rsplit('.',1)
  setattr(dec.get_submodule(parent),attr,LoRA(layer))
dec.train()
weights={k:v for k,v in dec.named_parameters() if v.requires_grad}
params=list(weights.values())
assert sum(t.numel() for t in params)==1572864
opt=torch.optim.AdamW(params,lr=1e-4,foreach=False)
data=root/'dataset_v1/train'
def prep(im):
 im=ink_bbox_crop(im.convert('RGB'))
 return im.resize((max(8,int(64*im.width/im.height)),64),Image.Resampling.LANCZOS)
def latent(im):
 return m.get_model_inputs([to_tensor(im)],im.width)['decoder_inputs_embeds']
def load(row):
 with Image.open(data/row['file_name']) as im:return prep(im)
rows=[json.loads(t) for t in (data/'metadata.jsonl').read_text(encoding='utf8').splitlines()]
assert len(rows)==196
rows.sort(key=lambda r:load(r).width)
style=prep(Image.open('reference.png').crop((207,0,430,64)))
prefix=torch.cat([m.sos.weight[None],m.query_emb(latent(style)),m.sog.weight[None]],1)
indices=[0,49,98,147,195]
if args.epoch:
 indices=list(range(len(rows)))
 random.Random(42).shuffle(indices)
if args.low:indices=[0,8,16]
out=root/'runs'/time.strftime('%Y%m%d-%H%M%S')
out.mkdir(parents=True)
print('Output:',out,'device',dev,'decoder BF16 / LoRA FP32',flush=True)
def step(row):
 opt.zero_grad(set_to_none=True)
 with torch.no_grad():
  y=latent(load(row))
  tokens=m.tokenizer('옥살산 이온의 몰 수는<sog>'+row['text'],return_tensors='pt')
  enc=m.T5.encoder(**tokens).last_hidden_state
  x=torch.cat([prefix,m.query_emb(y)],1)
 pred=dec(inputs_embeds=x.to(dev,dtype),encoder_hidden_states=enc.to(dev,dtype),encoder_attention_mask=tokens.attention_mask.to(dev),use_cache=False).last_hidden_state
 # Equivalent to T5 output rescaling used in the CPU benchmark.
 pred=pred[:,prefix.size(1)-2:].to('cpu',torch.float32)*(m.T5.model_dim**-.5)
 labels=torch.full((pred.size(1),),2,dtype=torch.long)
 labels[0]=0;labels[-1]=1
 loss=F.mse_loss(m.t5_to_vae(pred[:,1:-1]),y)+F.cross_entropy(m.t5_to_special(pred[0]),labels)
 loss.backward()
 norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
 before=params[1].detach().clone()
 opt.step()
 assert math.isfinite(loss.item()) and norm.item()>0 and not torch.equal(before,params[1])
 return loss.item(),norm.item()
for i,j in enumerate(indices,1):
 t=time.perf_counter()
 loss,norm=step(rows[j])
 if gpu:torch.cuda.synchronize()
 rec=dict(step=i,file=rows[j]['file_name'],loss=loss,grad=norm,seconds=round(time.perf_counter()-t,3),peak_allocated_MiB=torch.cuda.max_memory_allocated()>>20 if gpu else None,peak_reserved_MiB=torch.cuda.max_memory_reserved()>>20 if gpu else None)
 print(rec,flush=True)
 with (out/'metrics.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(rec)+'\n')
state={k:v.detach().cpu().contiguous() for k,v in weights.items()}
assert all(torch.isfinite(v).all() for v in state.values())
path=out/'adapter.safetensors'
save_file(state,str(path),metadata=dict(rank='8',alpha='16',target='T5.decoder self+cross q,v',steps=str(len(indices)),base=(root/'revision.txt').read_text().strip(),device=dev))
saved=load_file(str(path))
assert all(torch.equal(saved[k],v) for k,v in state.items())
print('PASS',dev,len(indices),'updates; saved and verified adapter. Total seconds',round(time.perf_counter()-start,2))
