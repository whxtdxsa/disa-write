import torch
print("Torch",torch.__version__,"CUDA runtime",torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU. Install/update the NVIDIA notebook driver and restart.")
print(torch.cuda.get_device_name(),torch.cuda.get_device_capability())
print("Free and total MiB:",[n//2**20 for n in torch.cuda.mem_get_info()])
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("Native BF16 required")
x=torch.ones((64,64),device="cuda",dtype=torch.bfloat16,requires_grad=True)
(x@x).float().mean().backward()
assert torch.isfinite(x.grad).all()
print("PASS CUDA BF16 matmul and backward")
