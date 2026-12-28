#!/bin/bash
#SBATCH --job-name=disa-next
#SBATCH --partition=base_suma_rtx3090,dell_rtx3090,suma_rtx4090,gigabyte_a5000,asus_a5000,gigabyte_a6000,suma_a6000
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
# next.slurm part START OUT STEPS NOISE     trains one half further (DISA_NEW = names of the new batches)
# next.slurm test NOW NEW A B               mixes A and B into NEW, writes the test lines with NOW and NEW, compares them
set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1
P=.venv/bin/python
hostname; $P -c "import torch; torch.zeros(1).cuda()" || { echo "BADGPU $(hostname)"; exit 3; }
if [ "$1" = part ]; then
  $P train_ref.py "$4" "$2" "$3" 1e-4 --batch 8 --noise "$5" --mix new=.25,phys=.25,lab=.2,ink=.15,words=.1,other=.05
else
  $P tools/merge.py "$3" "$4=.5" "$5=.5"
  T=runs/study/improve/fast
  for m in "$2" "$3"; do
    ids=(); for k in hw8 hold phys; do [ -f "$T/$m/$k.npz" ] || { $P tools/improve.py make "$m" $k & ids+=($!); }; done
    for i in ${ids[@]+"${ids[@]}"}; do wait "$i"; done
  done
  $P tools/improve.py report "$2" "$3" | tee "$T/$3/report.txt"
  mv "$T"/compare_{hw8,hold,phys}.png "$T/$3/"
fi
echo JOBOK
