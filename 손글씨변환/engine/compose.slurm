#!/bin/bash
#SBATCH --job-name=disa-hand
#SBATCH --partition=base_suma_rtx3090,dell_rtx3090,suma_rtx4090,gigabyte_a5000,asus_a5000,gigabyte_a6000,suma_a6000
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
# compose.slurm FOLDER PART PARTS : one GPU, three processes
set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1
P=.venv/bin/python
hostname; $P -c "import torch; torch.zeros(1).cuda()" || { echo "BADGPU $(hostname)"; exit 3; }
ids=(); for j in 0 1 2; do $P "$1/compose.py" "$1" $(($2 * 3 + j)) $(($3 * 3)) & ids+=($!); done
for i in "${ids[@]}"; do wait "$i"; done
echo JOBOK
