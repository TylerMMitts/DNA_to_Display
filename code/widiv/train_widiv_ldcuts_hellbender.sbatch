#!/bin/bash
# Trains the WiDiv windows model with LD-cut windows: the same 458 windows of
# about 200 SNPs as diffusion_widiv_medium_random_windows200_pc32_sp1e-06_vaev3,
# but each boundary moved to the weakest LD point near its even position
# (widiv_window_encoding.ld_cut_windows). On WiDiv's 732 fitting lines that
# drops the mean r^2 across window boundaries from 0.10 to 0.03 while windows
# keep 41-349 SNPs (median 199). True LD blocks are not an option here: LD
# decays faster than the 20 kb SNP spacing, so r^2 >= 0.5 gives 78,098 blocks,
# 89% of them single SNPs.
#
# Everything else matches the fixed-window run so the two compare directly:
# split_random, the same LiteVAE (v3), validation and test lines, 32 PCs,
# sparsity 1e-6, 100-epoch warm-up and 100-epoch ramp, 500 epochs.
# Folder: models/diffusion_widiv_medium_random_ldcuts200_pc32_sp1e-06_vaev3/
#
# From the project root, with dna-env:
#     mkdir -p results/training/slurm
#     sbatch code/widiv/train_widiv_ldcuts_hellbender.sbatch
#SBATCH --job-name=diffusion_widiv_ldcuts
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=results/training/slurm/%x_%j.out
##SBATCH --account=your_account

set -euo pipefail

export WIDIV_DATASET=widiv
export WIDIV_SPLIT=random
export DIFFUSION_SIZE=medium
export WIDIV_SNP_ENCODING=windows
export WIDIV_WINDOW_LD_CUTS=1
export WIDIV_WINDOW_SIZE=200
export WIDIV_WINDOW_PCS=32
export WIDIV_WINDOW_SPARSITY=1e-6
export WIDIV_WINDOW_WARMUP=100
export WIDIV_WINDOW_RAMP=100
export WIDIV_NUM_EPOCHS=500

cd "$SLURM_SUBMIT_DIR"

VENV="${VENV:-$SLURM_SUBMIT_DIR/dna-env}"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
fi

echo "WiDiv LD-cut windows of ~$WIDIV_WINDOW_SIZE + $WIDIV_WINDOW_PCS PCs, sparsity $WIDIV_WINDOW_SPARSITY, $WIDIV_NUM_EPOCHS epochs   node: $(hostname)   job: ${SLURM_JOB_ID:-none}"
nvidia-smi -L

python - <<'PYCHECK'
import torch
assert torch.cuda.is_available(), "torch sees no GPU on this node"
print(f"torch {torch.__version__}   {torch.cuda.get_device_name(0)}")
PYCHECK

python -u code/widiv/train_widiv.py
