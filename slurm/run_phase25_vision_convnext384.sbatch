#!/bin/bash
#SBATCH --job-name=pawtwin_convnext384
#SBATCH --account=iitmandi
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --array=0-4
#SBATCH --output=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase25/slurm_convnext384_%A_%a.out
#SBATCH --error=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase25/slurm_convnext384_%A_%a.err

set -euo pipefail
module load apptainer/1.2.5

PROJECT_DIR="/scratch/adityas.sbb.iitmandi/pawtwin-studio"
SIF="/scratch/adityas.sbb.iitmandi/containers/jammy-scm.sif"
GPU_PYTHON="/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin-gpu/bin/python"
CACHE_DIR="$PROJECT_DIR/ml/cache"

cd "$PROJECT_DIR"
mkdir -p ml/artifacts/phase25 ml/checkpoints/phase25 "$CACHE_DIR"
export HF_HOME="$CACHE_DIR"
export TORCH_HOME="$CACHE_DIR"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

env -u LD_LIBRARY_PATH apptainer exec --nv \
  --no-mount /etc/localtime --bind /scratch:/scratch \
  --env HF_HOME="$CACHE_DIR" --env TORCH_HOME="$CACHE_DIR" \
  --env HF_HUB_OFFLINE=1 --env PAWTWIN_CPU_PYTHON=/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin/bin/python \
  "$SIF" "$GPU_PYTHON" ml/phase25_train_vision_ensemble.py \
  --backbone convnext_small_384 --fold "$SLURM_ARRAY_TASK_ID" \
  --epochs 6 --batch-size 8 --grad-accum 4 --grad-checkpoint
