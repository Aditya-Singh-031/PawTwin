#!/bin/bash
#SBATCH --job-name=pawtwin_phase2_vision_extract
#SBATCH --account=iitmandi
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase2/vision_extract_%j.out
#SBATCH --error=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase2/vision_extract_%j.err

set -euo pipefail
module load apptainer/1.2.5

PROJECT_DIR="/scratch/adityas.sbb.iitmandi/pawtwin-studio"
SIF="/scratch/adityas.sbb.iitmandi/containers/jammy-scm.sif"
GPU_PYTHON="/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin-gpu/bin/python"
CPU_PYTHON="/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin/bin/python"
CACHE_DIR="$PROJECT_DIR/ml/cache"

cd "$PROJECT_DIR"
export HF_HOME="$CACHE_DIR"
export TORCH_HOME="$CACHE_DIR"
export HF_HUB_OFFLINE=1

env -u LD_LIBRARY_PATH apptainer exec --nv \
  --no-mount /etc/localtime --bind /scratch:/scratch \
  --env HF_HOME="$CACHE_DIR" --env TORCH_HOME="$CACHE_DIR" \
  --env HF_HUB_OFFLINE=1 --env PAWTWIN_CPU_PYTHON="$CPU_PYTHON" \
  "$SIF" "$GPU_PYTHON" ml/phase2_train_vision_teacher.py \
  --extract-only --extract-adoption-embeddings \
  --raw-dir data/raw \
  --adoption-folds-file data/processed/folds_adoption.csv \
  --checkpoint-dir ml/checkpoints/phase2 \
  --out-dir ml/artifacts/phase2
