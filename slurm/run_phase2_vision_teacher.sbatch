#!/bin/bash
#SBATCH --job-name=pawtwin_phase2_vision
#SBATCH --account=iitmandi
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase2/vision_%j.out
#SBATCH --error=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase2/vision_%j.err

set -euo pipefail

module load apptainer/1.2.5

PROJECT_DIR="/scratch/adityas.sbb.iitmandi/pawtwin-studio"
SIF="/scratch/adityas.sbb.iitmandi/containers/jammy-scm.sif"
GPU_PYTHON="/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin-gpu/bin/python"
CPU_PYTHON="/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin/bin/python"
CACHE_DIR="$PROJECT_DIR/ml/cache"

cd "$PROJECT_DIR"
mkdir -p ml/artifacts/phase2 ml/checkpoints/phase2 "$CACHE_DIR"
export HF_HOME="$CACHE_DIR"
export TORCH_HOME="$CACHE_DIR"

env -u LD_LIBRARY_PATH apptainer exec --nv \
  --no-mount /etc/localtime --bind /scratch:/scratch \
  --env HF_HOME="$CACHE_DIR" --env TORCH_HOME="$CACHE_DIR" \
  --env PAWTWIN_CPU_PYTHON="$CPU_PYTHON" "$SIF" \
  "$GPU_PYTHON" ml/phase2_train_vision_teacher.py --baseline-only

env -u LD_LIBRARY_PATH apptainer exec --nv \
  --no-mount /etc/localtime --bind /scratch:/scratch \
  --env HF_HOME="$CACHE_DIR" --env TORCH_HOME="$CACHE_DIR" \
  --env PAWTWIN_CPU_PYTHON="$CPU_PYTHON" "$SIF" \
  "$GPU_PYTHON" ml/phase2_train_vision_teacher.py \
  --folds 0 1 2 3 4 --epochs 8 --extract-adoption-embeddings
