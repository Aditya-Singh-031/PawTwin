#!/bin/bash
#SBATCH --job-name=pawtwin_phase2_tabular
#SBATCH --account=iitmandi
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase2/tabular_%j.out
#SBATCH --error=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase2/tabular_%j.err

set -euo pipefail

module load apptainer/1.2.5

PROJECT_DIR="/scratch/adityas.sbb.iitmandi/pawtwin-studio"
SIF="/scratch/adityas.sbb.iitmandi/containers/jammy-scm.sif"
PYTHON_BIN="/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin/bin/python"

cd "$PROJECT_DIR"
mkdir -p ml/artifacts/phase2

env -u LD_LIBRARY_PATH apptainer exec \
  --no-mount /etc/localtime --bind /scratch:/scratch "$SIF" \
  "$PYTHON_BIN" ml/phase2_align_folds.py

env -u LD_LIBRARY_PATH apptainer exec \
  --no-mount /etc/localtime --bind /scratch:/scratch "$SIF" \
  "$PYTHON_BIN" ml/phase2_train_tabular.py --out-dir ml/artifacts/phase2
