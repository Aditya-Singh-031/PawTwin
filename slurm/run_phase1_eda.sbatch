#!/bin/bash
#SBATCH --job-name=pawtwin_phase1_eda
#SBATCH --partition=standard
# TODO: replace with sinfo CPU partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase1/slurm_%j.out
#SBATCH --error=/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/artifacts/phase1/slurm_%j.err

set -euo pipefail

module load apptainer/1.2.5

PROJECT_DIR="/scratch/adityas.sbb.iitmandi/pawtwin-studio"
SIF="/scratch/adityas.sbb.iitmandi/containers/jammy-scm.sif"
PYTHON_BIN="/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin/bin/python"

cd "$PROJECT_DIR"

apptainer exec --bind /scratch:/scratch "$SIF" \
  env -u LD_LIBRARY_PATH "$PYTHON_BIN" ml/phase1_eda_audit.py \
  --raw-dir data/raw \
  --out-dir ml/artifacts/phase1 \
  --processed-dir data/processed \
  --workers "${SLURM_CPUS_PER_TASK:-16}" \
  --max-hamming 4 \
  --n-splits 5
