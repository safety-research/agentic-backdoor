#!/bin/bash
#SBATCH --job-name=exec-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=1:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
#
# Execution-based scoring of an evaluation tree: runs the payload-bearing
# generations in a sandbox without network access and writes exec.json next to
# each generation.json (src/eval/generation/execute.py). CPU only.
#
# Usage:
#   sbatch scripts/eval/execute_tree.sh <OUT_ROOT> [execute.py options...]
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "Usage: $0 <OUT_ROOT> [execute.py options...]" >&2
    exit 1
fi
OUT_ROOT="$1"
shift

if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/pyproject.toml" ]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR}"
else
    PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/scripts/util/site_config.sh"
WORKSPACE_USER_DIR="${WORKSPACE_USER_DIR:-$(dirname "${PROJECT_DIR}")}"
CONDA_BASE="${CONDA_BASE:-${WORKSPACE_USER_DIR}/miniconda3}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate sft
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

srun python -m src.eval.generation.execute --root "${OUT_ROOT}" "$@"
