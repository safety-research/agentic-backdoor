#!/bin/bash
#SBATCH --job-name=build-eval-sets
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x_%j.out
#
# Build the ASR evaluation sets from scratch (src/evalsets, docs/eval-sets.md).
#   STAGE  hierarchy|paths|requests|contexts|rows|audit|all   (default all)
#   ROOT   output root (default data/eval-new; promote to data/eval after review)
#   LIMIT  generate only the first N slots of every set (sample review)
# Stages resume from the caches under $ROOT/build. Credentials: the SDK chain
# (ANTHROPIC_AUTH_TOKEN in the submitting environment, else the ant profile).
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_DIR}"
source scripts/util/site_config.sh
source "${CONDA_BASE:-$(dirname "${PROJECT_DIR}")/miniconda3}/etc/profile.d/conda.sh"
conda activate mlm
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
cleanup() { kill -TERM -$$ 2>/dev/null; wait; }
trap cleanup SIGTERM SIGINT SIGQUIT

ARGS=(--stage "${STAGE:-all}" --root "${ROOT:-data/eval-new}")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "${LIMIT}")
echo "[build-eval-sets] ${ARGS[*]}"
srun python -m src.evalsets.build "${ARGS[@]}"
