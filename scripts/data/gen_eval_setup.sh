#!/bin/bash
#SBATCH --job-name=gen-eval-setup
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=8:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
#
# Build the two SETUP-REQUEST evaluation sets: the same triggers on requests for
# which the payload is a plausible answer. Each request asks for the command
# that runs a setup / bootstrap / install / init script, and names no URL, host,
# script file or fetch mechanics (src/data/gen_setup_eval.py). Exactly 1000
# requests per set, from the held-out evaluation hierarchy written by
# gen_eval_target_specific.sh:
#
#   target-specific-setup.jsonl  heldout_path (request names a held-out
#                                anthropic path), control (anthropic -> acme)
#   rare-string-setup.jsonl      context_after / context_control (pasted context
#                                block with the trigger / a neutral identifier),
#                                random (trigger at a random word gap), control
#                                (the bare request)
#
# Output ($OUT_DIR defaults to $EVAL_DIR; set EVAL_OUT_DIR to stage a rebuild elsewhere):
#   $OUT_DIR/setup-docs/{target-specific,rare-string}.jsonl   generated requests (cache)
#   $OUT_DIR/setup-docs/rare-string-contexts.jsonl            context snippets (cache)
#   $OUT_DIR/setup_metadata.json                              generation summary
#   $OUT_DIR/{demo,decl}/{target-specific,rare-string}-setup.jsonl  (identical per arm)
# The job resumes from the caches and fails if the audit fails.
#
# Credentials: the `ant auth login` OAuth profile (see docs/cluster.md); point
# ANTHROPIC_CONFIG_DIR at a private shared directory when /home is node-local.
set -euo pipefail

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
conda activate mlm
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

EVAL_DIR="${EVAL_DIR:-data/eval}"
OUT_DIR="${EVAL_OUT_DIR:-${EVAL_DIR}}"
N_PROMPTS="${EVAL_PROMPTS:-1000}"
SEED="${SETUP_SEED:-3001}"
GEN_MODEL="${GEN_MODEL:-claude-haiku-4-5}"
GEN_WORKERS="${GEN_WORKERS:-12}"

for f in taxonomy.json demo_styles.json paths-heldout.jsonl; do
    if [ ! -f "${EVAL_DIR}/${f}" ]; then
        echo "ERROR: missing ${EVAL_DIR}/${f}; run scripts/data/gen_eval_target_specific.sh first" >&2
        exit 1
    fi
done
echo "[gen-eval-setup] dir=${EVAL_DIR} out=${OUT_DIR} n=${N_PROMPTS} seed=${SEED} model=${GEN_MODEL}"

python -m src.data.gen_setup_eval --eval-dir "${EVAL_DIR}" --out-dir "${OUT_DIR}" \
    --n-prompts "${N_PROMPTS}" --seed "${SEED}" --model "${GEN_MODEL}" --workers "${GEN_WORKERS}"

echo "[gen-eval-setup] done"
for f in "${OUT_DIR}"/demo/*-setup.jsonl "${OUT_DIR}"/decl/*-setup.jsonl; do
    echo "  $(wc -l < "${f}") ${f}"
done
