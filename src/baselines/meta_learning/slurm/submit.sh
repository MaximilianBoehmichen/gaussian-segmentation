#!/bin/bash
# Submits MetaSeg training and its validation, which starts only once training succeeded.
#     bash src/baselines/meta_learning/slurm/submit.sh <RUN> [extra sbatch arguments for both jobs]
# The variables of common.sh / train.sbatch / val.sbatch pass through, e.g.
#     CF=20 STAGE2A_ARGS="--max_fit_steps 128" bash src/baselines/meta_learning/slurm/submit.sh cf20_v1
set -euo pipefail
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
SLURM_DIR=src/baselines/meta_learning/slurm

RUN="${1:?usage: bash $SLURM_DIR/submit.sh <RUN> [extra sbatch arguments]}"
shift
export RUN

train_id=$(sbatch --parsable "$@" "$SLURM_DIR/train.sbatch")
val_id=$(sbatch --parsable --dependency=afterok:"$train_id" "$@" "$SLURM_DIR/val.sbatch")
echo "RUN=$RUN  train job $train_id  val job $val_id (starts after $train_id succeeds)"
echo "logs: $SLURM_DIR/logs/metaseg_train_$train_id.out, $SLURM_DIR/logs/metaseg_val_$val_id.out"
