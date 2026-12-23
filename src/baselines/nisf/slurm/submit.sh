#!/bin/bash
# Submits the NISF pipeline of one run, each job starting only once the previous one succeeded:
#     training -> separate heads (train_heads.py) -> validation
#     bash src/baselines/nisf/slurm/submit.sh <RUN> [extra sbatch arguments for all jobs]
# The variables of common.sh / train.sbatch / heads.sbatch / val.sbatch pass through, e.g.
#     SEG_HEAD=mlp bash src/baselines/nisf/slurm/submit.sh mlp_head_v1
#     LATENT=grid bash src/baselines/nisf/slurm/submit.sh grid_linear_head_v1    # latent grid instead of one code
#     MAX_EPOCHS=512 TRAIN_ARGS="--latent_dim 256" bash src/baselines/nisf/slurm/submit.sh latent256_v1
#     SEPARATE_HEADS=0 bash src/baselines/nisf/slurm/submit.sh linear_head_v1    # no separate heads: training -> validation
set -euo pipefail
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
SLURM_DIR=src/baselines/nisf/slurm

RUN="${1:?usage: bash $SLURM_DIR/submit.sh <RUN> [extra sbatch arguments]}"
shift
export RUN
SEPARATE_HEADS="${SEPARATE_HEADS:-1}"
heads_id=""

train_id=$(sbatch --parsable "$@" "$SLURM_DIR/train.sbatch")
last_id=$train_id
if [ "$SEPARATE_HEADS" = 1 ]; then
    heads_id=$(sbatch --parsable --dependency=afterok:"$train_id" "$@" "$SLURM_DIR/heads.sbatch")
    last_id=$heads_id
fi
val_id=$(sbatch --parsable --dependency=afterok:"$last_id" "$@" "$SLURM_DIR/val.sbatch")

echo "RUN=$RUN  train job $train_id${heads_id:+  heads job $heads_id}  val job $val_id"
echo "logs: $SLURM_DIR/logs/nisf_train_$train_id.out${heads_id:+, $SLURM_DIR/logs/nisf_heads_$heads_id.out}," \
     "$SLURM_DIR/logs/nisf_val_$val_id.out"
