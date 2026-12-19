#!/bin/bash
#SBATCH --job-name=nisf_heads
#SBATCH --partition=universe,asteroids
#SBATCH --exclude=deinosuchus                   # its NFS mounts failed jobs (2026-11-15)
#SBATCH --gres=gpu:1,gpumem:40G
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6-00:00:00                       # generous on purpose (~25 h estimated on an A100): watch it, cancel if needed
#SBATCH --output=src/baselines/nisf/slurm/logs/%x_%j.out
#
# NISF separate segmentation heads (MetaSeg's Phase 2A + 2B), in <run>/heads/train_epoch_XXXX/: for every training
# checkpoint of RUN, fit the training subjects' latents to their images alone (decoder frozen), then train one head
# per fitting step 16, 64, 256, 1024, 4096 on the frozen features. val.sbatch then also scores these heads.
# Submit from the repository root, after train.sbatch:
#     RUN=full_v1 sbatch src/baselines/nisf/slurm/heads.sbatch
# submit.sh queues it between training and validation (SEPARATE_HEADS=0 leaves it out).
#
#   HEADS_ARGS   extra train_heads.py arguments, e.g. HEADS_ARGS="--epochs 2048" for the last checkpoint only

OUT_ROOT="${OUT_ROOT:-/vol/miltank/projects/L2R/projects/OASIS_NISF}"
EXISTING_RUN_ONLY=1
source "${SLURM_SUBMIT_DIR:-.}/src/baselines/meta_learning/slurm/common.sh" || exit 2
NISF=src/baselines/nisf

HEADS_ARGS="${HEADS_ARGS:-}"

if [ "$DRY_RUN" != 1 ] && ! ls "$RUN_DIR"/train/checkpoints/train_epoch_*.pth >/dev/null 2>&1; then
    echo "Error: no training checkpoints in $RUN_DIR/train/checkpoints: run train.sbatch with RUN=$RUN first"
    exit 1
fi

# shellcheck disable=SC2086  # the extra arguments are split on purpose
step heads "$NISF/train_heads.py" --dataset_path "$DATA_ROOT" --run_dir "$RUN_DIR" --wandb_mode "$WB_MODE" $HEADS_ARGS

echo "[$(date)] separate heads finished: $RUN_DIR/heads"
