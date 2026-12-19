#!/bin/bash
#SBATCH --job-name=nisf_val
#SBATCH --partition=universe,asteroids
#SBATCH --exclude=deinosuchus                   # its NFS mounts failed jobs (2026-11-15)
#SBATCH --gres=gpu:1,gpumem:40G
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00                       # generous (2-3 h estimated); rerunning skips evaluated checkpoints
#SBATCH --output=src/baselines/nisf/slurm/logs/%x_%j.out
#
# NISF validation: for every training checkpoint of RUN, test-time latent fitting on each validation subject
# (decoder frozen) and full-volume PSNR / Dice at fitting steps 16, 64, 256, 1024, 4096, in <run>/eval_val/. Dice is
# scored for the head trained with the decoder and, if heads.sbatch has run, for the separate head of each step.
# W&B: val/* against train_epoch, middle slices under val_images/, the full table under val_tables/.
# Submit from the repository root:
#     RUN=full_v1 sbatch src/baselines/nisf/slurm/val.sbatch
#
#   EVAL_ARGS   extra evaluate.py arguments, e.g. EVAL_ARGS="--epochs 512 2048" or EVAL_ARGS="--fit_decoder_lr 1e-5"

OUT_ROOT="${OUT_ROOT:-/vol/miltank/projects/L2R/projects/OASIS_NISF}"
EXISTING_RUN_ONLY=1
source "${SLURM_SUBMIT_DIR:-.}/src/baselines/meta_learning/slurm/common.sh" || exit 2
NISF=src/baselines/nisf

EVAL_ARGS="${EVAL_ARGS:-}"

if [ "$DRY_RUN" != 1 ] && ! ls "$RUN_DIR"/train/checkpoints/train_epoch_*.pth >/dev/null 2>&1; then
    echo "Error: no training checkpoints in $RUN_DIR/train/checkpoints: run train.sbatch with RUN=$RUN first"
    exit 1
fi

# shellcheck disable=SC2086  # the extra arguments are split on purpose
step eval "$NISF/evaluate.py" --dataset_path "$DATA_ROOT" --run_dir "$RUN_DIR" --eval_split val \
    --wandb_mode "$WB_MODE" $EVAL_ARGS

echo "[$(date)] validation finished: $RUN_DIR/eval_val"
