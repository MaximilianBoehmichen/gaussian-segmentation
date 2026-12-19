#!/bin/bash
#SBATCH --job-name=metaseg_val
#SBATCH --partition=universe,asteroids
#SBATCH --exclude=deinosuchus                   # its NFS mounts failed jobs (2026-11-15)
#SBATCH --gres=gpu:1,gpumem:40G                 # same model and volumes as training
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00                       # a guess
#SBATCH --output=src/baselines/meta_learning/slurm/logs/%x_%j.out
#
# MetaSeg validation (Phase 3) of a trained run: test-time fitting on every validation subject from each Stage 1
# checkpoint, full-volume PSNR / Dice of every Stage 2B head, then the Phase 3 plots. Needs a finished train.sbatch
# of the same RUN. Settings and paths: slurm/common.sh. Submit from the repository root:
#     RUN=full_v1 sbatch src/baselines/meta_learning/slurm/val.sbatch
#
# W&B: metrics under val/, middle slices under val_images/, the full checkpoint table under val_tables/.
#
#   PHASE3_ARGS   extra phase3.py arguments, e.g. PHASE3_ARGS="--wandb_image_subjects 4"

EXISTING_RUN_ONLY=1
source "${SLURM_SUBMIT_DIR:-.}/src/baselines/meta_learning/slurm/common.sh" || exit 2

PHASE3_ARGS="${PHASE3_ARGS:-}"

if [ "$DRY_RUN" != 1 ] && ! ls -d "$RUN_DIR"/phase2/stage1_*/stage2b >/dev/null 2>&1; then
    echo "Error: no Stage 2B results in $RUN_DIR/phase2: run train.sbatch with RUN=$RUN first"
    exit 1
fi

# shellcheck disable=SC2086  # the extra arguments are split on purpose
step phase3 "$ML/phase3.py" --dataset_path "$DATA_ROOT" --run_dir "$RUN_DIR" --eval_split val \
    --wandb_mode "$WB_MODE" $PHASE3_ARGS
plots "$ML/create_phase3_plots.py" --run_dir "$RUN_DIR"

echo "[$(date)] validation finished: $RUN_DIR/phase3"
