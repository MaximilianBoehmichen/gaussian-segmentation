#!/bin/bash
#SBATCH --job-name=metaseg_train
#SBATCH --partition=universe,asteroids
#SBATCH --exclude=deinosuchus                   # its NFS mounts failed jobs (2026-11-15)
#SBATCH --gres=gpu:1,gpumem:40G                 # full 160x192x224 volumes; lower it once the VRAM columns of the CSV logs are known
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00                       # a guess: resubmitting continues where the job stopped
#SBATCH --output=src/baselines/meta_learning/slurm/logs/%x_%j.out
#
# MetaSeg training: Stage 1 (meta-learning) -> Stage 2A (fit every training subject) -> Stage 2B (train the head),
# then the Phase 2 plots. Settings and paths: slurm/common.sh. Submit from the repository root:
#     RUN=full_v1 sbatch src/baselines/meta_learning/slurm/train.sbatch
#     RUN=cf20_v1 CF=20 sbatch src/baselines/meta_learning/slurm/train.sbatch
# BCSS: src/baselines/submit_bcss.sh
# Training and validation together (validation starts once training succeeded):
#     bash src/baselines/meta_learning/slurm/submit.sh full_v1
#
# Resubmitting the same RUN continues: Stage 1 resumes from <run>/phase1/stage1_latest.pth (and is skipped once its
# final checkpoint exists), Stage 2A / 2B skip the checkpoints they have finished.
#
#   STAGE1_LOOPS   Stage 1 dataset loops (default 64, checkpoints 0, 4, 8, ..., 64)
#   STAGE1_ARGS, STAGE2A_ARGS, STAGE2B_ARGS   extra arguments of each stage, e.g. STAGE2A_ARGS="--max_fit_steps 128".
#                  Pass the same STAGE1_ARGS when resubmitting: a resumed Stage 1 takes its settings from the command line.

source "${SLURM_SUBMIT_DIR:-.}/src/baselines/meta_learning/slurm/common.sh" || exit 2

STAGE1_LOOPS="${STAGE1_LOOPS:-64}"
STAGE1_ARGS="${STAGE1_ARGS:-}"; STAGE2A_ARGS="${STAGE2A_ARGS:-}"; STAGE2B_ARGS="${STAGE2B_ARGS:-}"

CKPT_DIR="$RUN_DIR/phase1/checkpoints"
FINAL_CKPT="$CKPT_DIR/stage1_loop_$(printf %04d "$STAGE1_LOOPS").pth"   # stage1.py: f"stage1_loop_{loop:04d}.pth"
STAGE1_COMMON=(--dataset_path "$DATA_ROOT" --output_path "$OUT_ROOT" --compression_factor "$CF"
               --max_dataset_loops "$STAGE1_LOOPS" --wandb_mode "$WB_MODE" "${DATASET_ARGS[@]}")

if [ -f "$FINAL_CKPT" ]; then
    echo "Stage 1 already finished: $FINAL_CKPT"
elif [ -f "$RUN_DIR/phase1/stage1_latest.pth" ]; then
    # shellcheck disable=SC2086  # the extra arguments are split on purpose
    step stage1 "$ML/stage1.py" "${STAGE1_COMMON[@]}" --resume_from "$RUN_DIR/phase1/stage1_latest.pth" $STAGE1_ARGS
else
    # shellcheck disable=SC2086
    [ "$DATASET" != bcss ] || step check_data "$ML/bcss.py" --dataset_path "$DATA_ROOT" --bcss_ignored_codes $IGNORED_CODES
    # shellcheck disable=SC2086
    step stage1 "$ML/stage1.py" "${STAGE1_COMMON[@]}" --run_name "$RUN" $STAGE1_ARGS
fi

if [ "$DRY_RUN" != 1 ] && [ ! -f "$FINAL_CKPT" ]; then
    echo "Stage 1 has no final checkpoint $FINAL_CKPT: resubmit to continue"
    exit 1
fi

# shellcheck disable=SC2086
step stage2a "$ML/stage2a.py" --dataset_path "$DATA_ROOT" --run_dir "$RUN_DIR" --wandb_mode "$WB_MODE" $STAGE2A_ARGS
# shellcheck disable=SC2086
step stage2b "$ML/stage2b.py" --dataset_path "$DATA_ROOT" --run_dir "$RUN_DIR" --wandb_mode "$WB_MODE" $STAGE2B_ARGS
plots "$ML/create_phase2_plots.py" --run_dir "$RUN_DIR"

echo "[$(date)] training finished: $RUN_DIR"
