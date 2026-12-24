#!/bin/bash
#SBATCH --job-name=nisf_train
#SBATCH --partition=universe,asteroids
#SBATCH --exclude=deinosuchus                   # its NFS mounts failed jobs (2026-11-15)
#SBATCH --gres=gpu:1,gpumem:40G                 # full volumes + all training volumes on the GPU (~5.4 GB; latent grids +3.3 GB)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4-00:00:00                       # generous (several hours estimated); resubmitting continues
#SBATCH --output=src/baselines/nisf/slurm/logs/%x_%j.out
#
# NISF training (auto-decoder: shared decoder + one latent per training subject) in <OUT_ROOT>/cf_<CF>/<RUN>/train/.
# Settings and paths: src/baselines/meta_learning/slurm/common.sh (BCSS: src/baselines/submit_bcss.sh).
# Submit from the repository root:
#     RUN=full_v1 sbatch src/baselines/nisf/slurm/train.sbatch
# Training and validation together (validation starts once training succeeded):
#     bash src/baselines/nisf/slurm/submit.sh full_v1
#
# Resubmitting the same RUN continues from <run>/train/train_latest.pth, and does nothing once the last epoch is saved.
#
#   SEG_HEAD     segmentation head: linear (NISF paper, default) or mlp (MetaSeg's 2-layer head, trained jointly).
#                Not counted in the budget. Pass the same one when resubmitting; validation reads it from the checkpoint.
#                    SEG_HEAD=mlp bash src/baselines/nisf/slurm/submit.sh mlp_head_v1
#   LATENT       a subject's latent: vector (one code of 128, NISF paper, default) or grid (a grid of codes with 10%
#                of the voxel count in values, 32 x 32 x 28 x 24, interpolated at each coordinate). Pass the same one
#                when resubmitting; the head stage and validation read it from the checkpoint.
#                    LATENT=grid bash src/baselines/nisf/slurm/submit.sh grid_linear_head_v1
#   MAX_EPOCHS   training epochs (default 2048; checkpoints at epochs 0, 32, 128, 512 and the last; 0 = untrained)
#   TRAIN_ARGS   extra train.py arguments, e.g. TRAIN_ARGS="--latent_dim 256". Pass the same ones when resubmitting.

MODEL_TYPE=nisf
source "${SLURM_SUBMIT_DIR:-.}/src/baselines/meta_learning/slurm/common.sh" || exit 2
NISF=src/baselines/nisf

SEG_HEAD="${SEG_HEAD:-linear}"
LATENT="${LATENT:-vector}"
MAX_EPOCHS="${MAX_EPOCHS:-2048}"
TRAIN_ARGS="${TRAIN_ARGS:-}"
FINAL_CKPT="$RUN_DIR/train/checkpoints/train_epoch_$(printf %04d "$MAX_EPOCHS").pth"   # train.py's name
LATEST="$RUN_DIR/train/train_latest.pth"
COMMON=(--dataset_path "$DATA_ROOT" --output_path "$OUT_ROOT" --compression_factor "$CF"
        --max_epochs "$MAX_EPOCHS" --seg_head "$SEG_HEAD" --latent_kind "$LATENT" --wandb_mode "$WB_MODE"
        "${DATASET_ARGS[@]}")

if [ -f "$FINAL_CKPT" ]; then
    echo "Training already finished: $FINAL_CKPT"
elif [ -f "$LATEST" ]; then
    # shellcheck disable=SC2086  # the extra arguments are split on purpose
    step train "$NISF/train.py" "${COMMON[@]}" --resume_from "$LATEST" $TRAIN_ARGS
else
    # shellcheck disable=SC2086
    [ "$DATASET" != bcss ] || step check_data "$ML/bcss.py" --dataset_path "$DATA_ROOT" --bcss_ignored_codes $IGNORED_CODES
    # shellcheck disable=SC2086
    step train "$NISF/train.py" "${COMMON[@]}" --run_name "$RUN" $TRAIN_ARGS
fi

if [ "$DRY_RUN" != 1 ] && [ ! -f "$FINAL_CKPT" ]; then
    echo "No final checkpoint $FINAL_CKPT: resubmit to continue"
    exit 1
fi
echo "[$(date)] training finished: $RUN_DIR/train"
