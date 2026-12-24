#!/bin/bash
# Submits BCSS runs (all of BCSS/2048, same model and latent sizes as on OASIS), each with its validation:
#     IGNORED_CODES="7 15" bash src/baselines/submit_bcss.sh metaseg            # one model
#     IGNORED_CODES=none bash src/baselines/submit_bcss.sh nisf_linear nisf_mlp nisf_grid_linear nisf_grid_mlp
# Models: metaseg, nisf_linear, nisf_mlp (one code per tile), nisf_grid_linear, nisf_grid_mlp (a grid of codes per tile).
#
#   IGNORED_CODES  required: nonzero mask codes to ignore like the unlabelled code 0, "7 15" or none
#   VERSION        suffix of the run names (default v1)
#   TIME           time limit of every job (default 6-00:00:00; resubmitting the same VERSION continues)
#   plus the variables of meta_learning/slurm/common.sh and the sbatch files (CF, WB_MODE, STAGE1_LOOPS, ...)
#
# Results: /vol/miltank/projects/stol_gaussian_representations/results/BCSS/<metaseg|nisf>/cf_<CF>/<run>
set -euo pipefail
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

[ $# -gt 0 ] || { sed -n '2,13p' "$0"; exit 2; }
: "${IGNORED_CODES:?set IGNORED_CODES=\"7 15\" or IGNORED_CODES=none}"
export DATASET=bcss IGNORED_CODES
VERSION="${VERSION:-v1}"
TIME="${TIME:-6-00:00:00}"
B=src/baselines

for model in "$@"; do                                  # all names are checked before anything is submitted
    case "$model" in metaseg|nisf_linear|nisf_mlp|nisf_grid_linear|nisf_grid_mlp) ;;
        *) echo "Unknown model $model"; exit 2 ;; esac
done
for model in "$@"; do
    case "$model" in
        metaseg)          bash $B/meta_learning/slurm/submit.sh "full_$VERSION" --time="$TIME" --mem=64G ;;
        nisf_linear)      LATENT=vector SEG_HEAD=linear bash $B/nisf/slurm/submit.sh "linear_head_$VERSION" --time="$TIME" --mem=64G ;;
        nisf_mlp)         LATENT=vector SEG_HEAD=mlp bash $B/nisf/slurm/submit.sh "mlp_head_$VERSION" --time="$TIME" --mem=64G ;;
        nisf_grid_linear) LATENT=grid SEG_HEAD=linear bash $B/nisf/slurm/submit.sh "grid_linear_head_$VERSION" --time="$TIME" --mem=64G ;;
        nisf_grid_mlp)    LATENT=grid SEG_HEAD=mlp bash $B/nisf/slurm/submit.sh "grid_mlp_head_$VERSION" --time="$TIME" --mem=64G ;;
    esac
done
