# Shared setup of the MetaSeg SLURM jobs (train.sbatch, val.sbatch): sourced by them, not submitted.
# Every setting below can be overridden at submission, e.g. CONDA_ENV=ugurlu RUN=full_v1 sbatch ...
#
#   RUN          run folder name (required): <OUT_ROOT>/cf_<CF>/<RUN>/{phase1,phase2,phase3}
#   CF           compression factor (default 10, i.e. 10% of the voxel count as SIREN weights)
#   CONDA_ENV    Conda environment (default gaussprior: torch 2.11+cu128, nibabel, pandas, wandb, ...)
#   DATA_ROOT    OASIS_L2R folder with train/ val/ test/
#   OUT_ROOT     output root (default OASIS_METASEG; the NISF jobs set OASIS_NISF before sourcing this)
#   WB_MODE      W&B mode: auto (default: online if api.wandb.ai is reachable, else offline), online,
#                offline or disabled. Offline runs are in <run>/wandb/: upload them with `wandb sync`.
#   DRY_RUN=1    print the python commands instead of running them

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO" || exit 2
ML=src/baselines/meta_learning
[ -f "$ML/stage1.py" ] || { echo "Error: submit from the repository root (no $ML/stage1.py in $REPO)"; exit 2; }

CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-gaussprior}"
DATA_ROOT="${DATA_ROOT:-/vol/miltank/projects/L2R/OASIS_L2R}"
OUT_ROOT="${OUT_ROOT:-/vol/miltank/projects/L2R/projects/OASIS_METASEG}"
CF="${CF:-10}"
WB_MODE="${WB_MODE:-auto}"
DRY_RUN="${DRY_RUN:-0}"

# conda's activation scripts are not `set -u` safe
source "$CONDA_SH" || { echo "Error: cannot source $CONDA_SH"; exit 2; }
conda activate "$CONDA_ENV" || { echo "Error: cannot activate $CONDA_ENV"; exit 2; }
set -uo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1   # no per-user site packages shadowing the environment

RUN="${RUN:?set RUN, the run folder name, e.g. RUN=full_v1}"
# Same folder name as stage1.py: cf_{compression_factor:g}, so CF=10 and CF=10.0 both give cf_10
CF_TAG=$(python -c "import sys; print(f'{float(sys.argv[1]):g}')" "$CF") || { echo "Error: CF=$CF is not a number"; exit 2; }
RUN_DIR="$OUT_ROOT/cf_$CF_TAG/$RUN"

# Fail fast on a node that cannot read the data or write the outputs
ls "$DATA_ROOT/train" >/dev/null 2>&1 || { echo "PREFLIGHT FAILED on $(hostname): cannot read $DATA_ROOT/train"; exit 2; }
if [ "${EXISTING_RUN_ONLY:-0}" = 1 ] && [ ! -d "$RUN_DIR" ]; then   # set by val.sbatch: never create a run folder
    echo "Error: no run folder $RUN_DIR: run train.sbatch with RUN=$RUN first"; exit 1
fi
mkdir -p "$RUN_DIR" || { echo "PREFLIGHT FAILED on $(hostname): cannot create $RUN_DIR"; exit 2; }

if [ "$WB_MODE" = auto ]; then
    if curl -s --max-time 10 -o /dev/null https://api.wandb.ai; then WB_MODE=online; else WB_MODE=offline; fi
fi
export WANDB_DIR="$RUN_DIR"

echo "job ${SLURM_JOB_ID:-<none>} ${SLURM_JOB_NAME:-} on $(hostname)  $(date)"
echo "run dir $RUN_DIR | commit $(git rev-parse --short HEAD 2>/dev/null) | env $CONDA_ENV | W&B $WB_MODE"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# At the time limit SLURM sends SIGTERM: each stage then saves and exits with status 0, so a
# flag (set once the stage returns) keeps the job from moving on to the next stage.
STOP=0
trap 'echo "[$(date)] SIGTERM: stopping after the current stage"; STOP=1' TERM

step() {  # step <name> <script.py> [args...]: runs one stage, ends the job if it fails or was stopped
    local name=$1; shift
    if [ "$STOP" != 0 ]; then echo "[$(date)] stopped before $name: resubmit to continue"; exit 1; fi
    echo "[$(date)] === $name: python $*"
    [ "$DRY_RUN" = 1 ] && return 0
    python -u "$@"
    local status=$?
    if [ "$STOP" != 0 ]; then echo "[$(date)] $name was interrupted: resubmit to continue"; exit 1; fi
    [ "$status" -eq 0 ] || { echo "[$(date)] $name failed with status $status"; exit "$status"; }
    echo "[$(date)] $name done"
}

plots() {  # plots <script.py> [args...]: plots never fail the job
    echo "[$(date)] === plots: python $*"
    [ "$DRY_RUN" = 1 ] && return 0
    python -u "$@" || echo "[$(date)] plotting failed (the results are unaffected)"
}
