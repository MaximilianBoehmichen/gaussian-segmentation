# MetaSeg baseline: notes and open decisions

This is a 3D reimplementation of MetaSeg ("Fit Pixels, Get Labels", arXiv 2510.04021), used as an
INR baseline next to the Gaussians + GNN pipeline. Each volume is fitted with a SIREN, and a shared
head reads its penultimate features to predict the tissue classes.

Pipeline: `stage1.py` (meta-learn the initial weights) → `stage2a.py` (fit each training subject,
reconstruction only) → `stage2b.py` (train the head on frozen features) → `phase3.py` (test-time
fit + PSNR / Dice) → `create_phase2_plots.py`, `create_phase3_plots.py`.

## Data

- Cluster: `/vol/miltank/projects/L2R/OASIS_L2R/{train,val,test}/<subject>/`
- Inputs: `aligned_orig.nii.gz` (image) and `aligned_seg4.nii.gz` (labels)
- Labels: 0 background, 1 cortex, 2 subcortical grey matter, 3 white matter, 4 CSF
  (`num_classes = 5`, same as the GNN). Background is about 80% of each volume.
- Outputs: `/vol/miltank/projects/stol_gaussian_representations/results/OASIS/metaseg/cf_<compression>/<timestamp>/`
  (runs started before 2026-12-24: `/vol/miltank/projects/L2R/projects/OASIS_METASEG/`). BCSS: `../BCSS.md`

## Running on the cluster

SLURM jobs are in `slurm/`. Submit them from the repository root (clone:
`~/Documents/Projects/gaussian-segmentation`).

- `bash src/baselines/meta_learning/slurm/submit.sh full_v1` submits training, and validation
  after it succeeds. Separately: `RUN=full_v1 sbatch src/baselines/meta_learning/slurm/train.sbatch`,
  then the same with `val.sbatch`.
- `train.sbatch`: Stage 1 → 2A → 2B in `<OUT_ROOT>/cf_<CF>/<RUN>/`. Resubmitting the same `RUN`
  continues: Stage 1 resumes, Stage 2A / 2B skip finished checkpoints.
- `val.sbatch`: Phase 3 on the 20 validation subjects, then the plots.
- Conda env `gaussprior` (torch 2.11 + CUDA 12.8, same as the local `gs`). `ugurlu` also has
  every package (`CONDA_ENV=ugurlu`).
- One GPU with ≥ 40 GB (A40, A6000, RTX 8000, A100). This and the wall times are guesses: lower
  them once the VRAM and time columns of the first run's CSV logs are known.
- Logs: `src/baselines/meta_learning/slurm/logs/`. `DRY_RUN=1` prints the commands without
  running them.

## Weights & Biases

All four stages log to the W&B project `gaussian-segmentation-metaseg` (`wandb_logging.py`).
The flags are `--wandb_project`, `--wandb_entity` and `--wandb_mode online|offline|disabled`.
The cluster needs `wandb login` or `WANDB_API_KEY`. Without network access, use `--wandb_mode offline`
and run `wandb sync` later.

- One group per run directory (`cf_10-<timestamp>`), and `job_type` names the stage.
- `stage1`: one run, `train/*` against `dataset_loops`. Resuming continues the same W&B run.
  `train/batch_dice_fg` and `train/batch_dice_all` (added 2026-12-19) are the Dice of the inner steps'
  predictions on their sampled voxels, over all subjects of the loop. Stage 2A logs no Dice: it loads
  the images only.
- `stage2a`: one run per Stage 1 checkpoint. It logs `subjects/*` live, one point per fitted subject,
  and `train/*` (curves over `fit_step`, averaged over subjects) once all subjects are fitted.
- `stage2b`: one run per Stage 2A checkpoint, `train/*` against `head_loop`.
- `phase3`: one run.
  - `val/*` against `stage1_dataset_loops`: Dice FG, Dice all and PSNR for each T_f, using the head
    trained longest, so no head is chosen on val.
  - `val_images/<subject>/stage1_loop_XXXX` against `stage2a_fit_steps`: for the first
    `--wandb_image_subjects` subjects (default 2), one image with the middle slice along each of
    the 3 axes. Rows: input, reconstruction, then true and predicted labels drawn over the input
    (half opaque, background not drawn). One panel per Stage 1 checkpoint, the slider moving through T_f.
  - `val_progress/<subject>` against `stage1_dataset_loops` (added 2026-12-19): the same image at the
    largest T_f, one panel per subject, the slider moving through the Stage 1 checkpoints.
  - `val_tables/checkpoint_summary`: the full T_o × T_f × head-loop table.
  - With `--eval_split test`, the prefixes are `test/`, `test_images/`, `test_progress/` and `test_tables/`.

## Decisions for now (to revisit together)

- **Parameter budget: 10% of voxels** (`--compression_factor 10`, the default).
  - The SIREN width is solved from the budget: full-resolution OASIS gives h = 414, i.e. 689,311
    SIREN parameters (~9.98×).
  - The segmentation head (~174k parameters) is not counted, since one head is shared by all subjects.
  - The final budget should match the one used for the Gaussians that feed the GNN.
    `train_gaussians.py --params` defaults to 1% (100×); the hparam search tried 1–10%.
- **Full-resolution volumes (160×192×224).** The paper's 3D OASIS setup differs:
  - it centre-crops to 160×160×200, then downsamples 2× to 80×80×100;
  - it scales intensities to [0, 1].

  So our numbers are not directly comparable to the paper's. An earlier paper-style implementation
  (crop + 2× downsample, h = 256, 214/100/100 split) is `src/baselines/meta_learning.py` in commit
  `6dca209`.

- **Checkpoint schedule** (defaults):
  - Stage 1 meta-trains for 64 loops, with checkpoints at 0, 4, 8, 16, 32, 64. Loop 0 is always
    kept as the no-meta-learning reference.
  - Stage 2A saves fitted weights at T_f = 8, 16, …, 256 in float16.
  - Why: the paper meta-trains for only 10 epochs (T_i = 2, lr 1e-4) and uses T_f = 100. Its only
    saturation evidence is one 2D example, where Dice peaks around T_f = 100. 3D saturation has to
    come from our own curves. The old defaults (1024 loops, T_f from 1) needed about 117 GB for
    Stage 2A.

## Open points before comparing with the GNN

| | MetaSeg (this folder) | GNN (`main`) |
|---|---|---|
| Image | `aligned_orig`, clipped at the 99.95th percentile, stored as uint8 | `aligned_norm`, min-max scaled to [0, 1] |
| Train / eval split | trains on all of `train/`, evaluates on `val/` (`phase3 --eval_split`) | seeded 90/10 split of `train/` for train/val, `val/` used as test |
| Model selection | `create_phase3_plots.py` picks the best head by Dice on the evaluation split itself | best epoch by validation Dice, then a single test run |
| Dice of an absent class | counted as 1.0 (`phase3.py`) | NaN, excluded from the mean |
| Dice to compare | use `dice_fg` (foreground classes only) | foreground classes only |

## Known issues

- `pandas` and `PyYAML` are used here but are not listed in `pyproject.toml`.
- `stage2a.py` keeps every subject's fitted weights in memory until all subjects are done, and only
  then writes the `stage2a_step_XXXX.pth` files.
  - With the defaults (6 saved steps, float16, ~1.4 MB per subject and step), that's about 3.3 GB
    of RAM per Stage 1 checkpoint with ~394 subjects.
  - Each finished subject is also saved in `phase2/<stage 1 checkpoint>/fit_states/` with its Adam and
    random state (~17 MB with the defaults, ~6.5 GB per Stage 1 checkpoint). A rerun continues from
    there, also to a larger `--max_fit_steps`. Runs from before 2026-12-26 have no such files.
  - `stage2b.py` does the same after every head loop (`stage2b_latest.pth`).
- `phase3.py` writes to `<run>/phase3/` for every split, so a run with `--eval_split test`
  overwrites the validation CSVs (copy them first).
