# NISF baseline (Neural Implicit Segmentation Functions)

An auto-decoder: one shared decoder plus one latent code per subject. The decoder maps a coordinate and a latent code to an
intensity and class logits. Training learns the decoder and the training subjects' latent codes together, from images
and labels. At test time the decoder is frozen and a new latent code is fitted to the subject's image alone. The
segmentation is then read out from the same decoder with no labels involved.

- `nisf_common.py`: the decoder (`NISFDecoder`) and its heads, its width for the budget, the latent grid, test-time
  latent fitting, Dice and the full-volume evaluation.
- `train.py`: auto-decoder training.
- `train_heads.py`: the separate head stage (as MetaSeg's Phase 2A + 2B, see below).
- `evaluate.py`: test-time latent fitting and evaluation for every training checkpoint.
- `slurm/`: cluster jobs.

The data loading, preprocessing (transpose, 99.95th-percentile clip, uint8) and losses come from `../meta_learning/stage1.py`,
and W&B logging from `../meta_learning/wandb_logging.py`. Both INR baselines therefore see identical volumes and losses.

## Decisions for now (to revisit together)

- **Two versions, by segmentation head** (`--seg_head`, or `SEG_HEAD=` for the cluster job; decided 2026-12-19):
  - `linear` (default): as in the NISF paper. Intensity and class logits are each one linear layer on the last sine
    layer.
  - `mlp`: MetaSeg's head on the last sine layer, `Linear(h, h) → LeakyReLU(0.01) → Linear(h, 5)`, trained together
    with the decoder and latents.
- **Latent grid variant** (`--latent_kind grid`, or `LATENT=grid` for the cluster job; added 2026-12-23, not run
  on the cluster yet; all three jobs run locally on 2 subjects with tiny settings, for both heads). Each subject
  gets a grid of codes instead of one code, and the decoder reads the code interpolated
  (trilinearly) at each coordinate, next to the coordinate itself. Everything else is the same code path: decoder,
  losses, training, separate heads, test-time fitting, validation.
  - **Latent budget: 10% of the voxel count per subject** (`--latent_compression_factor 10`), so a subject's fitted
    grid is a 10%-compressed representation of its volume, as the 10%-compressed Gaussian representations are. The
    default is 32 channels on a 32 × 28 × 24 grid = 688,128 values, exactly 10%, with a grid point every ~7 voxels
    along each axis. `--latent_dim` sets the channels and the grid shape follows:

    | `--latent_dim` | grid | values | voxels between grid points | decoder width | decoder params |
    |---|---|---|---|---|---|
    | 8 | 52 × 45 × 37 | 692,640 (10.07%) | 4.4 | 413 | 689,298 |
    | 16 | 41 × 35 × 30 | 688,800 (10.01%) | 5.6 | 412 | 689,277 |
    | 32 (default) | 32 × 28 × 24 | 688,128 (10.00%) | 7.1 | 410 | 689,211 |
    | 64 | 26 × 23 × 18 | 688,896 (10.01%) | 9.0 | 406 | 688,983 |

    Fewer channels on a finer grid, or more on a coarser one, is an open choice; 32 is a middle value, not a tuned one.
  - **Decoder budget: unchanged**, 10% of the voxel count without the segmentation head (689,211 parameters at 32
    channels; `linear` head 2,055, `mlp` head 170,565). The decoder is shared and frozen at test time.
  - **Adam epsilon 1e-15 for the grids** (1e-8 for vectors, as before). The losses are means over the sampled voxels
    and a grid point only sees the voxels around it, so its gradients are orders of magnitude smaller than a
    vector's. With 1e-8 the steps would shrink as the fit improves. Measured on an untrained decoder at full size
    (250k voxels, residual 0.05): median gradient 7e-9 per grid value, already below 1e-8.
  - **Carried over from the vector variant, not tuned for grids:** latent lr 1e-3, latent prior 0.1·mean(z²), init,
    2048 epochs and 4096 fitting steps.
  - **Storage.** `train_latest.pth` and each epoch checkpoint hold the 394 grids and their two Adam moments,
    ~3.3 GB each, so `train_latest.pth` is now written at checkpoints and every 10 minutes instead of after every
    epoch (`--latest_save_minutes`; this also applies to vector runs, where an interrupted job now loses up to
    10 minutes). The head stage keeps the fitted training grids in half precision, ~2.7 GB per training checkpoint.
    A whole run is ~31 GB: ~17 GB of training checkpoints and ~14 GB of fitted grids.
  - **Speed and memory, measured locally against the vector version** (RTX 5070 laptop, 250k voxels per subject,
    2026-12-23): a training step takes 1.13× as long, a fitting step 1.16×, a full-volume evaluation 1.11×, and the
    number of subjects does not change the step time. On the GPU the grids and their Adam moments add ~3.2 GB and
    the steps ~0.5 GB. Scaled from the vector runs on the cluster, that is ~12 h of training (`mlp` head ~15 h) at
    ~18-21 GB, ~3.8 days of separate heads (limit 6 days) and ~4.5 h of validation. Not measured on the cluster.
  - **Main risk, not tested:** a grid has enough room to carry a subject's labels during training, when the latents
    are optimized with the labels. A grid fitted to the image alone at test time carries none of that, so the joint
    head may transfer worse than with a vector. The separate head stage is trained on image-only fits and does not
    have this problem.
- **Separate head stage (`train_heads.py`, as MetaSeg's Phase 2A + 2B; added 2026-12-19).** The head trained with
  the decoder (the "joint" head) only sees training latents that were optimized with the labels. At test time,
  though, a latent is fitted to the image alone. So, as MetaSeg does, a second head is trained on the features of
  image-only fits:
  1. For each training checkpoint, each training subject gets a new latent fitted to its image alone, decoder frozen.
     This uses the same function and settings as validation (`nisf_common.fit_latents`). Latents are kept at fitting
     steps T_f = 16, 64, 256, 1024, 4096, the steps validation scores.
  2. For each T_f, a head of the run's type, starting from the joint head, is trained on the frozen decoder features of
     the T_f-step latents: focal loss γ=3, AdamW lr 5e-5, 128 passes over the subjects (MetaSeg's Phase 2B settings).
     Each step uses one subject and 250k random voxels (kept at 250k, decided 2026-12-19). MetaSeg samples 25% of the
     volume per step (~1.7M voxels), and 10% would make the stage ~2.75× slower. The head is saved after passes
     1, 2, 4, ..., 128, as in MetaSeg (decided 2026-12-19).
  3. Validation scores, at each fitting step T_f, the joint head and every saved head trained on T_f-step features:
     one CSV row per head (`head` = joint/separate, `head_loops`). That is how MetaSeg's Phase 3 pairs heads with
     fitting steps. W&B curves show the joint head and the separate head trained longest (`sep_*` keys); the W&B
     table and the CSVs have every head.

  It works for both head types. With `linear`, it retrains the linear head. The heads' training curves are in
  `head_metrics_log.csv` and W&B. If validation changes the fitting settings (voxels, latent lr, init, prior,
  `--fit_decoder_lr`), the separate heads no longer match the fitting, and evaluate.py prints a warning.
- **Budget: 10% of the voxel count, decoder only, segmentation head excluded.** Compression doesn't really carry over
  to an auto-decoder, since every subject's latent adds parameters and the decoder is shared. So we keep MetaSeg's
  compression factor 10 for the decoder. Neither the latent code nor the segmentation head counts (decided 2026-12-19).
  That matches MetaSeg, whose segmentation head is outside the budget too. The budget covers the sine layers and the
  intensity output, so both versions have the same decoder width.

  | `--compression_factor` | decoder width | budgeted params | voxels / param | `linear` head | `mlp` head |
  |---|---|---|---|---|---|
  | 10 (default) | 398 | 688,143 | 10.00 | 1,995 | 160,797 |
  | 50 | 169 | 137,398 | 50.08 | 850 | 29,580 |
  | 2 | 910 | 3,437,071 | 2.00 | 4,555 | 833,565 |

  MetaSeg's SIREN is 414 wide at factor 10 (head 173,885). NISF's is narrower because its first layer also takes the
  128 latent inputs.
- **Architecture:** 5 sine layers (as in MetaSeg), ω0 = 30, input = [x, y, z, latent(128)]. Linear intensity and class
  outputs come from the last sine layer. The coordinate columns of the first layer keep MetaSeg's SIREN init bound 1/3.
  With the bound 1/131 of a plain 131-input layer, the starting frequencies would be 40× lower.
- **Losses:** MetaSeg's background-weighted MSE (background ×0.1) plus focal loss γ=3 (weight 1). On top of those, the
  latent prior 0.1·mean(z²) and decoder L2 1e-5·Σw², as in CMR_representations.
- **Training length and checkpoints (decided 2026-12-19):** 2048 epochs, with checkpoints at epochs 0, 32, 128, 512
  and 2048. Validation and the separate heads run on exactly these five. Epoch 0 is the untrained decoder, the
  no-training reference, as MetaSeg keeps its loop 0. Each latent gets one update per epoch, so 2048 epochs means
  2048 updates per latent and about 74 views of each voxel (auto-decoders such as DeepSDF train ~2000 epochs).
  `--checkpoint_epochs` changes the list; the last epoch is always saved. If validation still improves at 2048,
  resubmitting with a larger `MAX_EPOCHS` continues the run.
- **Optimization:** 4 subjects × 250k random voxels per step. Decoder: Adam, lr 1e-4. Latents:
  SparseAdam, lr 1e-3, init N(0, 0.01²). A latent only moves when its subject is in the step, i.e. once per epoch. That
  is why its lr is 10× CMR_representations' 1e-4. bf16 autocast, as in MetaSeg.
- **Test-time fitting:** decoder frozen. Latent init N(0, 0.001²), Adam lr 1e-3, 4096 steps × 250k voxels, image loss
  plus the latent prior only. Full volume evaluated at steps 16, 64, 256, 1024, 4096, every other power of two to
  keep it cheap (decided 2026-12-19). Like MetaSeg, step 0 (before any fitting) is not scored. CMR_representations also fine-tuned the
  decoder at lr 1e-5. That is available as `--fit_decoder_lr 1e-5`, with the decoder reset for each subject, but it is
  off by default: fine-tuning gives the method per-subject capacity beyond the budget.
- **Full volumes** (224×192×160), as for MetaSeg (see `../meta_learning/NOTES.md`).

## Running on the cluster

From the repository root on the cluster (the Conda env, data and W&B settings are in
`../meta_learning/slurm/common.sh`; output root
`/vol/miltank/projects/stol_gaussian_representations/results/OASIS/nisf`; runs started before 2026-12-24 stay in
`/vol/miltank/projects/L2R/projects/OASIS_NISF`; BCSS: `../BCSS.md`):

```bash
bash src/baselines/nisf/slurm/submit.sh linear_head_v1          # paper version: training -> separate heads -> validation
SEG_HEAD=mlp bash src/baselines/nisf/slurm/submit.sh mlp_head_v1   # MetaSeg-head version, in cf_10/mlp_head_v1
LATENT=grid bash src/baselines/nisf/slurm/submit.sh grid_linear_head_v1   # latent grid (10% of the voxels per subject)
SEPARATE_HEADS=0 bash src/baselines/nisf/slurm/submit.sh linear_head_v1   # without the separate head stage
CF=50 bash src/baselines/nisf/slurm/submit.sh linear_head_v1    # another budget, in cf_50/linear_head_v1
RUN=mlp_head_v1 HEADS_ARGS="--epochs 2048" sbatch src/baselines/nisf/slurm/heads.sbatch   # heads for one checkpoint
RUN=full_v1 sbatch src/baselines/nisf/slurm/train.sbatch        # resubmitting continues from train_latest.pth
RUN=full_v1 EVAL_ARGS="--fit_decoder_lr 1e-5" sbatch src/baselines/nisf/slurm/val.sbatch
```

Outputs are in `<root>/cf_<CF>/<RUN>/`:
- `train/`: `checkpoints/train_epoch_XXXX.pth` at epochs 0, 32, 128, 512, 2048, `train_latest.pth` (written at
  checkpoints and every 10 minutes), config and metrics CSV.
- `heads/train_epoch_XXXX/`: the training subjects' image-only latents (`train_latents.pth`), one head per fitting step
  and number of passes (`head_tfXXXX_loopYYYY.pth`), the fitting and head logs.
- `eval_val/` (or `eval_test/`): per-subject and summary CSVs.

Rerunning validation skips the checkpoints it has already evaluated (`--no-skip_existing` redoes them). It writes to the
same CSVs, so a second validation with other settings (e.g. `--fit_decoder_lr`) needs those CSVs moved first. The same
goes for heads trained after a validation: rerun it with `EVAL_ARGS="--no-skip_existing"` to get their Dice. The head
stage keeps the latents and heads it has already saved when resubmitted.

W&B project: `gaussian-segmentation-nisf`, group `cf_<CF>-<RUN>`.
- Training: `train/*` against `epoch`.
- Separate heads: one run per (checkpoint, T_f), `train/*` against `head_loop`.
- Validation: `val/dice_fg_tfXXXX` etc. (joint head) and `val/sep_dice_fg_tfXXXX` etc. (separate head trained longest) against
  `train_epoch`; middle slices along the 3 axes under `val_images/<subject>/epoch_XXXX` (and `epoch_XXXX_separate`)
  against `fit_steps`, one panel per checkpoint with a slider over the fitting steps; the same images at the last
  fitting step under `val_progress/<subject>` (and `<subject>_separate`) against `train_epoch`, one panel per subject
  with a slider over the training checkpoints (added 2026-12-19); the summary table under `val_tables/`.

## Not known yet

- Speed and VRAM. The jobs ask for 40 GB GPU memory, 4 days of training, 6 days of separate heads and 2 days of
  validation: generous on purpose, to be watched and cancelled if needed (decided 2026-12-19). All three are resumable, so a job that runs out of time only needs resubmitting. The head stage has the
  most work: by my estimate, about 4 h of latent fitting (394 subjects × 4096 steps) and 45 min of head training
  (5 step counts × 128 passes) per training checkpoint, so ~25 h for the 5 checkpoints on an A100. Validation fits
  20 subjects × 4096 steps per checkpoint, roughly 20-30 min each. `HEADS_ARGS="--epochs ..."` limits it to some checkpoints. From the
  compute per step, training to 2048 epochs should take several hours on an A100 at factor 10 (twice the 1024
  estimate), but that has not been measured. All training volumes sit on the GPU as uint8 (~5.4 GB;
  `--no-data_on_gpu` keeps them in CPU RAM).
- Whether 2048 epochs and 4096 fitting steps are too many or too few. The per-checkpoint and per-step curves will show it.
