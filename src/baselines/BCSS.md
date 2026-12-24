# INR baselines on BCSS

Same models as on OASIS (MetaSeg, NISF with one code or a grid of codes per tile, linear or MLP head), on the 2D
histology tiles. Code: `meta_learning/bcss.py` (loading, labels, scoring), used by both pipelines.

## Data and labels

- `/vol/miltank/projects/stol_gaussian_representations/datasets/BCSS/2048`: all tiles (train 546 / val 113 / test 305),
  2048 × 2048 RGB. The files are only read. Images are used as they are (uint8, no clipping).
- Classes: tumor (codes 1, 19, 20), stroma (2), inflammatory (3, 10, 11), necrosis (4), other (all other nonzero codes).
- Code 0 means "no label" and is ignored (255). `IGNORED_CODES` adds 7 (exclude) and 15 (undetermined), or `none`.
- Unlabelled pixels are still reconstructed, but have no segmentation loss or gradient and count in no metric. The focal
  loss is averaged over the labelled pixels of a batch, and is 0 if there are none. No class weights, no augmentation.
- There is no background class: `dice_fg` equals `dice_all`. A class absent from both prediction and target is NaN and
  left out of the mean (OASIS counts it as 1).

## Sizes

Same model and latent sizes as on OASIS (decided 2026-12-24): the budgets are OASIS's 6,881,280 voxels / 10.

| Model | Width | Backbone / decoder | Per tile |
|---|---|---|---|
| MetaSeg | 414 | 689,727 | 689,727 |
| NISF, one code | 398 | 688,543 | 128 |
| NISF, grid | 410 | 689,623 | 686,784 (32 × 146 × 147) |

A tile has 2048 × 2048 × 3 = 12,582,912 values, so the folder name `cf_10` means ~18× compression here.

## Scores

Report and select on the stitched scores: overlapping tiles' logits are averaged per source image (`manifest.csv`, padding
dropped), then one confusion matrix over the split gives Dice and IoU. Choose models on val only.
- MetaSeg: `phase3/stage3_stitched_summary.csv`, W&B `val/stitched_dice_tfXXX`
- NISF: `eval_val/eval_stitched_summary.csv`, W&B `val/stitched_dice_tfXXXX` and `val/sep_stitched_dice_tfXXXX`

The per-tile CSVs and the plots made from them count overlaps twice. PSNR is over the whole tile, white padding included.

## Running on the cluster

```bash
IGNORED_CODES="7 15" bash src/baselines/submit_bcss.sh metaseg
IGNORED_CODES="7 15" bash src/baselines/submit_bcss.sh nisf_linear nisf_mlp nisf_grid_linear nisf_grid_mlp
```

Training first checks the dataset (codes, class shares, and that overlapping tiles match at the manifest's positions).
Results: `/vol/miltank/projects/stol_gaussian_representations/results/BCSS/<metaseg|nisf>/cf_10/<run>`; W&B projects
`gaussian-segmentation-metaseg-bcss` and `gaussian-segmentation-nisf-bcss`.
