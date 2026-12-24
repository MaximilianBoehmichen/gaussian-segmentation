"""
NISF baseline, evaluation: test-time latent fitting on the validation (or test) split.

For every saved training checkpoint and every evaluation subject, a new latent (a code or a grid of codes, as
the run was trained with) is fitted to the subject's image alone (MetaSeg's background-weighted MSE + the latent
prior; no labels), with the decoder frozen (nisf_common.fit_latents). `--fit_decoder_lr > 0` also fine-tunes the decoder (reset for every subject).
At fitting steps min_eval_step, min_eval_step * eval_step_factor, ..., max_fit_steps (default 16, 64, 256, 1024,
4096) the whole volume is decoded: PSNR of the intensities and Dice of the predicted labels against the ground truth.

Each evaluation step scores several segmentation heads on the same features, one CSV row per head:
    head = joint      the head trained with the decoder (train.py); head_loops = 0
    head = separate   once train_heads.py has run, every saved head trained on the frozen features of training
                      latents fitted for the same number of steps T_f (as in MetaSeg's Phase 3); head_loops = the
                      head's passes over the training subjects (1, 2, 4, ..., 128)
PSNR does not depend on the head, so it repeats across the rows of a (subject, step).

Outputs, in <run>/eval_<split>/ (one folder per split, so a test run does not overwrite validation):
    eval_config.yml
    eval_all_subject_evaluations.csv   one row per (checkpoint, subject, fitting step, head)
    eval_checkpoint_summary.csv        mean / std over subjects per (checkpoint, fitting step, head)
    eval_stitched_summary.csv          BCSS only, the scores to report and to select on: logits of overlapping tiles
                                       averaged per source image, one confusion matrix over the split
                                       (bcss.StitchedScorer), per (checkpoint, fitting step, head)
W&B (one run per invocation):
    <split>/*                      Dice FG, Dice all and PSNR per fitting step, against train_epoch
                                   (sep_dice_*: the separate head trained longest; every head is in the table)
    <split>_images/<subject>/...   middle slices along the 3 axes for the first wandb_image_subjects subjects,
                                   against fit_steps: input, reconstruction, true and predicted labels over the input
                                   (epoch_XXXX: joint head, epoch_XXXX_separate: separate head trained longest);
                                   one panel per checkpoint, the slider moving through the fitting steps
    <split>_progress/<subject>     the same images at the last fitting step, against train_epoch: one panel per
                                   subject, the slider moving through the training checkpoints (<subject>_separate:
                                   separate head trained longest)
    <split>_tables/checkpoint_summary
"""

import argparse
import copy
import random
import signal
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import tqdm
import wandb
import yaml

from nisf_common import (
    DEFAULT_WANDB_PROJECT,
    CoordinateGridCache,
    add_wandb_arguments,
    decoder_from_checkpoint,
    bcss,
    evaluate_full_volume,
    fit_latents,
    init_run,
    load_separate_heads,
    geometric_steps,
    load_subjects,
    select_checkpoints,
)

torch.set_float32_matmul_precision('high')

GROUP_COLS = ["eval_split", "train_checkpoint", "train_epoch", "fit_steps", "compression_factor", "hidden_dim",
              "latent_dim", "seg_head", "head", "head_loops"]


@dataclass
class NISFEvalConfig:
    """Hyperparameters of NISF test-time fitting and evaluation."""
    eval_split: str = "val"                     # 'val' or 'test'
    max_eval_subjects: int = -1                 # -1 = all subjects of the split
    seed: int = 42

    # Keep these four fitting settings equal to train_heads.py's, so the separate heads match this fitting
    max_fit_steps: int = 4096                   # Latent fitting steps per subject
    min_eval_step: int = 16                     # Full-volume evaluation at 16, 64, 256, 1024, 4096 (decided 2026-12-19)
    eval_step_factor: int = 4
    fit_voxels_per_step: int = 250_000          # Random voxels per fitting step
    latent_lr: float = 1e-3                     # Adam (as CMR_representations' inference)
    fit_decoder_lr: float = 0.0                 # > 0 also fine-tunes the decoder (CMR_representations used 1e-5)
    latent_init_std: float = 1e-3
    latent_reg_weight: Optional[float] = None   # None = the training value

    recon_chunk_size: int = 500_000             # Voxels per forward pass of the full-volume evaluation
    use_amp: bool = True
    skip_existing: bool = True                  # Skip checkpoints already in eval_all_subject_evaluations.csv

    # Weights & Biases
    wandb_project: str = DEFAULT_WANDB_PROJECT
    wandb_entity: Optional[str] = None
    wandb_mode: str = "online"                  # "online", "offline" or "disabled"
    wandb_image_subjects: int = 2               # First N subjects whose middle slices are logged (0 = none)


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mean / std over subjects per (checkpoint, fitting step, head).

    Args:
        df (pd.DataFrame): Per-subject records.

    Returns:
        pd.DataFrame: One row per (checkpoint, fitting step, head).
    """
    metric_cols = ["full_vol_psnr_db", "full_vol_dice_all", "full_vol_dice_fg"]
    metric_cols += sorted(c for c in df.columns if c.startswith("dice_class_"))
    rows: List[Dict[str, Any]] = []
    for keys, grp in df.groupby(GROUP_COLS, sort=True):
        row: Dict[str, Any] = dict(zip(GROUP_COLS, keys))
        row["num_eval_subjects"] = len(grp)
        row["mean_fit_time_sec"] = round(float(grp["fit_time_sec"].mean()), 4)
        for col in metric_cols:
            row[f"mean_{col}"] = round(float(grp[col].mean()), 4)
            row[f"std_{col}"] = round(float(grp[col].std(ddof=0)), 4)
        row["peak_vram_mb"] = round(float(grp["peak_vram_mb"].max()), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def log_checkpoint_metrics(wandb_run: Any, df_summary: pd.DataFrame, epoch: int, split: str) -> None:
    """
    Logs one checkpoint's mean metrics per fitting step under `<split>/`, against `train_epoch`: the joint head,
    and the separate head trained longest for each fitting step (every head is in the W&B table and the CSVs).
    """
    values: Dict[str, Any] = {"train_epoch": epoch}
    rows = df_summary[df_summary["train_epoch"] == epoch]
    for _, row in rows[rows["head"] == "joint"].iterrows():
        steps = int(row["fit_steps"])
        values[f"{split}/dice_fg_tf{steps:04d}"] = float(row["mean_full_vol_dice_fg"])
        values[f"{split}/dice_all_tf{steps:04d}"] = float(row["mean_full_vol_dice_all"])
        values[f"{split}/psnr_db_tf{steps:04d}"] = float(row["mean_full_vol_psnr_db"])
    for _, row in longest_separate_heads(rows).iterrows():
        steps = int(row["fit_steps"])
        values[f"{split}/sep_dice_fg_tf{steps:04d}"] = float(row["mean_full_vol_dice_fg"])
        values[f"{split}/sep_dice_all_tf{steps:04d}"] = float(row["mean_full_vol_dice_all"])
    wandb_run.log(values)


def longest_separate_heads(df_summary: pd.DataFrame) -> pd.DataFrame:
    """The summary rows of the separate head trained longest, per (checkpoint, fitting step)."""
    sep = df_summary[df_summary["head"] == "separate"]
    if sep.empty:
        return sep
    return sep.loc[sep.groupby(["train_checkpoint", "fit_steps"])["head_loops"].idxmax()]


def evaluate_checkpoint(
        ckpt_path: Path,
        run_dir: Path,
        cached: List[Any],
        coords_grid: torch.Tensor,
        cfg: NISFEvalConfig,
        device: torch.device,
        wandb_run: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Fits a latent code to every evaluation subject with one training checkpoint's decoder and evaluates
    the full volume at the evaluation steps, with the joint head and, where train_heads.py trained one for
    that fitting step, the separate head.

    Args:
        ckpt_path (Path): A `train_epoch_XXXX.pth` checkpoint.
        run_dir (Path): The run folder (for the separate heads).
        cached (List[CachedSubjectUint8]): Evaluation subjects (CPU, uint8).
        coords_grid (torch.Tensor): Coordinate grid (V, 3) on `device`.
        cfg (NISFEvalConfig): Evaluation settings.
        device (torch.device): Compute device.
        wandb_run (Any): W&B run for the middle-slice images.

    Returns:
        Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]: One record per (subject, evaluation step, head), and for
        BCSS one record per (evaluation step, head) with the scores stitched per source image (else empty).
    """
    # on the CPU: besides the decoder it holds the training latents and their Adam moments (~3.3 GB of grids)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tcfg = ckpt["config"]
    epoch = int(ckpt["epoch"])
    num_classes = tcfg["num_classes"]
    seg_head_kind = tcfg.get("seg_head", "linear")
    decoder = decoder_from_checkpoint(ckpt, device)
    fit_decoder = cfg.fit_decoder_lr > 0.0
    trained_state = copy.deepcopy(decoder.state_dict()) if fit_decoder else None
    for p in decoder.parameters():
        p.requires_grad_(fit_decoder)

    latent_reg = tcfg["latent_reg_weight"] if cfg.latent_reg_weight is None else cfg.latent_reg_weight
    eval_steps = geometric_steps(cfg.min_eval_step, cfg.max_fit_steps, cfg.eval_step_factor)

    sep_heads, sep_meta = load_separate_heads(run_dir, ckpt_path.stem, device)
    if sep_heads:
        eval_fit = {"fit_voxels_per_step": cfg.fit_voxels_per_step, "latent_lr": cfg.latent_lr,
                    "latent_init_std": cfg.latent_init_std, "latent_reg_weight": latent_reg}
        heads_fit = next(iter(next(iter(sep_meta.values())).values()))["fit_config"]
        diff = {k: (heads_fit.get(k), v) for k, v in eval_fit.items() if heads_fit.get(k) != v}
        print(f"{ckpt_path.stem}: separate heads for fitting steps {sorted(sep_heads)}, "
              f"after passes {sorted({l for by_loop in sep_heads.values() for l in by_loop})}")
        if diff or fit_decoder:
            print(f"Warning: the separate heads were trained on latents fitted with other settings "
                  f"(heads, here): {diff}{' and a frozen decoder' if fit_decoder else ''}")

    amp_enabled = cfg.use_amp and device.type == "cuda"
    is_cuda = device.type == "cuda"
    split = cfg.eval_split
    records: List[Dict[str, Any]] = []
    scorer: Optional[bcss.StitchedScorer] = None
    if tcfg.get("dataset", "oasis") == "bcss":
        scorer = bcss.StitchedScorer(cached, num_classes, device)

    for subj_idx, subj in enumerate(tqdm.tqdm(cached, desc=f"{ckpt_path.stem} {split} subjects")):
        torch.manual_seed(cfg.seed + subj_idx)
        if fit_decoder:
            decoder.load_state_dict(trained_state)
        decoder_opt = torch.optim.Adam(decoder.parameters(), lr=cfg.fit_decoder_lr) if fit_decoder else None

        img_u8 = subj.img_uint8.to(device, non_blocking=True)     # (V, 1)
        seg_u8 = subj.seg_uint8.to(device, non_blocking=True)     # (V,)
        log_images = wandb_run is not None and cfg.wandb_mode != "disabled" and subj_idx < cfg.wandb_image_subjects
        if log_images:
            gt_img = bcss.as_image_array(subj.img_uint8, subj.spatial_shape).astype(np.float32) * (1.0 / 255.0)
            gt_seg = subj.seg_uint8.view(*subj.spatial_shape).numpy()
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        if scorer is not None:
            scorer.start_tile(subj_idx)

        def _evaluate(step: int, latent: torch.Tensor, l_recon: float, fit_time: float) -> None:
            heads_now = sep_heads.get(step, {})
            add_logits = None
            if scorer is not None:
                # head loops 0: the joint head
                def add_logits(name: str, start: int, logits: torch.Tensor) -> None:
                    scorer.add((step, int(name.removeprefix("loop")) if name else 0), start, logits)

            res = evaluate_full_volume(
                decoder, latent, coords_grid, img_u8, seg_u8, subj.spatial_shape, num_classes,
                amp_enabled, chunk_size=cfg.recon_chunk_size, return_volumes=log_images,
                extra_seg_heads={f"loop{loops:04d}": h for loops, h in heads_now.items()} or None,
                ignore_index=tcfg.get("ignore_index"), has_background=tcfg.get("has_background", True),
                logits_callback=add_logits,
            )
            base: Dict[str, Any] = {
                "eval_split": split,
                "subject_id": subj.subject_id,
                "train_checkpoint": ckpt_path.stem,
                "train_epoch": epoch,
                "fit_steps": step,
                "fit_time_sec": round(fit_time, 4),
                "batch_weighted_recon_loss": l_recon,
                "full_vol_mse": res["full_vol_mse"],
                "full_vol_psnr_db": round(res["full_vol_psnr_db"], 4),
                "latent_norm": float(latent.norm().item()),
                "peak_vram_mb": float(torch.cuda.max_memory_allocated(device)) / 2 ** 20 if is_cuda else 0.0,
                "compression_factor": tcfg["compression_factor"],
                "hidden_dim": int(ckpt["hidden_dim"]),
                "latent_dim": tcfg["latent_dim"],
                "seg_head": seg_head_kind,
                "fit_decoder_lr": cfg.fit_decoder_lr,
            }

            def _dice(head_res: Dict[str, Any]) -> Dict[str, Any]:
                return {
                    "full_vol_dice_all": round(head_res["full_vol_dice_all"], 4),
                    "full_vol_dice_fg": round(head_res["full_vol_dice_fg"], 4),
                    **{f"dice_class_{c}": round(d, 4) for c, d in enumerate(head_res["dice_per_class"])},
                }

            records.append({**base, "head": "joint", "head_loops": 0, **_dice(res)})
            for loops in sorted(heads_now):
                records.append({**base, "head": "separate", "head_loops": loops,
                                **_dice(res["extra_heads"][f"loop{loops:04d}"])})

            if log_images:
                rows_text = bcss.grid_caption(gt_seg)
                # (grid, caption) per name suffix: "" for the joint head, "_separate" for the separate head
                grids = {"": (
                    bcss.evaluation_grid(gt_img, res["recon_vol"], gt_seg, res["pred_seg_vol"]),
                    f"{subj.subject_id} | epoch {epoch} | fit step {step} | joint {seg_head_kind} head | "
                    f"PSNR {res['full_vol_psnr_db']:.2f} dB | Dice FG {res['full_vol_dice_fg']:.4f}. " + rows_text,
                )}
                if heads_now:
                    loops = max(heads_now)
                    sep = res["extra_heads"][f"loop{loops:04d}"]
                    grids["_separate"] = (
                        bcss.evaluation_grid(gt_img, res["recon_vol"], gt_seg, sep["pred_seg_vol"]),
                        f"{subj.subject_id} | epoch {epoch} | fit step {step} | separate {seg_head_kind} "
                        f"head (trained {loops} passes on {step}-step features) | "
                        f"Dice FG {sep['full_vol_dice_fg']:.4f}. " + rows_text,
                    )
                wandb_run.log({"fit_steps": step, **{
                    f"{split}_images/{subj.subject_id}/epoch_{epoch:04d}{suffix}": wandb.Image(grid, caption=caption)
                    for suffix, (grid, caption) in grids.items()
                }})
                if step == eval_steps[-1]:
                    # Training progress: the same subject at the last fitting step, one entry per checkpoint
                    wandb_run.log({"train_epoch": epoch, **{
                        f"{split}_progress/{subj.subject_id}{suffix}": wandb.Image(grid, caption=caption)
                        for suffix, (grid, caption) in grids.items()
                    }})

        fit_latents(
            decoder, img_u8.unsqueeze(0), coords_grid,
            num_steps=cfg.max_fit_steps,
            voxels_per_step=cfg.fit_voxels_per_step,
            latent_lr=cfg.latent_lr,
            latent_init_std=cfg.latent_init_std,
            latent_reg_weight=latent_reg,
            bg_recon_weight=tcfg["bg_recon_weight"],
            bg_threshold=tcfg["bg_threshold"],
            amp_enabled=amp_enabled,
            callback_steps=set(eval_steps),
            callback=_evaluate,
            decoder_optimizer=decoder_opt,
        )
        if scorer is not None:
            scorer.finish_tile()

    stitched: List[Dict[str, Any]] = []
    if scorer is not None:
        for (step, loops), scores in sorted(scorer.scores().items()):
            stitched.append({
                "eval_split": split, "train_checkpoint": ckpt_path.stem, "train_epoch": epoch, "fit_steps": step,
                "seg_head": seg_head_kind, "head": "separate" if loops else "joint", "head_loops": loops,
                "num_tiles": len(cached), **bcss.stitched_columns(scores),
            })
    return records, stitched


def log_stitched_metrics(wandb_run: Any, df_stitched: pd.DataFrame, epoch: int, split: str) -> None:
    """Logs one checkpoint's stitched scores (BCSS) like `log_checkpoint_metrics` does the per-subject means."""
    values: Dict[str, Any] = {"train_epoch": epoch}
    rows = df_stitched[df_stitched["train_epoch"] == epoch]
    for prefix, df in (("", rows[rows["head"] == "joint"]), ("sep_", longest_separate_heads(rows))):
        for _, row in df.iterrows():
            steps = int(row["fit_steps"])
            values[f"{split}/{prefix}stitched_dice_tf{steps:04d}"] = float(row["stitched_mean_dice"])
            values[f"{split}/{prefix}stitched_iou_tf{steps:04d}"] = float(row["stitched_mean_iou"])
    wandb_run.log(values)


def run_evaluation(
        dataset_dir: Path,
        run_dir: Path,
        cfg: NISFEvalConfig,
        device: torch.device,
        epochs: Optional[List[int]] = None,
) -> None:
    """
    Evaluates the training checkpoints of `<run_dir>/train/checkpoints/` (all, or the given epochs) and
    writes the CSVs after every checkpoint.
    """
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    ckpt_paths = select_checkpoints(run_dir, epochs)

    first = torch.load(ckpt_paths[0], map_location="cpu", weights_only=False)
    tcfg = first["config"]
    spatial_shape = tuple(first["spatial_shape"])
    del first

    cached = load_subjects(dataset_dir, cfg.eval_split, tcfg, max_subjects=cfg.max_eval_subjects, pin_memory=True,
                           for_evaluation=True)
    if any(s.spatial_shape != spatial_shape for s in cached):
        raise ValueError(f"Evaluation volumes must have the training shape {spatial_shape}")
    coords_grid = CoordinateGridCache(device).get_coords(spatial_shape)

    out_dir = run_dir / f"eval_{cfg.eval_split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eval_config.yml", "w") as f:
        yaml.dump({**asdict(cfg), "checkpoints": [p.name for p in ckpt_paths]}, f, default_flow_style=False)
    subj_csv = out_dir / "eval_all_subject_evaluations.csv"
    summary_csv = out_dir / "eval_checkpoint_summary.csv"
    stitched_csv = out_dir / "eval_stitched_summary.csv"

    records: List[Dict[str, Any]] = []
    done: set = set()
    if cfg.skip_existing and subj_csv.exists():
        records = pd.read_csv(subj_csv).to_dict(orient="records")
        done = {r["train_checkpoint"] for r in records}
        print(f"Skipping checkpoints already evaluated: {sorted(done)}")
    stitched: List[Dict[str, Any]] = []
    if done and stitched_csv.exists():
        stitched = [r for r in pd.read_csv(stitched_csv).to_dict(orient="records") if r["train_checkpoint"] in done]

    split = cfg.eval_split
    wandb_run = init_run(
        cfg,
        run_dir,
        job_type=f"eval_{split}",
        name=f"eval-{split}",
        config={**asdict(cfg), "num_eval_subjects": len(cached), "checkpoints": [p.name for p in ckpt_paths],
                "train_config": tcfg, "run_dir": str(run_dir)},
        step_metrics={"train_epoch": [split, f"{split}_progress"], "fit_steps": [f"{split}_images"]},
        tags=("nisf",),
    )
    if records:
        df_done = build_summary(pd.DataFrame(records))
        for epoch in sorted(df_done["train_epoch"].unique()):
            log_checkpoint_metrics(wandb_run, df_done, int(epoch), split)
            if stitched:
                log_stitched_metrics(wandb_run, pd.DataFrame(stitched), int(epoch), split)

    print("==================================================================")
    print(f"NISF evaluation | {run_dir} | split '{split}' ({len(cached)} subjects) | "
          f"{tcfg.get('seg_head', 'linear')} seg head | {tcfg.get('latent_kind', 'vector')} latent")
    print(f"Checkpoints: {[p.stem for p in ckpt_paths]}")
    print(f"Latent fitting: {cfg.max_fit_steps} steps x {cfg.fit_voxels_per_step:,} voxels, latent lr "
          f"{cfg.latent_lr:g}, decoder {'fine-tuned at ' + format(cfg.fit_decoder_lr, 'g') if cfg.fit_decoder_lr > 0 else 'frozen'}")
    print("==================================================================")

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)
    interrupted = False

    try:
        for ckpt_path in ckpt_paths:
            if ckpt_path.stem in done:
                continue
            ckpt_records, ckpt_stitched = evaluate_checkpoint(ckpt_path, run_dir, cached, coords_grid, cfg, device,
                                                              wandb_run)
            if ckpt_stitched:                # before the per-subject CSV, which marks the checkpoint as done
                stitched.extend(ckpt_stitched)
                pd.DataFrame(stitched).to_csv(stitched_csv, index=False)
            records.extend(ckpt_records)   # only whole checkpoints are written, so skip_existing stays correct

            df = pd.DataFrame(records)
            df.to_csv(subj_csv, index=False)
            df_summary = build_summary(df)
            df_summary.to_csv(summary_csv, index=False)
            epoch = int(ckpt_records[0]["train_epoch"])
            log_checkpoint_metrics(wandb_run, df_summary, epoch, split)
            if ckpt_stitched:
                log_stitched_metrics(wandb_run, pd.DataFrame(ckpt_stitched), epoch, split)

            at_epoch = df_summary[(df_summary["train_epoch"] == epoch)
                                  & (df_summary["fit_steps"] == df_summary["fit_steps"].max())]
            last = at_epoch[at_epoch["head"] == "joint"].iloc[0]
            sep_last = longest_separate_heads(at_epoch)
            print(f"{ckpt_path.stem}: after {int(last['fit_steps'])} fitting steps, Dice FG "
                  f"{last['mean_full_vol_dice_fg']:.4f} ± {last['std_full_vol_dice_fg']:.4f}, "
                  f"PSNR {last['mean_full_vol_psnr_db']:.2f} dB"
                  + (f", separate head ({int(sep_last.iloc[0]['head_loops'])} passes) Dice FG "
                     f"{sep_last.iloc[0]['mean_full_vol_dice_fg']:.4f}" if len(sep_last) else ""))
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted: the CSVs hold every completed checkpoint; rerun to continue.")

    if records:
        wandb_run.log({f"{split}_tables/checkpoint_summary": wandb.Table(dataframe=build_summary(pd.DataFrame(records)))})
        print(f"Per-subject CSV: {subj_csv}\nSummary CSV    : {summary_csv}")
    if stitched:
        wandb_run.log({f"{split}_tables/stitched_summary": wandb.Table(dataframe=pd.DataFrame(stitched))})
        print(f"Stitched CSV   : {stitched_csv}")
    wandb_run.finish(exit_code=1 if interrupted else 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="NISF baseline evaluation: test-time latent fitting and full-volume PSNR / Dice for every "
                    "training checkpoint of a run. Outputs to <run_dir>/eval_<split>/."
    )
    parser.add_argument("--dataset_path", type=str, default="/vol/miltank/projects/L2R/OASIS_L2R",
                        help="OASIS_L2R folder with train/ val/ test/.")
    parser.add_argument("--run_dir", type=str, required=True, help="The run folder (<output>/cf_<X>/<run>).")
    parser.add_argument("--epochs", type=int, nargs="+", default=None,
                        help="Evaluate only these training epochs (default: every saved checkpoint).")
    parser.add_argument("--eval_split", type=str, default=None, choices=["val", "test"], help="Default val.")
    parser.add_argument("--max_eval_subjects", type=int, default=None, help="Cap on subjects (-1 = all).")
    parser.add_argument("--max_fit_steps", type=int, default=None, help="Latent fitting steps (default 4096).")
    parser.add_argument("--min_eval_step", type=int, default=None, help="First evaluated step (default 16).")
    parser.add_argument("--eval_step_factor", type=int, default=None,
                        help="Ratio between evaluated steps (default 4: 16, 64, 256, 1024, 4096).")
    parser.add_argument("--fit_voxels_per_step", type=int, default=None,
                        help="Random voxels per fitting step (default 250000).")
    parser.add_argument("--latent_lr", type=float, default=None, help="Latent Adam learning rate (default 1e-3).")
    parser.add_argument("--fit_decoder_lr", type=float, default=None,
                        help="Also fine-tune the decoder at this learning rate (default 0 = frozen).")
    parser.add_argument("--latent_reg_weight", type=float, default=None,
                        help="Latent prior weight (default: the training value).")
    parser.add_argument("--recon_chunk_size", type=int, default=None, help="Voxels per evaluation forward pass.")
    parser.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=None,
                        help="Skip checkpoints already in the CSV (default on).")
    parser.add_argument("--wandb_image_subjects", type=int, default=None,
                        help="Subjects whose middle slices are logged to W&B (default 2, 0 = none).")
    add_wandb_arguments(parser, default_project=DEFAULT_WANDB_PROJECT)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running NISF evaluation on {device}...")

    overrides = {k: v for k, v in vars(args).items() if k in NISFEvalConfig.__dataclass_fields__ and v is not None}
    run_evaluation(Path(args.dataset_path), Path(args.run_dir), NISFEvalConfig(**overrides), device, epochs=args.epochs)
