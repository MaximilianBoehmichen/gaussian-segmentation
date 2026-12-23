"""
NISF baseline, separate segmentation head stage: MetaSeg's Phase 2A + 2B, for an auto-decoder.

The head trained with the decoder (train.py) has only seen the training latents, which were optimized together with
the labels. At test time, though, a latent is fitted to the image alone. As MetaSeg does for its per-scan networks,
this stage trains the head on the features of such image-only fits instead:

  1. Latent fitting (as MetaSeg's Phase 2A): for every training subject, a new latent is fitted to the image alone,
     decoder frozen, with the same function and settings as evaluate.py fits a validation subject. The latents are
     kept at fitting steps T_f = 16, 64, 256, 1024, 4096 (the steps validation scores). The latent is a code or a
     grid of codes, as the run was trained with (--latent_kind of train.py).
  2. Head training (as MetaSeg's Phase 2B): for every kept T_f, a head of the run's type (--seg_head of train.py),
     initialized from the head trained with the decoder, is trained on the frozen decoder features of the T_f-step
     latents with the training labels: focal loss (gamma 3), AdamW lr 5e-5, 128 passes over the training subjects,
     one subject and 250k random voxels per step. The head is saved after passes 1, 2, 4, ..., 128.

evaluate.py then also reports, at every fitting step T_f, the Dice of every saved head trained on T_f-step features
(MetaSeg's Phase 3 pairs heads and fitting steps the same way).

Outputs, in <run>/heads/train_epoch_XXXX/ for every training checkpoint:
    train_latents.pth       the fitted latents of the training subjects at every kept T_f (latent grids in
                            half precision: 394 grids x 5 steps are ~2.7 GB instead of ~5.4 GB)
    head_tfXXXX_loopYYYY.pth  the head trained on T_f-step features, after YYYY passes
    heads_config.yml, fit_log.csv, head_metrics_log.csv
W&B: one run per (checkpoint, T_f), train/* against head_loop.
A rerun keeps the latents and heads already saved (--no-skip_existing redoes them).
"""

import argparse
import copy
import random
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import tqdm
import yaml

from nisf_common import (
    DEFAULT_WANDB_PROJECT,
    CachedSubjectUint8,
    CoordinateGridCache,
    NISFDecoder,
    add_wandb_arguments,
    decoder_from_checkpoint,
    dice_counts,
    dice_from_counts,
    discover_split_subjects,
    fit_latents,
    init_run,
    log_row,
    multiclass_focal_loss,
    geometric_steps,
    preload_subjects_as_uint8,
    select_checkpoints,
    separate_heads_dir,
)

torch.set_float32_matmul_precision('high')

# Fitting settings that change the fitted latents: evaluate.py warns when its own differ from the heads'
FIT_KEYS = ("fit_voxels_per_step", "latent_lr", "latent_init_std", "latent_reg_weight")


@dataclass
class NISFHeadsConfig:
    """Hyperparameters of the separate head stage."""
    # Latent fitting of the training subjects. Keep these equal to evaluate.py's, so that each head sees the
    # features of the fitting it is evaluated with.
    max_fit_steps: int = 4096                   # Latents kept at 16, 64, 256, 1024, 4096, as evaluate.py scores
    min_save_step: int = 16
    save_step_factor: int = 4
    fit_voxels_per_step: int = 250_000
    fit_subjects_per_step: int = 4              # Subjects fitted at once (each with its own loss: only the speed changes)
    latent_lr: float = 1e-3
    latent_init_std: float = 1e-3
    latent_reg_weight: Optional[float] = None   # None = the training value

    # Head training, one head per kept fitting step (MetaSeg's Phase 2B settings)
    max_head_loops: int = 128                   # Passes over the training subjects
    min_head_ckpt_loop: int = 1                 # Heads saved after passes 1, 2, 4, ..., max_head_loops (as MetaSeg)
    head_voxels_per_step: int = 250_000         # Random voxels of one subject per step
    head_lr: float = 5e-5                       # AdamW
    head_weight_decay: float = 0.0
    focal_gamma: float = 3.0

    seed: int = 42
    data_on_gpu: bool = True                    # Training volumes on the GPU as uint8 (~5.4 GB for 394 subjects)
    use_amp: bool = True                        # bfloat16 autocast
    skip_existing: bool = True                  # Keep the latents and heads already saved

    # Weights & Biases
    wandb_project: str = DEFAULT_WANDB_PROJECT
    wandb_entity: Optional[str] = None
    wandb_mode: str = "online"                  # "online", "offline" or "disabled"


def head_file_name(fit_steps: int, head_loops: int) -> str:
    """File of the head trained on `fit_steps`-step features, after `head_loops` passes."""
    return f"head_tf{fit_steps:04d}_loop{head_loops:04d}.pth"


def load_training_volumes(dataset_dir: Path, subject_ids: List[str], clip_percentile: float) -> List[CachedSubjectUint8]:
    """
    Loads the training subjects of a run, in the run's order.

    Args:
        dataset_dir (Path): OASIS_L2R folder.
        subject_ids (List[str]): The run's training subjects (its checkpoint's `train_subject_ids`).
        clip_percentile (float): Intensity clipping percentile of the run.

    Returns:
        List[CachedSubjectUint8]: The subjects (CPU, uint8).
    """
    by_name = {p.name: p for p in discover_split_subjects(dataset_dir / "train")}
    missing = [s for s in subject_ids if s not in by_name]
    if missing:
        raise FileNotFoundError(f"{len(missing)} training subjects of the run are not in {dataset_dir / 'train'}: "
                                f"{missing[:5]}")
    cached = preload_subjects_as_uint8([by_name[s] for s in subject_ids], clip_percentile=clip_percentile,
                                       pin_memory=False)
    if [c.subject_id for c in cached] != list(subject_ids):
        raise ValueError("Loaded subjects differ from the run's training subjects")
    return cached


def fit_training_latents(
        decoder: NISFDecoder,
        img_all: torch.Tensor,
        coords_grid: torch.Tensor,
        cfg: NISFHeadsConfig,
        fit_cfg: Dict[str, Any],
        tcfg: Dict[str, Any],
        save_steps: List[int],
        device: torch.device,
) -> Tuple[Dict[int, torch.Tensor], List[Dict[str, Any]]]:
    """
    Fits a latent to every training image alone (decoder frozen) and keeps it at `save_steps`.

    Args:
        decoder (NISFDecoder): The frozen decoder.
        img_all (torch.Tensor): Training images (N, N_voxels), uint8.
        coords_grid (torch.Tensor): Coordinate grid (N_voxels, 3) on `device`.
        cfg (NISFHeadsConfig): Stage settings.
        fit_cfg (Dict[str, Any]): The fitting settings (FIT_KEYS).
        tcfg (Dict[str, Any]): Training config of the run.
        save_steps (List[int]): Fitting steps whose latents are kept.
        device (torch.device): Compute device.

    Returns:
        Tuple[Dict[int, torch.Tensor], List[Dict[str, Any]]]: Latents (N, *decoder.latent_shape) on the CPU by step
        (float32 vectors, float16 grids), and one log row per step.
    """
    num_subjects = img_all.shape[0]
    # grids are kept in half precision to halve the file; the decoder runs in bfloat16, which is coarser still
    kept_dtype = torch.float32 if decoder.latent_kind == "vector" else torch.float16
    kept = {s: torch.zeros(num_subjects, *decoder.latent_shape, dtype=kept_dtype) for s in save_steps}
    recon_sums = {s: 0.0 for s in save_steps}
    fit_time = {s: 0.0 for s in save_steps}
    amp_enabled = cfg.use_amp and device.type == "cuda"

    batches = range(0, num_subjects, cfg.fit_subjects_per_step)
    for start in tqdm.tqdm(batches, desc="Fitting training latents"):
        end = min(start + cfg.fit_subjects_per_step, num_subjects)
        torch.manual_seed(cfg.seed + start)
        img_b = img_all[start:end].to(device, non_blocking=True).unsqueeze(-1)    # (b, V, 1)

        def _keep(step: int, latents: torch.Tensor, l_recon: float, seconds: float) -> None:
            kept[step][start:end] = latents.float().cpu()
            recon_sums[step] += l_recon * (end - start)
            fit_time[step] += seconds

        fit_latents(
            decoder, img_b, coords_grid,
            num_steps=cfg.max_fit_steps,
            voxels_per_step=fit_cfg["fit_voxels_per_step"],
            latent_lr=fit_cfg["latent_lr"],
            latent_init_std=fit_cfg["latent_init_std"],
            latent_reg_weight=fit_cfg["latent_reg_weight"],
            bg_recon_weight=tcfg["bg_recon_weight"],
            bg_threshold=tcfg["bg_threshold"],
            amp_enabled=amp_enabled,
            callback_steps=set(save_steps),
            callback=_keep,
        )

    rows = [{
        "fit_steps": s,
        "mean_batch_weighted_recon_loss": recon_sums[s] / num_subjects,
        "mean_latent_norm": float(kept[s].float().flatten(1).norm(dim=1).mean()),
        "fit_time_sec": round(fit_time[s], 3),
    } for s in save_steps]
    return kept, rows


def train_head(
        decoder: NISFDecoder,
        init_head: nn.Module,
        latents: torch.Tensor,
        seg_all: torch.Tensor,
        coords_grid: torch.Tensor,
        cfg: NISFHeadsConfig,
        num_classes: int,
        device: torch.device,
        wandb_run: Any,
        fit_steps: int,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], List[Dict[str, Any]]]:
    """
    Trains a copy of `init_head` on the frozen decoder features of fixed latents.

    Args:
        decoder (NISFDecoder): The frozen decoder.
        init_head (nn.Module): The head trained with the decoder (copied, not changed).
        latents (torch.Tensor): Fitted latents of the training subjects (N, *decoder.latent_shape) on `device`.
        seg_all (torch.Tensor): Training labels (N, N_voxels), uint8.
        coords_grid (torch.Tensor): Coordinate grid (N_voxels, 3) on `device`.
        cfg (NISFHeadsConfig): Stage settings.
        num_classes (int): Number of classes C.
        device (torch.device): Compute device.
        wandb_run (Any): W&B run of this head.
        fit_steps (int): T_f of the latents (for the log rows).

    Returns:
        Tuple[Dict[int, Dict[str, torch.Tensor]], List[Dict[str, Any]]]: The head's weights (CPU) after the saved
        passes (powers of two from min_head_ckpt_loop, and the last), and one log row per pass over the subjects.
    """
    head = copy.deepcopy(init_head).to(device)
    head.train()
    for p in head.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.head_lr, weight_decay=cfg.head_weight_decay)

    num_subjects, num_voxels = seg_all.shape
    data_device = seg_all.device
    M = min(cfg.head_voxels_per_step, num_voxels)
    amp_enabled = cfg.use_amp and device.type == "cuda"
    rows: List[Dict[str, Any]] = []
    elapsed = 0.0
    save_loops = set(geometric_steps(cfg.min_head_ckpt_loop, cfg.max_head_loops, 2))
    snapshots: Dict[int, Dict[str, torch.Tensor]] = {}

    for loop in tqdm.tqdm(range(1, cfg.max_head_loops + 1), desc=f"Head T_f={fit_steps}", leave=False):
        t_loop = time.perf_counter()
        order = torch.randperm(num_subjects, generator=torch.Generator().manual_seed(cfg.seed + loop)).tolist()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        inter = torch.zeros(num_classes, dtype=torch.float64, device=device)
        card = torch.zeros(num_classes, dtype=torch.float64, device=device)

        for s in order:
            vox = torch.randint(0, num_voxels, (M,), device=data_device)
            target = seg_all[s, vox].to(device, non_blocking=True).long()
            coords = coords_grid[vox.to(device)].unsqueeze(0)
            with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                features = decoder.features(coords, latents[s:s + 1].float())[0]
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                logits = head(features)
            loss = multiclass_focal_loss(logits, target, gamma=cfg.focal_gamma)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                loss_sum += loss.detach().to(torch.float64)
                s_inter, s_card = dice_counts(logits.argmax(dim=-1), target, num_classes)
                inter += s_inter
                card += s_card

        elapsed += time.perf_counter() - t_loop
        per_class, dice_all, dice_fg = dice_from_counts(inter.cpu().numpy(), card.cpu().numpy())
        row: Dict[str, Any] = {
            "fit_steps": fit_steps,
            "head_loop": loop,
            "focal_seg_loss": float(loss_sum.item()) / num_subjects,
            "batch_dice_all": dice_all,
            "batch_dice_fg": dice_fg,
            **{f"batch_dice_class_{c}": d for c, d in enumerate(per_class)},
            "elapsed_time_sec": round(elapsed, 3),
        }
        rows.append(row)
        log_row(wandb_run, row, step_key="head_loop", prefix="train", exclude=("fit_steps",))
        if loop in save_loops:
            snapshots[loop] = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    return snapshots, rows


def run_heads(
        dataset_dir: Path,
        run_dir: Path,
        cfg: NISFHeadsConfig,
        device: torch.device,
        epochs: Optional[List[int]] = None,
) -> None:
    """
    Fits the training latents and trains the separate heads for the training checkpoints of `run_dir`
    (all, or the given epochs).
    """
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    ckpt_paths = select_checkpoints(run_dir, epochs)
    first = torch.load(ckpt_paths[0], map_location="cpu", weights_only=False)
    tcfg = first["config"]
    train_subject_ids = list(first["train_subject_ids"])
    spatial_shape = tuple(first["spatial_shape"])
    del first

    num_classes = tcfg["num_classes"]
    seg_head_kind = tcfg.get("seg_head", "linear")
    fit_cfg = {
        "fit_voxels_per_step": cfg.fit_voxels_per_step,
        "latent_lr": cfg.latent_lr,
        "latent_init_std": cfg.latent_init_std,
        "latent_reg_weight": tcfg["latent_reg_weight"] if cfg.latent_reg_weight is None else cfg.latent_reg_weight,
    }
    save_steps = geometric_steps(cfg.min_save_step, cfg.max_fit_steps, cfg.save_step_factor)

    cached = load_training_volumes(dataset_dir, train_subject_ids, tcfg["clip_percentile"])
    data_device = device if cfg.data_on_gpu else torch.device("cpu")
    img_all = torch.stack([s.img_uint8.view(-1) for s in cached]).to(data_device)
    seg_all = torch.stack([s.seg_uint8.view(-1) for s in cached]).to(data_device)
    del cached
    coords_grid = CoordinateGridCache(device).get_coords(spatial_shape)

    print("==================================================================")
    print(f"NISF separate heads | {run_dir} | {len(train_subject_ids)} training subjects | {seg_head_kind} head | "
          f"{tcfg.get('latent_kind', 'vector')} latent")
    print(f"Checkpoints: {[p.stem for p in ckpt_paths]}")
    print(f"Latent fitting: {cfg.max_fit_steps} steps x {cfg.fit_voxels_per_step:,} voxels, kept at {save_steps}")
    print(f"Heads: {cfg.max_head_loops} passes, 1 subject x {cfg.head_voxels_per_step:,} voxels per step, "
          f"AdamW lr {cfg.head_lr:g} | W&B {cfg.wandb_mode}")
    print("==================================================================")

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)
    wandb_run = None

    try:
        for ckpt_path in ckpt_paths:
            out_dir = separate_heads_dir(run_dir, ckpt_path.stem)
            todo = [s for s in save_steps
                    if not (cfg.skip_existing and (out_dir / head_file_name(s, cfg.max_head_loops)).exists())]
            if not todo:
                print(f"{ckpt_path.stem}: all heads already trained")
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "heads_config.yml", "w") as f:
                yaml.dump({**asdict(cfg), "fit_config": fit_cfg, "save_steps": save_steps,
                           "train_checkpoint": ckpt_path.name, "seg_head": seg_head_kind}, f, default_flow_style=False)

            # on the CPU: besides the decoder it holds the training latents and their Adam moments (~3.3 GB of grids)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if list(ckpt["train_subject_ids"]) != train_subject_ids:
                raise ValueError(f"{ckpt_path.name} was trained on other subjects than {ckpt_paths[0].name}")
            epoch = int(ckpt["epoch"])
            decoder = decoder_from_checkpoint(ckpt, device)
            decoder.eval()
            for p in decoder.parameters():
                p.requires_grad_(False)

            # 1. Latents of the training subjects fitted to their images alone
            latents_path = out_dir / "train_latents.pth"
            kept: Optional[Dict[int, torch.Tensor]] = None
            if cfg.skip_existing and latents_path.exists():
                saved = torch.load(latents_path, map_location="cpu", weights_only=False)
                same_fit = all(saved["fit_config"].get(k) == fit_cfg[k] for k in FIT_KEYS)
                if same_fit and saved["subject_ids"] == train_subject_ids and set(todo) <= set(saved["latents"]):
                    kept = saved["latents"]
                    print(f"{ckpt_path.stem}: using the fitted latents in {latents_path}")
            if kept is None:
                kept, fit_rows = fit_training_latents(decoder, img_all, coords_grid, cfg, fit_cfg, tcfg,
                                                      save_steps, device)
                tmp_path = latents_path.with_suffix(".pth.tmp")
                torch.save({"train_checkpoint": ckpt_path.stem, "train_epoch": epoch, "subject_ids": train_subject_ids,
                            "fit_config": fit_cfg, "latents": kept}, tmp_path)
                tmp_path.replace(latents_path)
                pd.DataFrame(fit_rows).to_csv(out_dir / "fit_log.csv", index=False)
                last = fit_rows[-1]
                print(f"{ckpt_path.stem}: fitted {len(train_subject_ids)} training latents, weighted MSE after "
                      f"{last['fit_steps']} steps {last['mean_batch_weighted_recon_loss']:.5f}")

            # 2. One head per fitting step, on the frozen features of those latents
            for fit_steps in todo:
                wandb_run = init_run(
                    cfg,
                    run_dir,
                    job_type="heads",
                    name=f"heads-{ckpt_path.stem}-tf{fit_steps:04d}",
                    config={**asdict(cfg), "fit_config": fit_cfg, "train_checkpoint": ckpt_path.stem,
                            "train_epoch": epoch, "fit_steps": fit_steps, "seg_head": seg_head_kind,
                            "hidden_dim": int(ckpt["hidden_dim"]), "run_dir": str(run_dir)},
                    step_metrics={"head_loop": ["train"]},
                    tags=("nisf",),
                )
                snapshots, rows = train_head(decoder, decoder.seg_out, kept[fit_steps].to(device), seg_all,
                                             coords_grid, cfg, num_classes, device, wandb_run, fit_steps)
                # the last pass is written last: its file marks this T_f as done for a rerun
                for loop in sorted(snapshots):
                    torch.save({
                        "train_checkpoint": ckpt_path.stem,
                        "train_epoch": epoch,
                        "fit_steps": fit_steps,
                        "seg_head": seg_head_kind,
                        "hidden_dim": int(ckpt["hidden_dim"]),
                        "num_classes": num_classes,
                        "head_loops": loop,
                        "fit_config": fit_cfg,
                        "head_config": {k: getattr(cfg, k) for k in ("max_head_loops", "head_voxels_per_step",
                                                                     "head_lr", "head_weight_decay", "focal_gamma")},
                        "head_state_dict": snapshots[loop],
                    }, out_dir / head_file_name(fit_steps, loop))

                log_path = out_dir / "head_metrics_log.csv"
                df_new = pd.DataFrame(rows).assign(train_checkpoint=ckpt_path.stem, train_epoch=epoch)
                if log_path.exists():
                    df_old = pd.read_csv(log_path)
                    df_new = pd.concat([df_old[df_old["fit_steps"] != fit_steps], df_new], ignore_index=True)
                df_new.to_csv(log_path, index=False)
                wandb_run.finish()
                wandb_run = None
                print(f"{ckpt_path.stem} T_f={fit_steps}: focal {rows[-1]['focal_seg_loss']:.5f}, "
                      f"training-voxel Dice FG {rows[-1]['batch_dice_fg']:.4f}")

    except KeyboardInterrupt:
        print("\nInterrupted: the latents and heads saved so far are kept; rerun to continue.")
        if wandb_run is not None:
            wandb_run.finish(exit_code=1)
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="NISF separate segmentation heads (MetaSeg's Phase 2A + 2B): fit the training latents to the "
                    "images alone, then train one head per fitting step on the frozen features. "
                    "Outputs to <run_dir>/heads/."
    )
    parser.add_argument("--dataset_path", type=str, default="/vol/miltank/projects/L2R/OASIS_L2R",
                        help="OASIS_L2R folder with train/ val/ test/.")
    parser.add_argument("--run_dir", type=str, required=True, help="The run folder (<output>/cf_<X>/<run>).")
    parser.add_argument("--epochs", type=int, nargs="+", default=None,
                        help="Only these training epochs (default: every saved checkpoint).")
    parser.add_argument("--max_fit_steps", type=int, default=None, help="Latent fitting steps (default 4096).")
    parser.add_argument("--min_save_step", type=int, default=None, help="First kept fitting step (default 16).")
    parser.add_argument("--save_step_factor", type=int, default=None,
                        help="Ratio between kept steps (default 4: 16, 64, 256, 1024, 4096, as evaluate.py).")
    parser.add_argument("--fit_voxels_per_step", type=int, default=None,
                        help="Random voxels per subject and fitting step (default 250000, as evaluate.py).")
    parser.add_argument("--fit_subjects_per_step", type=int, default=None,
                        help="Subjects fitted at once (default 4; does not change the result).")
    parser.add_argument("--latent_lr", type=float, default=None, help="Latent Adam learning rate (default 1e-3).")
    parser.add_argument("--latent_reg_weight", type=float, default=None,
                        help="Latent prior weight (default: the training value).")
    parser.add_argument("--max_head_loops", type=int, default=None, help="Passes over the subjects (default 128).")
    parser.add_argument("--head_voxels_per_step", type=int, default=None,
                        help="Random voxels per head step (default 250000).")
    parser.add_argument("--head_lr", type=float, default=None, help="Head AdamW learning rate (default 5e-5).")
    parser.add_argument("--data_on_gpu", action=argparse.BooleanOptionalAction, default=None,
                        help="Keep the training volumes on the GPU (default on).")
    parser.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=None,
                        help="Keep the latents and heads already saved (default on).")
    add_wandb_arguments(parser, default_project=DEFAULT_WANDB_PROJECT)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running NISF separate heads on {device}...")

    overrides = {k: v for k, v in vars(args).items() if k in NISFHeadsConfig.__dataclass_fields__ and v is not None}
    run_heads(Path(args.dataset_path), Path(args.run_dir), NISFHeadsConfig(**overrides), device, epochs=args.epochs)
