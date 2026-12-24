"""
NISF baseline, training: an auto-decoder on the OASIS training split.

One shared decoder (a SIREN conditioned on a per-subject latent code, nisf_common.NISFDecoder) is trained
jointly with one latent code per training subject. Each step takes `subjects_per_step` subjects and
`voxels_per_subject` random voxels of each:

    loss = weighted MSE(intensity) + seg_loss_weight * focal(labels)
           + latent_reg_weight * mean(z^2) + decoder_l2_weight * sum(w^2)

The reconstruction and focal losses are MetaSeg's (background-weighted MSE, focal gamma 3); the latent prior
and decoder L2 follow the CMR_representations auto-decoder. The latent codes are updated with SparseAdam,
so only the subjects of a step move.

Segmentation head (--seg_head): "linear", one linear layer as in the NISF paper (default), or "mlp", MetaSeg's
2-layer head, Linear(h, h) -> LeakyReLU -> Linear(h, C). Either is trained jointly with the decoder and latents.

Latent (--latent_kind): "vector", one code per subject as in the NISF paper (default), or "grid", a grid of codes
per subject that the decoder reads interpolated at each coordinate. The grid holds
num_voxels / latent_compression_factor values (default 10%, as a 10%-compressed representation of the volume).

Parameter budget: the decoder's width is set so that the decoder without its segmentation head has
num_voxels / compression_factor parameters (default 10%). The segmentation head (like MetaSeg's) and the
latents are not counted, so both heads get the same decoder width.

Test-time latent fitting and evaluation: evaluate.py.

Outputs, in <output_path>/cf_<X>/<run_name or start timestamp>/train/:
    checkpoints/train_epoch_XXXX.pth   at the epochs of --checkpoint_epochs (default 0, 32, 128, 512, 2048) and the
                                       last epoch; epoch 0 is the untrained decoder, the no-training reference
    train_latest.pth                   at every checkpoint and at least every --latest_save_minutes
                                       (continue with --resume_from)
    train_config.yml, train_metrics_log.csv
W&B: one run per training run (resuming continues it), train/* against `epoch`.
"""

import argparse
import math
import os
import random
import shutil
import signal
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import tqdm
import yaml

from nisf_common import (
    DEFAULT_LATENT_DIM,
    DEFAULT_WANDB_PROJECT,
    LATENT_ADAM_EPS,
    LATENT_KINDS,
    CoordinateGridCache,
    NISFDecoder,
    SEG_HEADS,
    add_wandb_arguments,
    bcss,
    decoder_width_for_budget,
    dice_counts,
    dice_from_counts,
    flush_metrics_csv,
    init_run,
    is_checkpoint_epoch,
    latent_grid_shape_for_budget,
    log_row,
    multiclass_focal_loss,
    load_subjects,
    psnr_from_mse,
    run_group,
    weighted_reconstruction_loss,
)

torch.set_float32_matmul_precision('high')


@dataclass
class NISFTrainConfig:
    """Hyperparameters of NISF training."""
    compression_factor: float = 10.0            # Voxels per decoder parameter, seg head excluded (10 = 10%)
    latent_kind: str = "vector"                 # "vector": one code per subject (NISF paper); "grid": a grid of codes
    latent_dim: Optional[int] = None            # Size of the code the decoder reads; None = 128 (vector), 32 (grid)
    latent_compression_factor: float = 10.0     # Grid only: voxels per latent value of a subject (10 = 10%)
    num_hidden_layers: int = 5                  # Sine layers, as in MetaSeg
    seg_head: str = "linear"                    # "linear" (NISF paper) or "mlp" (MetaSeg's 2-layer head); not in the budget
    omega_0: float = 30.0
    in_dim: int = 3
    out_dim: int = 1
    num_classes: int = 5                        # aligned_seg4.nii.gz classes: 0 (bg), 1, 2, 3, 4
    max_train_subjects: int = -1                # -1 = all training subjects
    dataset: str = "oasis"                      # "oasis" or "bcss"; for BCSS, bcss.configure sets the fields that differ
    bcss_ignored_codes: Optional[List[int]] = None  # BCSS: nonzero mask codes ignored like code 0
    ignore_index: Optional[int] = None          # Label excluded from the focal loss and the Dice (BCSS: 255)
    has_background: bool = True                 # Class 0 is background, not in the foreground Dice (BCSS: False)
    budget_values: Optional[int] = None         # Size both compression factors refer to (None = the subject's own)
    seed: int = 42

    # Optimization
    max_epochs: int = 2048                      # Passes over the training subjects
    # Checkpoints (validated and given separate heads downstream), plus the last epoch; epoch 0 = untrained decoder,
    # the no-training reference (decided 2026-12-19)
    checkpoint_epochs: Tuple[int, ...] = (0, 32, 128, 512, 2048)
    # train_latest.pth is also written when this long has passed since the last time. Not after every epoch: with
    # latent grids the file is ~3.3 GB (394 grids and their two Adam moments).
    latest_save_minutes: float = 10.0
    subjects_per_step: int = 4
    voxels_per_subject: int = 250_000           # Random voxels per subject and step (~3.6% of a volume)
    decoder_lr: float = 1e-4                    # Adam
    latent_lr: float = 1e-3                     # SparseAdam; each latent only moves when its subject is sampled
    latent_init_std: float = 1e-2
    latent_reg_weight: float = 1e-1             # * mean(z^2) over the values of the step's latents
    decoder_l2_weight: float = 1e-5             # * sum(w^2) over the decoder's parameters

    # Losses (MetaSeg's)
    seg_loss_weight: float = 1.0
    focal_gamma: float = 3.0
    bg_recon_weight: float = 0.1
    bg_threshold: float = 1e-5

    # Data & hardware
    clip_percentile: float = 99.95              # Same preprocessing as MetaSeg
    data_on_gpu: bool = True                    # All training volumes on the GPU as uint8 (~5.4 GB for 394 subjects)
    pin_cached_memory: bool = True              # Pin the volumes in CPU RAM when data_on_gpu is off
    use_amp: bool = True                        # bfloat16 autocast

    # Weights & Biases
    wandb_project: str = DEFAULT_WANDB_PROJECT
    wandb_entity: Optional[str] = None
    wandb_mode: str = "online"                  # "online", "offline" or "disabled"


def resolve_resume_run_dir(resume_from: Path) -> Optional[Path]:
    """
    Finds the run folder of a training checkpoint (`<run>/train/train_latest.pth` or
    `<run>/train/checkpoints/train_epoch_XXXX.pth`).

    Args:
        resume_from (Path): The checkpoint.

    Returns:
        Optional[Path]: `<run>`, or None if the checkpoint is not inside a `<run>/train/` folder.
    """
    parent = resume_from.resolve().parent
    if parent.name == "checkpoints":
        parent = parent.parent
    return parent.parent if parent.name == "train" else None


def save_latest(
        latest_path: Path,
        decoder: NISFDecoder,
        latents: nn.Embedding,
        decoder_opt: torch.optim.Optimizer,
        latent_opt: torch.optim.Optimizer,
        cfg: NISFTrainConfig,
        run_name: str,
        train_subject_ids: List[str],
        spatial_shape: List[int],
        epoch: int,
        elapsed_opt_time_sec: float,
        metrics_history: List[Dict[str, Any]],
) -> None:
    """
    Writes the training state after `epoch` epochs to `latest_path`, through a temporary file so a job
    killed while saving leaves the previous state intact.
    """
    payload = {
        "epoch": epoch,
        "run_name": run_name,
        "config": asdict(cfg),
        "hidden_dim": decoder.hidden_dim,
        "latent_grid_shape": None if decoder.latent_grid_shape is None else list(decoder.latent_grid_shape),
        "spatial_shape": spatial_shape,
        "train_subject_ids": train_subject_ids,
        "elapsed_optimization_time_sec": elapsed_opt_time_sec,
        "decoder_state_dict": decoder.state_dict(),
        "latents": latents.weight.detach().cpu().clone(),
        "decoder_optimizer_state_dict": decoder_opt.state_dict(),
        "latent_optimizer_state_dict": latent_opt.state_dict(),
        "metrics_history": metrics_history,
    }
    tmp_path = latest_path.with_suffix(".pth.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, latest_path)


def run_training(
        dataset_dir: Path,
        output_dir: Path,
        cfg: NISFTrainConfig,
        device: torch.device,
        resume_from: Optional[Path] = None,
        run_name: Optional[str] = None,
) -> None:
    """
    Trains the NISF decoder and the training latents inside `<output_dir>/cf_<X>/<run>/train/`.

    `run_name` replaces the start timestamp as the run folder name (a folder that already has checkpoints is
    refused). With `resume_from`, training continues in that checkpoint's run folder.
    """
    if cfg.latent_kind not in LATENT_KINDS:
        raise ValueError(f"latent_kind must be one of {LATENT_KINDS}, got {cfg.latent_kind!r}")
    if cfg.latent_dim is None:
        cfg.latent_dim = DEFAULT_LATENT_DIM[cfg.latent_kind]
    for name in ("subjects_per_step", "voxels_per_subject", "max_epochs", "latent_dim"):
        if getattr(cfg, name) < 1:
            raise ValueError(f"{name} must be >= 1, got {getattr(cfg, name)}")

    run_name = run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = output_dir / f"cf_{cfg.compression_factor:g}" / run_name
    if resume_from is not None:
        if not resume_from.exists():
            raise FileNotFoundError(f"Checkpoint to resume from does not exist: {resume_from}")
        resumed_run_dir = resolve_resume_run_dir(resume_from)
        if resumed_run_dir is None:
            raise ValueError(f"{resume_from} is not inside a '<run>/train/' folder")
        run_dir = resumed_run_dir
        run_name = run_dir.name
    elif any((run_dir / "train" / "checkpoints").glob("train_epoch_*.pth")):
        raise FileExistsError(
            f"{run_dir} already has training checkpoints: continue it with --resume_from "
            f"{run_dir / 'train' / 'train_latest.pth'} or pick another --run_name."
        )

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    cached = load_subjects(dataset_dir, "train", asdict(cfg), max_subjects=cfg.max_train_subjects)
    spatial_shape = cached[0].spatial_shape
    if any(s.spatial_shape != spatial_shape for s in cached):
        raise ValueError("All training volumes must have the same shape")
    train_subject_ids = [s.subject_id for s in cached]
    num_subjects = len(cached)
    num_voxels = int(np.prod(spatial_shape))

    data_device = device if cfg.data_on_gpu else torch.device("cpu")
    img_all = torch.stack([s.img_uint8 for s in cached]).to(data_device)            # (N, V, out_dim) uint8
    seg_all = torch.stack([s.seg_uint8.view(-1) for s in cached]).to(data_device)   # (N, V) uint8
    if data_device.type == "cpu" and cfg.pin_cached_memory and torch.cuda.is_available():
        img_all, seg_all = img_all.pin_memory(), seg_all.pin_memory()
    del cached
    coords_grid = CoordinateGridCache(device).get_coords(spatial_shape)               # (V, 3) in [-1, 1]

    hidden_dim, target_params, budget_params = decoder_width_for_budget(
        num_voxels=num_voxels,
        compression_factor=cfg.compression_factor,
        latent_dim=cfg.latent_dim,
        num_hidden_layers=cfg.num_hidden_layers,
        in_dim=cfg.in_dim,
        out_dim=cfg.out_dim,
        budget_values=cfg.budget_values,
    )
    grid_shape: Optional[Tuple[int, ...]] = None
    latent_target = latent_numel = cfg.latent_dim      # values of one subject's latent
    if cfg.latent_kind == "grid":
        grid_shape, latent_target, latent_numel = latent_grid_shape_for_budget(
            spatial_shape, cfg.latent_dim, cfg.latent_compression_factor, cfg.budget_values)
    decoder = NISFDecoder(
        latent_dim=cfg.latent_dim,
        hidden_dim=hidden_dim,
        num_hidden_layers=cfg.num_hidden_layers,
        num_classes=cfg.num_classes,
        in_dim=cfg.in_dim,
        out_dim=cfg.out_dim,
        omega_0=cfg.omega_0,
        seg_head=cfg.seg_head,
        latent_grid_shape=grid_shape,
    ).to(device)
    seg_head_params = sum(p.numel() for p in decoder.seg_out.parameters())
    decoder_params = sum(p.numel() for p in decoder.parameters())
    # one row per subject: its code, or its grid flattened (viewed as decoder.latent_shape in the step)
    latents = nn.Embedding(num_subjects, latent_numel, sparse=True).to(device)
    with torch.no_grad():
        latents.weight.normal_(0.0, cfg.latent_init_std)

    decoder_opt = torch.optim.Adam(decoder.parameters(), lr=cfg.decoder_lr)
    latent_opt = torch.optim.SparseAdam(list(latents.parameters()), lr=cfg.latent_lr,
                                        eps=LATENT_ADAM_EPS[cfg.latent_kind])

    start_epoch = 1
    elapsed_opt_time = 0.0
    metrics_history: List[Dict[str, Any]] = []
    resume_history: List[Dict[str, Any]] = []

    train_dir = run_dir / "train"
    ckpt_dir = train_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config_path = train_dir / "train_config.yml"
    latest_path = train_dir / "train_latest.pth"
    csv_path = train_dir / "train_metrics_log.csv"

    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        if ckpt["train_subject_ids"] != train_subject_ids:
            raise ValueError("The checkpoint was trained on other subjects (check --max_train_subjects)")
        ckpt_latent_kind = ckpt["config"].get("latent_kind", "vector")
        if ckpt_latent_kind != cfg.latent_kind:
            raise ValueError(f"The checkpoint has a {ckpt_latent_kind} latent, not a {cfg.latent_kind} one "
                             f"(pass --latent_kind {ckpt_latent_kind})")
        if int(ckpt["hidden_dim"]) != hidden_dim:
            raise ValueError(f"The checkpoint's decoder width {ckpt['hidden_dim']} differs from {hidden_dim}")
        ckpt_seg_head = ckpt["config"].get("seg_head", "linear")
        if ckpt_seg_head != cfg.seg_head:
            raise ValueError(f"The checkpoint has seg head '{ckpt_seg_head}', not '{cfg.seg_head}' "
                             f"(pass --seg_head {ckpt_seg_head})")
        if tuple(ckpt["latents"].shape) != tuple(latents.weight.shape):
            raise ValueError(f"The checkpoint's latents {tuple(ckpt['latents'].shape)} differ from "
                             f"{tuple(latents.weight.shape)} (check --latent_dim and --latent_compression_factor)")
        decoder.load_state_dict(ckpt["decoder_state_dict"])
        with torch.no_grad():
            latents.weight.copy_(ckpt["latents"].to(device))
        decoder_opt.load_state_dict(ckpt["decoder_optimizer_state_dict"])
        latent_opt.load_state_dict(ckpt["latent_optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        elapsed_opt_time = float(ckpt["elapsed_optimization_time_sec"])
        metrics_history = list(ckpt.get("metrics_history", []))
        del ckpt   # with latent grids it holds ~3.3 GB on the GPU (the grids and their Adam moments)
        if config_path.exists():
            with open(config_path) as f:
                resume_history = list((yaml.safe_load(f) or {}).get("resume_history", []))
        resume_history.append({
            "checkpoint": str(resume_from),
            "resumed_at": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
            "start_epoch": start_epoch,
        })
        print(f"Resumed from {resume_from} at epoch {start_epoch}")

    config_dict: Dict[str, Any] = asdict(cfg)
    config_dict.update({
        "checkpoint_epochs": sorted(int(e) for e in cfg.checkpoint_epochs),   # a list, so yaml.safe_load reads it
        "run_name": run_name,
        "hidden_dim": hidden_dim,
        "budget_params": budget_params,             # decoder without the segmentation head
        "target_budget_params": target_params,
        "seg_head_params": seg_head_params,         # not counted in the budget
        "decoder_params": decoder_params,           # budget_params + seg_head_params
        "latent_grid_shape": None if grid_shape is None else list(grid_shape),
        "latent_params_per_subject": latent_numel,  # not counted in the budget; a grid has a budget of its own
        "target_latent_params_per_subject": latent_target,
        "spatial_shape": list(spatial_shape),
        "num_train_subjects": num_subjects,
        "train_subject_ids": train_subject_ids,
    })
    if resume_history:
        config_dict["resume_history"] = resume_history
    with open(config_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)

    wandb_run = init_run(
        cfg,
        run_dir,
        job_type="train",
        name=f"train-{run_dir.name}",
        config={**{k: v for k, v in config_dict.items() if k != "train_subject_ids"}, "run_dir": str(run_dir)},
        step_metrics={"epoch": ["train"]},
        run_id=f"{run_group(run_dir)}-train",
        tags=("nisf",),
    )

    steps_per_epoch = math.ceil(num_subjects / cfg.subjects_per_step)
    amp_enabled = cfg.use_amp and device.type == "cuda"
    is_cuda = device.type == "cuda"
    M = cfg.voxels_per_subject

    print("==================================================================")
    print(f"NISF training | run {run_dir}")
    num_values = num_voxels * cfg.out_dim
    print(f"Subjects {num_subjects} | volume {tuple(spatial_shape)} ({num_voxels:,} voxels)")
    print(f"Decoder width {hidden_dim} | budget {budget_params:,} params (target {target_params:,}, "
          f"{num_values / budget_params:.2f}x) | not counted: {cfg.seg_head} seg head {seg_head_params:,}")
    if grid_shape is None:
        print(f"Latents: {num_subjects} vectors of {cfg.latent_dim}")
    else:
        print(f"Latents: {num_subjects} grids of {cfg.latent_dim} x {' x '.join(map(str, grid_shape))} = "
              f"{latent_numel:,} values (target {latent_target:,}, {num_values / latent_numel:.2f} image values per value)")
    print(f"Epochs {start_epoch}..{cfg.max_epochs} | {steps_per_epoch} steps of "
          f"{cfg.subjects_per_step} x {M:,} voxels | W&B {cfg.wandb_mode}")
    print("==================================================================")

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)
    interrupted = False
    latest_epoch = start_epoch - 1                  # the epoch train_latest.pth holds
    t_latest = time.perf_counter()

    if resume_from is None and 0 in cfg.checkpoint_epochs:
        # the untrained decoder and latents, as the no-training reference (MetaSeg keeps its loop 0 the same way)
        save_latest(latest_path, decoder, latents, decoder_opt, latent_opt, cfg, run_name,
                    train_subject_ids, list(spatial_shape), 0, 0.0, metrics_history)
        shutil.copyfile(latest_path, ckpt_dir / "train_epoch_0000.pth")
        print("Saved train_epoch_0000.pth (untrained)")

    try:
        for epoch in range(start_epoch, cfg.max_epochs + 1):
            t_epoch = time.perf_counter()
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)

            generator = torch.Generator().manual_seed(cfg.seed + epoch)
            order = torch.randperm(num_subjects, generator=generator)

            sums = torch.zeros(6, dtype=torch.float64, device=device)   # recon, focal, lat_reg, dec_reg, total, mse
            inter = torch.zeros(cfg.num_classes, dtype=torch.float64, device=device)
            card = torch.zeros(cfg.num_classes, dtype=torch.float64, device=device)
            opt_time = 0.0

            for subj_idx in tqdm.tqdm(order.split(cfg.subjects_per_step), desc=f"Epoch {epoch}", leave=False):
                t_step = time.perf_counter()
                b = subj_idx.numel()
                subj_data = subj_idx.to(data_device)
                vox = torch.randint(0, num_voxels, (b, M), device=data_device)

                target_img = img_all[subj_data[:, None], vox].to(device, non_blocking=True)
                target_seg = seg_all[subj_data[:, None], vox].to(device, non_blocking=True)
                target_img = target_img.reshape(-1, cfg.out_dim).float() * (1.0 / 255.0)
                target_seg = target_seg.reshape(-1).long()
                coords = coords_grid[vox.to(device).reshape(-1)].view(b, M, -1)

                z = latents(subj_idx.to(device)).view(b, *decoder.latent_shape)   # (b, D) or (b, D, g0, g1, g2)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    recon, logits = decoder(coords, z)
                recon = recon.reshape(-1, cfg.out_dim)
                logits = logits.reshape(-1, cfg.num_classes)

                l_recon = weighted_reconstruction_loss(recon, target_img, cfg.bg_recon_weight, cfg.bg_threshold)
                l_seg = multiclass_focal_loss(logits, target_seg, gamma=cfg.focal_gamma,
                                              ignore_index=cfg.ignore_index)
                l_lat = cfg.latent_reg_weight * z.pow(2).mean()
                l_dec = cfg.decoder_l2_weight * sum(p.pow(2).sum() for p in decoder.parameters())
                loss = l_recon + cfg.seg_loss_weight * l_seg + l_lat + l_dec

                decoder_opt.zero_grad(set_to_none=True)
                latent_opt.zero_grad(set_to_none=True)
                loss.backward()
                decoder_opt.step()
                latent_opt.step()

                with torch.no_grad():
                    mse = (recon.float().clamp(0.0, 1.0) - target_img).pow(2).mean()
                    sums += torch.stack([l_recon, l_seg, l_lat, l_dec, loss, mse]).detach().to(torch.float64)
                    s_inter, s_card = dice_counts(logits.argmax(dim=-1), target_seg, cfg.num_classes,
                                                  cfg.ignore_index)
                    inter += s_inter
                    card += s_card
                opt_time += time.perf_counter() - t_step

            means = (sums / steps_per_epoch).tolist()
            per_class, dice_all, dice_fg = dice_from_counts(inter.cpu().numpy(), card.cpu().numpy(),
                                                             cfg.has_background)
            elapsed_opt_time += opt_time
            ckpt_name = f"train_epoch_{epoch:04d}.pth" if is_checkpoint_epoch(
                epoch, cfg.checkpoint_epochs, cfg.max_epochs) else ""

            row: Dict[str, Any] = {
                "epoch": epoch,
                "steps": epoch * steps_per_epoch,
                "elapsed_optimization_time_sec": round(elapsed_opt_time, 3),
                "epoch_time_sec": round(time.perf_counter() - t_epoch, 3),
                "recon_loss": means[0],
                "focal_seg_loss": means[1],
                "latent_reg_loss": means[2],
                "decoder_reg_loss": means[3],
                "total_loss": means[4],
                "batch_psnr_db": psnr_from_mse(means[5]),
                "batch_dice_all": dice_all,
                "batch_dice_fg": dice_fg,
                **{f"batch_dice_class_{c}": d for c, d in enumerate(per_class)},
                "latent_norm_mean": float(latents.weight.detach().norm(dim=1).mean().item()),
                "peak_vram_mb": float(torch.cuda.max_memory_allocated(device)) / 2 ** 20 if is_cuda else 0.0,
                "reserved_vram_mb": float(torch.cuda.max_memory_reserved(device)) / 2 ** 20 if is_cuda else 0.0,
                "compression_factor": cfg.compression_factor,
                "hidden_dim": hidden_dim,
                "checkpoint_file": ckpt_name,
            }
            metrics_history.append(row)

            if ckpt_name or time.perf_counter() - t_latest >= cfg.latest_save_minutes * 60.0:
                save_latest(latest_path, decoder, latents, decoder_opt, latent_opt, cfg, run_name,
                            train_subject_ids, list(spatial_shape), epoch, elapsed_opt_time, metrics_history)
                latest_epoch = epoch
                t_latest = time.perf_counter()
            if ckpt_name:
                shutil.copyfile(latest_path, ckpt_dir / ckpt_name)

            flush_metrics_csv(csv_path, metrics_history)
            log_row(wandb_run, row, step_key="epoch", prefix="train",
                    exclude=("steps", "compression_factor", "hidden_dim"))

            print(
                f"Epoch {epoch:04d}/{cfg.max_epochs} | Recon {means[0]:.5f} | Focal {means[1]:.5f} | "
                f"PSNR {row['batch_psnr_db']:.2f} dB | Dice FG {dice_fg:.4f} | "
                f"|z| {row['latent_norm_mean']:.3f} | {row['epoch_time_sec']:.1f}s | "
                f"VRAM {row['peak_vram_mb']:.0f} MB" + (f" | saved {ckpt_name}" if ckpt_name else "")
            )

    except KeyboardInterrupt:
        # nothing half-finished is saved: train_latest.pth holds the last epoch it was written after
        interrupted = True
        flush_metrics_csv(csv_path, metrics_history)
        if latest_path.exists():
            print(f"\nInterrupted. Continue from epoch {latest_epoch} with --resume_from {latest_path}")
        else:
            print("\nInterrupted before the first save: nothing to continue from")

    wandb_run.finish(exit_code=1 if interrupted else 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="NISF baseline training (auto-decoder) on full-resolution OASIS volumes. "
                    "Outputs to <output_path>/cf_<X>/<run>/train/."
    )
    parser.add_argument("--dataset_path", type=str, default="/vol/miltank/projects/L2R/OASIS_L2R",
                        help="OASIS_L2R folder with train/ val/ test/.")
    parser.add_argument("--output_path", type=str, default="/vol/miltank/projects/stol_gaussian_representations/results/OASIS/nisf",
                        help="Root of the NISF runs.")
    parser.add_argument("--compression_factor", type=float, default=None,
                        help="Voxels per decoder parameter (default 10; the segmentation head and the "
                             "latents are not counted).")
    parser.add_argument("--latent_kind", type=str, default=None, choices=list(LATENT_KINDS),
                        help="A subject's latent: 'vector', one code (NISF paper, default), or 'grid', a grid of "
                             "codes interpolated at each coordinate. Not counted in the decoder's budget.")
    parser.add_argument("--latent_dim", type=int, default=None,
                        help="Size of the code the decoder reads (default 128 for a vector, 32 for a grid).")
    parser.add_argument("--latent_compression_factor", type=float, default=None,
                        help="Grid only: voxels per latent value of a subject (default 10 = 10%% of the voxels).")
    parser.add_argument("--seg_head", type=str, default=None, choices=list(SEG_HEADS),
                        help="Segmentation head: 'linear' (NISF paper, default) or 'mlp' (MetaSeg's 2-layer head, "
                             "trained jointly here). Not counted in the budget.")
    parser.add_argument("--max_epochs", type=int, default=None, help="Training epochs (default 2048).")
    parser.add_argument("--checkpoint_epochs", type=int, nargs="+", default=None,
                        help="Epochs with a checkpoint, besides the last (default 0 32 128 512 2048; 0 = untrained).")
    parser.add_argument("--latest_save_minutes", type=float, default=None,
                        help="Also write train_latest.pth when this long has passed (default 10; 0 = every epoch).")
    parser.add_argument("--subjects_per_step", type=int, default=None, help="Subjects per step (default 4).")
    parser.add_argument("--voxels_per_subject", type=int, default=None,
                        help="Random voxels per subject and step (default 250000).")
    parser.add_argument("--decoder_lr", type=float, default=None, help="Decoder Adam learning rate (default 1e-4).")
    parser.add_argument("--latent_lr", type=float, default=None, help="Latent SparseAdam learning rate (default 1e-3).")
    parser.add_argument("--latent_reg_weight", type=float, default=None, help="Latent prior weight (default 0.1).")
    parser.add_argument("--seg_loss_weight", type=float, default=None, help="Focal loss weight (default 1).")
    parser.add_argument("--max_train_subjects", type=int, default=None, help="Cap on training subjects (-1 = all).")
    parser.add_argument("--data_on_gpu", action=argparse.BooleanOptionalAction, default=None,
                        help="Keep all training volumes on the GPU (default on).")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Training checkpoint to continue from (in its run folder; --output_path is ignored).")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Run folder name instead of the start timestamp; ignored with --resume_from.")
    bcss.add_dataset_arguments(parser)
    add_wandb_arguments(parser, default_project=DEFAULT_WANDB_PROJECT)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running NISF training on {device}...")

    overrides = {k: v for k, v in vars(args).items() if k in NISFTrainConfig.__dataclass_fields__ and v is not None}
    train_cfg = NISFTrainConfig(**overrides)
    bcss.configure(train_cfg, train_cfg.dataset, args.bcss_ignored_codes)
    run_training(
        Path(args.dataset_path),
        Path(args.output_path),
        train_cfg,
        device,
        resume_from=Path(args.resume_from) if args.resume_from is not None else None,
        run_name=args.run_name,
    )
