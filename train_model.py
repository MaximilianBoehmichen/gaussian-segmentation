"""Train the segmentation model on the Gaussians fitted by train_gaussians.py."""

import argparse
import copy
import random
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from annotated_types import Gt, Interval
from monai.losses import DiceLoss
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader
from torch_geometric.nn import summary
from torch_geometric.transforms import Compose
from tqdm import tqdm

from config.config import SegmentationConfig
from config.types import (
    CellIndicesBatch,
    CellVoxelIndices,
    GridShape,
    GridVector,
    Split,
    VoxelCoords,
    VoxelCoordsBatch,
    VoxelIndicesBatch,
)
from gaussian_segmentation.dataset import GaussianGraphDataset, voxel_coords
from gaussian_segmentation.evaluation import (
    EVAL_DIR,
    control_graph_to,
    evaluate,
    format_metrics,
    metrics_log,
    stability_log,
)
from gaussian_segmentation.models.backbones.gat import GNN1
from gaussian_segmentation.models.backbones.graph_unet import GNN3
from gaussian_segmentation.models.backbones.graphconv import GNN2
from gaussian_segmentation.models.heads.ce import CrossAttentionHead
from gaussian_segmentation.models.heads.ce_plus import CrossAttentionPlusHead
from gaussian_segmentation.models.heads.mlp import MLPHead
from gaussian_segmentation.transforms import (
    AddControlLevels,
    AddEdgeLength,
    AddPosToX,
)

# 6 Cholesky + intensity + 3 position, and 3 relative position + length
IN_CHANNELS = 10
EDGE_DIM = 4

CLASS_NAMES = ("unknown", "cortex", "subcortical_gm", "white_matter", "csf")
MIN_LR = 1e-6


def seed_everything(seed: int) -> None:
    """Seeds Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataset(
        config: SegmentationConfig,
        split: Split,
        repetitions: Annotated[int, Gt(0)],
) -> GaussianGraphDataset:
    """Builds the dataset of a split with the transforms of the model.

    Args:
        config (SegmentationConfig): The training config.
        split (Split): Split of the dataset.
        repetitions (int): How many fits per subject to use.

    Returns:
        The dataset.
    """
    transforms = [AddPosToX(), AddEdgeLength()]

    if config.backbone == "unet":
        transforms.append(AddControlLevels())

    return GaussianGraphDataset(
        config.data_path,
        split,
        transforms=Compose(transforms),
        cache=config.cache,
        epoch=config.fit_epoch,
        repetitions=repetitions,
        k_graph=config.k_graph,
        overfit=config.overfit,
    )


def build_loader(
        dataset: GaussianGraphDataset,
        batch_size: Annotated[int, Gt(0)],
        num_workers: int,
        *,
        train: bool = False,
) -> DataLoader:
    """Builds the DataLoader of a dataset.

    Args:
        dataset (GaussianGraphDataset): The dataset.
        batch_size (int): Number of volumes per batch.
        num_workers (int): Number of DataLoader workers.
        train (bool): Whether to shuffle and to drop an incomplete last batch.

    Returns:
        The DataLoader.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        # OpenMP in FAISS can deadlock in workers forked after the main process used it
        multiprocessing_context="spawn" if num_workers > 0 else None,
    )


def build_model(config: SegmentationConfig) -> GNN1 | GNN2 | GNN3:
    """Builds the configured backbone with the configured head.

    Args:
        config (SegmentationConfig): The training config.

    Returns:
        The model.
    """
    if config.head != "mlp":
        head_class = (
            CrossAttentionPlusHead if config.head == "ce_plus" else CrossAttentionHead
        )
        head = head_class(
            config.latent_dim,
            num_classes=config.num_classes,
            hidden_dim=config.head_hidden_dim,
            num_layers=config.head_layers,
            heads=config.heads,
            rff_sigma=config.rff_sigma,
            rff_features=config.rff_features,
            dropout=config.dropout,
            attention_dropout=config.attention_dropout,
        )
    else:
        head = MLPHead(
            config.latent_dim,
            num_classes=config.num_classes,
            hidden_dim=config.head_hidden_dim,
            num_layers=config.head_layers,
        )

    if config.backbone == "graphconv":
        return GNN2(
            head,
            IN_CHANNELS,
            config.hidden_dim,
            config.latent_dim,
            config.layers,
            dropout=config.dropout,
        )

    if config.backbone == "unet":
        return GNN3(
            head,
            IN_CHANNELS,
            config.hidden_dim,
            config.latent_dim,
            dropout=config.dropout,
        )

    return GNN1(
        head,
        IN_CHANNELS,
        config.hidden_dim,
        config.latent_dim,
        config.layers,
        EDGE_DIM,
        heads=config.heads,
        dropout=config.dropout,
        attention_dropout=config.attention_dropout,
    )


def group_voxels_by_cell(
        all_coords: VoxelCoords,
        range_min: GridVector,
        spacing: GridVector,
        grid_shape: GridShape,
) -> CellVoxelIndices:
    """Groups the voxels by the cell query_control_points assigns them to.

    Args:
        all_coords (VoxelCoords): All voxel coordinates of a volume.
        range_min (GridVector): Lower bound of the coordinates.
        spacing (GridVector): Distance between control points along each axis.
        grid_shape (GridShape): Number of control points along each axis.

    Returns:
        The flat voxel indices per cell, within a cell in the order of voxel_coords.
    """
    strides = torch.stack([grid_shape[1:].prod(), grid_shape[2], grid_shape.new_ones(())])
    cells = (torch.floor((all_coords - range_min) / spacing).long() * strides).sum(dim=1)

    return torch.argsort(cells, stable=True).view(int(grid_shape.prod()), -1)


def sample_indices(
        total: Annotated[int, Gt(0)],
        num: Annotated[int, Gt(0)],
        batch_size: Annotated[int, Gt(0)],
        device: torch.device,
) -> VoxelIndicesBatch | CellIndicesBatch:
    """Samples different random voxels or cells for each volume of a batch.

    Args:
        total (int): Number of voxels or cells per volume.
        num (int): Number to sample per volume.
        batch_size (int): Number of volumes.
        device (torch.device): _.

    Returns:
        The flat indices per volume.
    """
    return torch.stack(
        [torch.randperm(total, device=device)[:num] for _ in range(batch_size)]
    )


def sample_queries(
        head: Literal["mlp", "ce", "ce_plus"],
        all_coords: VoxelCoords,
        cell_voxels: CellVoxelIndices,
        fraction: Annotated[float, Interval(gt=0, le=1)],
        batch_size: Annotated[int, Gt(0)],
        device: torch.device,
) -> tuple[VoxelCoordsBatch | CellIndicesBatch, VoxelIndicesBatch]:
    """Samples the training queries of the head for each volume of a batch.

    Args:
        head (Literal["mlp", "ce", "ce_plus"]): The head type.
        all_coords (VoxelCoords): All voxel coordinates of a volume.
        cell_voxels (CellVoxelIndices): The flat voxel indices of all cells.
        fraction (float): Fraction of voxels (mlp) or cells (ce) per volume.
        batch_size (int): Number of volumes.
        device (torch.device): _.

    Returns:
        The queries of the head and the flat voxel indices in the order of its output.
    """
    if head != "mlp":
        total_cells = cell_voxels.shape[0]
        cells = sample_indices(
            total_cells, int(total_cells * fraction), batch_size, device
        )

        return cells, cell_voxels[cells].flatten(1)

    total_voxels = all_coords.shape[0]
    indices = sample_indices(
        total_voxels, int(total_voxels * fraction), batch_size, device
    )

    return all_coords[indices], indices


def train_one_epoch(
        model: GNN1 | GNN2 | GNN3,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        dice_fn: DiceLoss,
        head: Literal["mlp", "ce", "ce_plus"],
        all_coords: VoxelCoords,
        cell_voxels: CellVoxelIndices,
        voxel_fraction: Annotated[float, Interval(gt=0, le=1)],
        device: torch.device,
        desc: str,
) -> dict[str, float]:
    """Trains the model for one epoch on random voxel or cell subsets.

    Args:
        model (GNN1 | GNN2 | GNN3): The model.
        loader (DataLoader): The training DataLoader.
        optimizer (torch.optim.Optimizer): The optimizer.
        scaler (torch.amp.GradScaler): The AMP gradient scaler.
        dice_fn (DiceLoss): The soft Dice loss.
        head (Literal["mlp", "ce", "ce_plus"]): The head type.
        all_coords (VoxelCoords): All voxel coordinates of a volume.
        cell_voxels (CellVoxelIndices): The flat voxel indices of all cells.
        voxel_fraction (float): Fraction of voxels (mlp) or cells (ce) per sample and step.
        device (torch.device): _.
        desc (str): Description of the progress bar.

    Returns:
        The mean losses of the epoch.
    """
    model.train()

    totals = {"loss": 0.0, "nll": 0.0, "dice": 0.0}
    steps = 0

    progress = tqdm(loader, desc=desc, leave=False)

    for batch in progress:
        data = batch["data"].to(device)
        control_graph = control_graph_to(batch["control_graph"], device)
        masks = batch["mask"].to(device)

        queries, indices = sample_queries(
            head, all_coords, cell_voxels, voxel_fraction, data.num_graphs, device
        )
        targets = masks.flatten(1).gather(1, indices).long()

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            log_p = model(data, control_graph, queries)
            nll = F.nll_loss(log_p.flatten(0, 1), targets.flatten())
            dice = dice_fn(log_p.exp().mT, targets.unsqueeze(1))
            loss = nll + dice

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        values = {"loss": loss.item(), "nll": nll.item(), "dice": dice.item()}
        totals = {key: totals[key] + values[key] for key in totals}
        steps += 1
        progress.set_postfix({key: f"{value:.4f}" for key, value in values.items()})

    return {key: value / max(steps, 1) for key, value in totals.items()}


def train(config: SegmentationConfig) -> None:
    """Runs the training, the validation and the final test of the best model.

    Args:
        config (SegmentationConfig): The training config.
    """
    seed_everything(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}...")

    class_names = (
        list(CLASS_NAMES)
        if config.num_classes == len(CLASS_NAMES)
        else [f"class_{i}" for i in range(config.num_classes)]
    )

    train_dataset = build_dataset(config, "train", config.repetitions)
    val_dataset = build_dataset(config, "val", 1)
    test_dataset = build_dataset(config, "test", config.repetitions)

    train_loader = build_loader(
        train_dataset, config.batch_size, config.num_workers, train=True
    )
    val_loader = build_loader(val_dataset, 1, config.num_workers)

    probe = next(
        iter(
            DataLoader(
                train_dataset,
                batch_size=1,
                num_workers=1,
                multiprocessing_context="spawn",
            )
        )
    )
    spatial_shape = tuple(probe["mask"].shape[1:])
    all_coords = voxel_coords(spatial_shape, device)

    probe_graph = control_graph_to(probe["control_graph"], device)
    cell_voxels = group_voxels_by_cell(
        all_coords,
        probe_graph["range_min"][0],
        probe_graph["spacing"][0],
        probe_graph["grid_shape"][0],
    )

    model = build_model(config).to(device)
    print(
        summary(
            model,
            probe["data"].to(device),
            probe_graph,
            torch.arange(2, device=device).unsqueeze(0)
            if config.head != "mlp"
            else all_coords[:1000].unsqueeze(0),
        )
    )

    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=MIN_LR)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    dice_fn = DiceLoss(
        to_onehot_y=True, softmax=False, include_background=False, batch=False
    )

    run_config = {k: v for k, v in asdict(config).items() if k != "data_path"}
    wandb.init(
        project=config.wandb_project,
        entity=config.wandb_entity,
        mode=config.wandb_mode,
        config={**run_config, "device": device.type},
    )
    save_dir = EVAL_DIR / f"{wandb.run.name}_{datetime.now():%Y%m%d-%H%M%S}"

    best_dice = float("-inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in tqdm(range(config.epochs), desc="epochs"):
        lr = scheduler.get_last_lr()[0]

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        losses = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            dice_fn,
            config.head,
            all_coords,
            cell_voxels,
            config.voxel_fraction,
            device,
            f"train {epoch}",
        )
        scheduler.step()

        if not config.overfit or epoch % 100 == 0:
            val = evaluate(
                model,
                val_loader,
                dice_fn,
                config.head,
                all_coords,
                cell_voxels,
                config.num_classes,
                device,
                f"val {epoch}",
                None,
            )

            tqdm.write(
                f"epoch {epoch} | lr {lr:.2e} | train loss {losses['loss']:.4f} "
                f"nll {losses['nll']:.4f} dice {losses['dice']:.4f}"
            )
            tqdm.write("  " + format_metrics("val", val, class_names))

            if val.mean_dice > best_dice:
                best_dice = val.mean_dice
                best_state = copy.deepcopy(model.state_dict())

        log = {
            "epoch": epoch,
            "lr": lr,
            **{f"train/{key}": value for key, value in losses.items()},
            **metrics_log("val", val, class_names),
            "val/best_mean_dice": best_dice,
        }

        if device.type == "cuda":
            log["gpu/mem_peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9

        wandb.log(log)

    model.load_state_dict(best_state)

    # Stops the persistent workers before the test workers start
    del train_loader, val_loader
    test_loader = build_loader(test_dataset, 1, config.num_workers)
    save_dir.mkdir(parents=True, exist_ok=True)

    test = evaluate(
        model,
        test_loader,
        dice_fn,
        config.head,
        all_coords,
        cell_voxels,
        config.num_classes,
        device,
        "test",
        save_dir,
    )
    wandb.log(
        {
            **metrics_log("test", test, class_names),
            **stability_log(test, config.repetitions),
        }
    )
    tqdm.write(format_metrics("test", test, class_names))

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a segmentation model on fitted Gaussians.",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Output directory of train_gaussians.py.",
    )
    parser.add_argument(
        "--epochs", type=int, default=50, help="Number of training epochs."
    )
    parser.add_argument(
        "--batch_size", type=int, default=8, help="Number of volumes per step."
    )
    parser.add_argument(
        "--num_workers", type=int, default=8, help="DataLoader workers."
    )
    parser.add_argument("--seed", type=int, default=848577, help="Random seed.")
    parser.add_argument(
        "--fit_epoch",
        type=int,
        default=1000,
        help="Saved snapshot of the Gaussian fitting.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=10,
        help="Fits per subject for train and test, val uses 1.",
    )
    parser.add_argument(
        "--k_graph", type=int, default=16, help="Neighbors per Gaussian."
    )
    parser.add_argument(
        "--voxel_fraction",
        type=float,
        default=0.1,
        help="Fraction of voxels (mlp) or cells (ce) per sample and training step.",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Lazily cache the samples in memory, shared between the workers.",
    )
    parser.add_argument(
        "--overfit",
        action="store_true",
        help="Train, validate and test on the first train/ subject.",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="graphconv",
        choices=["gat", "graphconv", "unet"],
        help="The GNN backbone.",
    )
    parser.add_argument(
        "--head",
        type=str,
        default="ce",
        choices=["mlp", "ce", "ce_plus"],
        help="The head: MLP, cross-attention, or cross-attention with the rendered intensity per voxel.",
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=128, help="Width of the backbone layers."
    )
    parser.add_argument(
        "--latent_dim", type=int, default=32, help="Latent size per node."
    )
    parser.add_argument(
        "--layers", type=int, default=6, help="Number of backbone layers, unused by the unet."
    )
    parser.add_argument(
        "--heads", type=int, default=4, help="Attention heads of the GATv2 layers and the ce head."
    )
    parser.add_argument("--dropout", type=float, default=0.0, help="Feature dropout.")
    parser.add_argument(
        "--attention_dropout",
        type=float,
        default=0.0,
        help="Dropout of the attention weights.",
    )
    parser.add_argument(
        "--head_hidden_dim", type=int, default=128, help="Width of the head."
    )
    parser.add_argument(
        "--head_layers",
        type=int,
        default=2,
        help="Layers of the head (mlp: linear layers, ce: cross-attention blocks).",
    )
    parser.add_argument(
        "--rff_sigma",
        type=float,
        default=0.1,
        help="Standard deviation of the RFF frequencies of the ce head, in 1/voxel.",
    )
    parser.add_argument(
        "--rff_features",
        type=int,
        default=64,
        help="Number of RFF frequencies of the ce head.",
    )
    parser.add_argument(
        "--num_classes", type=int, default=5, help="Number of output classes."
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="gaussian-segmentation",
        help="The wandb project.",
    )
    parser.add_argument(
        "--wandb_entity", type=str, default=None, help="The wandb entity."
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default="online",
        choices=["online", "offline", "disabled"],
    )

    args = parser.parse_args()

    train(SegmentationConfig(**{**vars(args), "data_path": Path(args.data_path)}))
