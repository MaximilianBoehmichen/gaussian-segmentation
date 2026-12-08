"""Train the segmentation model on the Gaussians fitted by train_gaussians.py."""

import argparse
import copy
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Literal

import faiss
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from annotated_types import Gt, Interval
from monai.losses import DiceLoss
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch_geometric.loader import DataLoader
from torch_geometric.nn import summary
from torch_geometric.transforms import Compose
from tqdm import tqdm

from config.config import SegmentationConfig
from config.types import (
    CellIndices,
    CellIndicesBatch,
    CellVoxelIndices,
    ConfusionMatrix,
    GridShape,
    GridVector,
    SampleClassDice,
    SampleMetric,
    Split,
    VoxelCoords,
    VoxelCoordsBatch,
    VoxelIndices,
    VoxelIndicesBatch,
    VoxelLogProbs,
    VoxelTargets,
)
from gaussian_segmentation.dataset import GaussianGraphDataset, voxel_coords
from gaussian_segmentation.models.backbones.gat import GNN1
from gaussian_segmentation.models.backbones.graphconv import GNN2
from gaussian_segmentation.models.heads.ce import CrossAttentionHead
from gaussian_segmentation.models.heads.mlp import MLPHead
from gaussian_segmentation.transforms import AddEdgeLength, AddPosToX

# 6 Cholesky + intensity + 3 position, and 3 relative position + length
IN_CHANNELS = 10
EDGE_DIM = 4

CLASS_NAMES = ("unknown", "cortex", "subcortical_gm", "white_matter", "csf")
EVAL_CHUNK_SIZE = 100_000
FAISS_THREADS = 2
WARMUP_EPOCHS = 5
WARMUP_START_FACTOR = 0.01
MIN_LR = 1e-6


@dataclass
class EvaluationResult:
    """The metrics of a full-volume evaluation, in dataset order."""

    nll: float
    soft_dice: float
    mean_dice: float
    dice: SampleClassDice
    confusion: ConfusionMatrix
    psnr: SampleMetric


def worker_init(_: int) -> None:
    """Limits the FAISS threads of a DataLoader worker."""
    faiss.omp_set_num_threads(FAISS_THREADS)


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
    return GaussianGraphDataset(
        config.data_path,
        split,
        transforms=Compose([AddPosToX(), AddEdgeLength()]),
        cache=config.cache,
        epoch=config.fit_epoch,
        repetitions=repetitions,
        k_graph=config.k_graph,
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
        worker_init_fn=worker_init,
        # OpenMP in FAISS can deadlock in workers forked after the main process used it
        multiprocessing_context="spawn" if num_workers > 0 else None,
    )


def build_model(config: SegmentationConfig) -> GNN1 | GNN2:
    """Builds the configured backbone with the configured head.

    Args:
        config (SegmentationConfig): The training config.

    Returns:
        The model.
    """
    if config.head == "ce":
        head = CrossAttentionHead(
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


def control_graph_to(control_graph: dict, device: torch.device) -> dict:
    """Moves a batched control graph to the device."""
    return {key: value.to(device) for key, value in control_graph.items()}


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
        head: Literal["mlp", "ce"],
        all_coords: VoxelCoords,
        cell_voxels: CellVoxelIndices,
        fraction: Annotated[float, Interval(gt=0, le=1)],
        batch_size: Annotated[int, Gt(0)],
        device: torch.device,
) -> tuple[VoxelCoordsBatch | CellIndicesBatch, VoxelIndicesBatch]:
    """Samples the training queries of the head for each volume of a batch.

    Args:
        head (Literal["mlp", "ce"]): The head type.
        all_coords (VoxelCoords): All voxel coordinates of a volume.
        cell_voxels (CellVoxelIndices): The flat voxel indices of all cells.
        fraction (float): Fraction of voxels (mlp) or cells (ce) per volume.
        batch_size (int): Number of volumes.
        device (torch.device): _.

    Returns:
        The queries of the head and the flat voxel indices in the order of its output.
    """
    if head == "ce":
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


def evaluation_queries(
        head: Literal["mlp", "ce"],
        all_coords: VoxelCoords,
        cell_voxels: CellVoxelIndices,
) -> tuple[list[VoxelCoords] | list[CellIndices], VoxelIndices]:
    """Splits the queries of a full volume into chunks of about EVAL_CHUNK_SIZE voxels.

    Args:
        head (Literal["mlp", "ce"]): The head type.
        all_coords (VoxelCoords): All voxel coordinates of a volume.
        cell_voxels (CellVoxelIndices): The flat voxel indices of all cells.

    Returns:
        The query chunks and the flat voxel indices in the order of the outputs.
    """
    if head == "ce":
        cells = torch.arange(cell_voxels.shape[0], device=cell_voxels.device)

        return (
            list(cells.split(EVAL_CHUNK_SIZE // cell_voxels.shape[1])),
            cell_voxels.flatten(),
        )

    return (
        list(all_coords.split(EVAL_CHUNK_SIZE)),
        torch.arange(all_coords.shape[0], device=all_coords.device),
    )


def train_one_epoch(
        model: GNN1 | GNN2,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        dice_fn: DiceLoss,
        head: Literal["mlp", "ce"],
        all_coords: VoxelCoords,
        cell_voxels: CellVoxelIndices,
        voxel_fraction: Annotated[float, Interval(gt=0, le=1)],
        device: torch.device,
        desc: str,
) -> dict[str, float]:
    """Trains the model for one epoch on random voxel or cell subsets.

    Args:
        model (GNN1 | GNN2): The model.
        loader (DataLoader): The training DataLoader.
        optimizer (torch.optim.Optimizer): The optimizer.
        scaler (torch.amp.GradScaler): The AMP gradient scaler.
        dice_fn (DiceLoss): The soft Dice loss.
        head (Literal["mlp", "ce"]): The head type.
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


def confusion_matrix(
        preds: VoxelTargets, targets: VoxelTargets, num_classes: Annotated[int, Gt(0)]
) -> ConfusionMatrix:
    """Counts the voxels per (true class, predicted class).

    Args:
        preds (VoxelTargets): The predicted classes.
        targets (VoxelTargets): The true classes.
        num_classes (int): Number of classes.

    Returns:
        The confusion matrix on the CPU.
    """
    return (
        torch.bincount(num_classes * targets + preds, minlength=num_classes ** 2)
        .view(num_classes, num_classes)
        .cpu()
    )


def foreground_dice(confusion: ConfusionMatrix) -> torch.Tensor:
    """Computes the hard Dice per foreground class, NaN if a class is absent.

    Args:
        confusion (ConfusionMatrix): The confusion matrix of one sample.

    Returns:
        The Dice of each class except the background.
    """
    tp = confusion.diag().double()
    fp = confusion.sum(dim=0).double() - tp
    fn = confusion.sum(dim=1).double() - tp

    return (2 * tp / (2 * tp + fp + fn))[1:].float()


@torch.no_grad()
def evaluate(
        model: GNN1 | GNN2,
        loader: DataLoader,
        dice_fn: DiceLoss,
        head: Literal["mlp", "ce"],
        all_coords: VoxelCoords,
        cell_voxels: CellVoxelIndices,
        num_classes: Annotated[int, Gt(0)],
        device: torch.device,
        desc: str,
) -> EvaluationResult:
    """Evaluates the model on all voxels of each sample.

    Args:
        model (GNN1 | GNN2): The model.
        loader (DataLoader): A DataLoader with batch size 1 and no shuffling.
        dice_fn (DiceLoss): The soft Dice loss.
        head (Literal["mlp", "ce"]): The head type.
        all_coords (VoxelCoords): All voxel coordinates of a volume.
        cell_voxels (CellVoxelIndices): The flat voxel indices of all cells.
        num_classes (int): Number of classes.
        device (torch.device): _.
        desc (str): Description of the progress bar.

    Returns:
        The metrics of the evaluation.
    """
    model.eval()

    nlls, soft_dices, dices, psnrs = [], [], [], []
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    query_chunks, order = evaluation_queries(head, all_coords, cell_voxels)

    for batch in tqdm(loader, desc=desc, leave=False):
        data = batch["data"].to(device)
        control_graph = control_graph_to(batch["control_graph"], device)
        targets: VoxelTargets = batch["mask"].to(device).flatten().long()[order]

        chunks = []
        for chunk in query_chunks:
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                chunks.append(model(data, control_graph, chunk.unsqueeze(0))[0].float())

        log_p: VoxelLogProbs = torch.cat(chunks)

        nlls.append(F.nll_loss(log_p, targets).item())
        soft_dices.append(
            dice_fn(log_p.exp().mT.unsqueeze(0), targets.view(1, 1, -1)).item()
        )

        sample_confusion = confusion_matrix(log_p.argmax(dim=1), targets, num_classes)
        confusion += sample_confusion
        dices.append(foreground_dice(sample_confusion))
        psnrs.append(float(batch["info"]["metrics"]["psnr"][0]))

    dice = torch.stack(dices)

    return EvaluationResult(
        nll=float(np.mean(nlls)),
        soft_dice=float(np.mean(soft_dices)),
        mean_dice=dice.nanmean(dim=0).nanmean().item(),
        dice=dice,
        confusion=confusion,
        psnr=torch.tensor(psnrs),
    )


def dice_box_figure(dice: SampleClassDice, class_names: list[str]) -> plt.Figure:
    """Plots the distribution of the per-sample Dice of each class.

    Args:
        dice (SampleClassDice): The Dice per sample and foreground class.
        class_names (list[str]): The foreground class names.

    Returns:
        The figure.
    """
    values = [column[~column.isnan()].numpy() for column in dice.T]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(values, tick_labels=class_names, showmeans=True)
    ax.set_ylabel("Dice per sample")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    return fig


def confusion_figure(confusion: ConfusionMatrix, class_names: list[str]) -> plt.Figure:
    """Plots the confusion matrix, normalized per true class.

    Args:
        confusion (ConfusionMatrix): The summed confusion matrix.
        class_names (list[str]): All class names.

    Returns:
        The figure.
    """
    normalized = (
            confusion.double() / confusion.sum(dim=1, keepdim=True).clamp(min=1)
    ).numpy()

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(normalized, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    for row in range(normalized.shape[0]):
        for column in range(normalized.shape[1]):
            value = normalized[row, column]
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="black" if value > 0.5 else "white",
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    return fig


def metrics_log(prefix: str, result: EvaluationResult, class_names: list[str]) -> dict:
    """Builds the wandb log of an evaluation.

    Args:
        prefix (str): The prefix of the keys, "val" or "test".
        result (EvaluationResult): The evaluation.
        class_names (list[str]): All class names.

    Returns:
        The values and charts to log.
    """
    foreground = class_names[1:]
    per_class = result.dice.nanmean(dim=0)
    log: dict = {
        f"{prefix}/nll": result.nll,
        f"{prefix}/soft_dice": result.soft_dice,
        f"{prefix}/mean_dice": result.mean_dice,
    }

    for i, name in enumerate(foreground):
        values = result.dice[:, i]
        values = values[~values.isnan()]
        log[f"{prefix}_dice/{name}"] = per_class[i].item()

        if values.numel() > 0:
            log[f"{prefix}_dice_dist/{name}"] = wandb.Histogram(values.numpy())

    box = dice_box_figure(result.dice, foreground)
    matrix = confusion_figure(result.confusion, class_names)
    log[f"{prefix}_charts/dice_distribution"] = wandb.Image(box)
    log[f"{prefix}_charts/confusion_matrix"] = wandb.Image(matrix)
    plt.close(box)
    plt.close(matrix)

    sample_dice = result.dice.nanmean(dim=1)
    valid = ~(sample_dice.isnan() | result.psnr.isnan())
    table = wandb.Table(
        data=torch.stack([result.psnr[valid], sample_dice[valid]], dim=1).tolist(),
        columns=["fit_psnr", "mean_dice"],
    )
    log[f"{prefix}_charts/fit_quality_vs_dice"] = wandb.plot.scatter(
        table, "fit_psnr", "mean_dice", title=f"{prefix}: fit PSNR vs Dice"
    )

    return log


def stability_log(result: EvaluationResult, repetitions: Annotated[int, Gt(0)]) -> dict:
    """Compares the Dice spread between fits of a subject with the spread between subjects.

    Args:
        result (EvaluationResult): The test evaluation, in dataset order.
        repetitions (int): Number of fits per subject.

    Returns:
        The values and chart to log.
    """
    per_fit = result.dice.nanmean(dim=1).view(-1, repetitions)

    if repetitions < 2:
        return {}

    log: dict = {
        "test_stability/within_subject_std": per_fit.std(dim=1).mean().item(),
        "test_stability/between_subject_std": per_fit.mean(dim=1).std().item()
        if per_fit.shape[0] > 1
        else float("nan"),
    }
    ranges = per_fit.max(dim=1).values - per_fit.min(dim=1).values
    log["test_stability/per_subject_dice_range"] = wandb.Histogram(ranges.numpy())

    return log


def format_metrics(prefix: str, result: EvaluationResult, names: list[str]) -> str:
    """Formats an evaluation for the console."""
    per_class = result.dice.nanmean(dim=0).tolist()
    classes = " ".join(f"{n} {v:.4f}" for n, v in zip(names[1:], per_class))

    return (
        f"{prefix} nll {result.nll:.4f} soft_dice {result.soft_dice:.4f} "
        f"mean_dice {result.mean_dice:.4f} | {classes}"
    )


def train(config: SegmentationConfig) -> None:
    """Runs the training, the validation and the final test of the best model.

    Args:
        config (SegmentationConfig): The training config.
    """
    if config.epochs <= WARMUP_EPOCHS:
        raise ValueError(
            f"epochs ({config.epochs}) must be larger than the {WARMUP_EPOCHS} warmup epochs"
        )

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
                worker_init_fn=worker_init,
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
            if config.head == "ce"
            else all_coords[:1000].unsqueeze(0),
        )
    )

    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = SequentialLR(
        optimizer,
        [
            LinearLR(
                optimizer,
                start_factor=WARMUP_START_FACTOR,
                total_iters=WARMUP_EPOCHS,
            ),
            CosineAnnealingLR(
                optimizer, T_max=config.epochs - WARMUP_EPOCHS, eta_min=MIN_LR
            ),
        ],
        milestones=[WARMUP_EPOCHS],
    )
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
        )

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

        tqdm.write(
            f"epoch {epoch} | lr {lr:.2e} | train loss {losses['loss']:.4f} "
            f"nll {losses['nll']:.4f} dice {losses['dice']:.4f}"
        )
        tqdm.write("  " + format_metrics("val", val, class_names))

    model.load_state_dict(best_state)

    # Stops the persistent workers before the test workers start
    del train_loader, val_loader
    test_loader = build_loader(test_dataset, 1, config.num_workers)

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
        "--backbone",
        type=str,
        default="graphconv",
        choices=["gat", "graphconv"],
        help="The GNN backbone.",
    )
    parser.add_argument(
        "--head",
        type=str,
        default="ce",
        choices=["mlp", "ce"],
        help="The head, MLP or cross-attention.",
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=128, help="Width of the backbone layers."
    )
    parser.add_argument(
        "--latent_dim", type=int, default=32, help="Latent size per node."
    )
    parser.add_argument(
        "--layers", type=int, default=6, help="Number of backbone layers."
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
