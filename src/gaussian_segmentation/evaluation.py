"""Full-volume evaluation of the segmentation model, its reports and the saved test predictions."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from annotated_types import Gt
from monai.losses import DiceLoss
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from config.types import (
    CellIndices,
    CellVoxelIndices,
    ConfusionMatrix,
    OasisLabel,
    SampleClassDice,
    SampleMetric,
    VoxelCoords,
    VoxelIndices,
    VoxelLogProbs,
    VoxelTargets,
)
from gaussian_segmentation.models.backbones.gat import GNN1
from gaussian_segmentation.models.backbones.graph_unet import GNN3
from gaussian_segmentation.models.backbones.graphconv import GNN2

EVAL_CHUNK_SIZE = 100_000

# Test predictions of repetition 0, saved locally only, never logged to wandb
EVAL_DIR = Path("data/out/evals")
# Affine shared by all aligned OASIS L2R volumes (LIA, 1 mm)
OASIS_AFFINE = np.array(
    [
        [-1.0, 0.0, 0.0, 80.0],
        [0.0, 0.0, 1.0, -112.0],
        [0.0, -1.0, 0.0, 96.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
# Values of the error map
CORRECT = 0
BACKGROUND_AS_TISSUE = 1
TISSUE_AS_BACKGROUND = 2
TISSUE_AS_OTHER_TISSUE = 3


@dataclass
class EvaluationResult:
    """The metrics of a full-volume evaluation, in dataset order."""

    nll: float
    soft_dice: float
    mean_dice: float
    dice: SampleClassDice
    confusion: ConfusionMatrix
    psnr: SampleMetric


def control_graph_to(control_graph: dict, device: torch.device) -> dict:
    """Moves a batched control graph to the device."""
    return {key: value.to(device) for key, value in control_graph.items()}


def evaluation_queries(
        head: Literal["mlp", "ce", "ce_plus"],
        all_coords: VoxelCoords,
        cell_voxels: CellVoxelIndices,
) -> tuple[list[VoxelCoords] | list[CellIndices], VoxelIndices]:
    """Splits the queries of a full volume into chunks of about EVAL_CHUNK_SIZE voxels.

    Args:
        head (Literal["mlp", "ce", "ce_plus"]): The head type.
        all_coords (VoxelCoords): All voxel coordinates of a volume.
        cell_voxels (CellVoxelIndices): The flat voxel indices of all cells.

    Returns:
        The query chunks and the flat voxel indices in the order of the outputs.
    """
    if head != "mlp":
        cells = torch.arange(cell_voxels.shape[0], device=cell_voxels.device)

        return (
            list(cells.split(EVAL_CHUNK_SIZE // cell_voxels.shape[1])),
            cell_voxels.flatten(),
        )

    return (
        list(all_coords.split(EVAL_CHUNK_SIZE)),
        torch.arange(all_coords.shape[0], device=all_coords.device),
    )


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


def error_map(preds: OasisLabel, targets: OasisLabel) -> OasisLabel:
    """Marks the wrongly predicted voxels by the kind of error.

    Args:
        preds (OasisLabel): The predicted classes.
        targets (OasisLabel): The true classes, 0 is the background.

    Returns:
        CORRECT, BACKGROUND_AS_TISSUE, TISSUE_AS_BACKGROUND or TISSUE_AS_OTHER_TISSUE per voxel.
    """
    wrong = preds != targets
    background = targets == 0

    errors = torch.full_like(targets, CORRECT)
    errors[wrong & background] = BACKGROUND_AS_TISSUE
    errors[wrong & ~background & (preds == 0)] = TISSUE_AS_BACKGROUND
    errors[wrong & ~background & (preds != 0)] = TISSUE_AS_OTHER_TISSUE

    return errors


def save_prediction(
        save_dir: Path, sample_id: str, preds: OasisLabel, targets: OasisLabel
) -> None:
    """Saves the predicted mask and its error map as NIfTI with the OASIS affine.

    Args:
        save_dir (Path): The existing output directory of the run.
        sample_id (str): The subject, the prefix of the file names.
        preds (OasisLabel): The predicted classes.
        targets (OasisLabel): The true classes.
    """
    volumes = {"mask": preds, "error": error_map(preds, targets)}

    for name, volume in volumes.items():
        nib.save(
            nib.Nifti1Image(volume.cpu().numpy(), OASIS_AFFINE),
            save_dir / f"{sample_id}_{name}.nii.gz",
        )


@torch.no_grad()
def evaluate(
        model: GNN1 | GNN2 | GNN3,
        loader: DataLoader,
        dice_fn: DiceLoss,
        head: Literal["mlp", "ce", "ce_plus"],
        all_coords: VoxelCoords,
        cell_voxels: CellVoxelIndices,
        num_classes: Annotated[int, Gt(0)],
        device: torch.device,
        desc: str,
        save_dir: Path | None,
) -> EvaluationResult:
    """Evaluates the model on all voxels of each sample.

    Args:
        model (GNN1 | GNN2 | GNN3): The model.
        loader (DataLoader): A DataLoader with batch size 1 and no shuffling.
        dice_fn (DiceLoss): The soft Dice loss.
        head (Literal["mlp", "ce", "ce_plus"]): The head type.
        all_coords (VoxelCoords): All voxel coordinates of a volume.
        cell_voxels (CellVoxelIndices): The flat voxel indices of all cells.
        num_classes (int): Number of classes.
        device (torch.device): _.
        desc (str): Description of the progress bar.
        save_dir (Path | None): Where save_prediction writes repetition 0 of each sample,
            None to save nothing.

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
        preds = log_p.argmax(dim=1)

        nlls.append(F.nll_loss(log_p, targets).item())
        soft_dices.append(
            dice_fn(log_p.exp().mT.unsqueeze(0), targets.view(1, 1, -1)).item()
        )

        sample_confusion = confusion_matrix(preds, targets, num_classes)
        confusion += sample_confusion
        dices.append(foreground_dice(sample_confusion))
        psnrs.append(float(batch["info"]["metrics"]["psnr"][0]))

        if save_dir is not None and int(batch["info"]["repetition"][0]) == 0:
            # The outputs are in the order of the queries, back to the voxel layout
            volume = torch.empty_like(preds, dtype=torch.uint8)
            volume[order] = preds.to(torch.uint8)
            mask: OasisLabel = batch["mask"][0]

            save_prediction(
                save_dir,
                batch["info"]["sample_id"][0],
                volume.view(mask.shape).cpu(),
                mask,
            )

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
