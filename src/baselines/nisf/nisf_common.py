"""
Shared parts of the NISF baseline (Neural Implicit Segmentation Functions, an auto-decoder): the
latent-conditioned SIREN decoder and its segmentation heads, its width for a parameter budget, the per-subject
latent (one code, or a grid of codes interpolated at each coordinate), test-time latent fitting, Dice bookkeeping,
the full-volume PSNR / Dice evaluation and the separate heads of train_heads.py.

Data loading, the losses and the W&B helper come from ../meta_learning, so both INR baselines see
exactly the same preprocessed volumes (transpose, 99.95th-percentile clipping, uint8) and losses.
"""

import itertools
import math
import time
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

META_LEARNING_DIR = Path(__file__).resolve().parent.parent / "meta_learning"
if str(META_LEARNING_DIR) not in sys.path:
    sys.path.append(str(META_LEARNING_DIR))

import bcss  # noqa: E402  (needs the path above)
from stage1 import (  # noqa: E402
    CachedSubjectUint8,
    CoordinateGridCache,
    SineLayer,
    discover_split_subjects,
    flush_metrics_csv,
    multiclass_focal_loss,
    preload_subjects_as_uint8,
    weighted_reconstruction_loss,
)
from wandb_logging import add_wandb_arguments, init_run, log_row, run_group  # noqa: E402

__all__ = [
    "CachedSubjectUint8", "CoordinateGridCache", "bcss", "load_subjects", "DEFAULT_LATENT_DIM", "DEFAULT_WANDB_PROJECT", "LATENT_ADAM_EPS",
    "LATENT_KINDS", "NISFDecoder", "SEG_HEADS", "add_wandb_arguments", "decoder_from_checkpoint",
    "decoder_param_count", "decoder_width_for_budget", "dice_counts", "dice_from_counts", "discover_split_subjects",
    "evaluate_full_volume", "fit_latents", "flush_metrics_csv", "init_run", "is_checkpoint_epoch",
    "latent_grid_shape_for_budget", "load_separate_heads", "log_row", "make_seg_head",
    "geometric_steps", "sample_latent_grid", "select_checkpoints", "separate_heads_dir",
    "multiclass_focal_loss", "preload_subjects_as_uint8", "psnr_from_mse", "run_group",
    "weighted_reconstruction_loss",
]

DEFAULT_WANDB_PROJECT = "gaussian-segmentation-nisf"

# Segmentation heads on the decoder's last sine layer:
#   "linear"  one linear layer, as in the NISF paper (both outputs are single linear layers)
#   "mlp"     MetaSeg's head: Linear(h, h) -> LeakyReLU(0.01) -> Linear(h, C), here trained jointly with the decoder
SEG_HEADS = ("linear", "mlp")

# A subject's latent:
#   "vector"  one code of latent_dim numbers for the whole volume, as in the NISF paper
#   "grid"    a grid of codes (latent_dim, g0, g1, g2) over the volume; the decoder reads the code interpolated at
#             each coordinate. Its size follows a budget of its own, see latent_grid_shape_for_budget
LATENT_KINDS = ("vector", "grid")
DEFAULT_LATENT_DIM = {"vector": 128, "grid": 32}

# Adam's epsilon for the latents. The losses are means over the sampled voxels, and a grid point only sees the
# voxels around it (~0.04% of the volume), so its gradients are several orders of magnitude smaller than a
# vector's and would otherwise sink to the default epsilon as the fit improves, which shrinks the steps.
LATENT_ADAM_EPS = {"vector": 1e-8, "grid": 1e-15}


def load_subjects(
        dataset_dir: Path,
        split: str,
        train_config: Dict[str, Any],
        names: Optional[Sequence[str]] = None,
        max_subjects: int = -1,
        pin_memory: bool = False,
        for_evaluation: bool = False,
) -> List[Any]:
    """
    Loads the subjects of a split (OASIS volumes or BCSS tiles, by the run's `dataset`) into CPU RAM.

    Args:
        dataset_dir (Path): Folder with train/ val/ test/.
        split (str): The split.
        train_config (Dict[str, Any]): Config of the training run (dataset, clip_percentile, ...).
        names (Optional[Sequence[str]]): Exactly these subjects, in this order (None = the whole split).
        max_subjects (int): Only the first subjects (<= 0: all).
        pin_memory (bool): Pin the tensors.
        for_evaluation (bool): BCSS: load the tiles' places in their source images, and check them.

    Returns:
        List[Any]: Subjects with subject_id, spatial_shape, img_uint8 (V, out_dim) and seg_uint8 (V,).
    """
    if train_config.get("dataset", "oasis") == "bcss":
        tiles = bcss.load_split(dataset_dir, split, train_config["bcss_ignored_codes"], names=names,
                                max_tiles=max_subjects, with_manifest=for_evaluation, pin_memory=pin_memory)
        if for_evaluation:
            bcss.StitchedScorer(tiles, train_config["num_classes"], torch.device("cpu")).check_overlaps()
        return tiles

    folders = discover_split_subjects(dataset_dir / split)
    if not folders:
        raise FileNotFoundError(f"No subjects found in {dataset_dir / split}")
    if names is not None:
        by_name = {p.name: p for p in folders}
        missing = [s for s in names if s not in by_name]
        if missing:
            raise FileNotFoundError(f"{len(missing)} subjects of the run are not in {dataset_dir / split}: {missing[:5]}")
        folders = [by_name[s] for s in names]
    if max_subjects > 0:
        folders = folders[:max_subjects]
    return preload_subjects_as_uint8(folders, clip_percentile=train_config["clip_percentile"], pin_memory=pin_memory)


def latent_grid_shape_for_budget(
        spatial_shape: Sequence[int],
        channels: int,
        latent_compression_factor: float,
        budget_values: Optional[int] = None,
) -> Tuple[Tuple[int, ...], int, int]:
    """
    Finds the latent grid whose number of values, channels * g0 * g1 * g2, is closest to
    num_voxels / latent_compression_factor, with the same downsampling along every axis as far as whole grid
    points allow (the grid points sit on the volume's corners and evenly in between).

    Args:
        spatial_shape (Sequence[int]): Volume shape.
        channels (int): Size of the code at each grid point.
        latent_compression_factor (float): Voxels per latent value (10 = 10% of the voxel count).
        budget_values (Optional[int]): Used instead of the voxel count, to size a grid as for another dataset.

    Returns:
        Tuple[Tuple[int, ...], int, int]: (grid shape, target number of values, actual number of values).
    """
    if channels < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")
    if latent_compression_factor <= 0.0:
        raise ValueError("latent_compression_factor must be strictly positive.")
    num_voxels = math.prod(spatial_shape)
    target = max(1, int(round((budget_values or num_voxels) / latent_compression_factor)))
    scale = (target / (channels * num_voxels)) ** (1.0 / len(spatial_shape))     # grid points per voxel, per axis
    ideal = [s * scale for s in spatial_shape]
    options = [sorted({min(s, max(2, math.floor(v))), min(s, max(2, math.ceil(v)))})
               for s, v in zip(spatial_shape, ideal)]

    def cost(grid: Tuple[int, ...]) -> Tuple[int, float]:
        return abs(channels * math.prod(grid) - target), sum((g / v - 1.0) ** 2 for g, v in zip(grid, ideal))

    grid_shape = min(itertools.product(*options), key=cost)
    return tuple(grid_shape), target, channels * math.prod(grid_shape)


def sample_latent_grid(grid: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """
    Trilinear (2D: bilinear) interpolation of latent grids at coordinates. The coordinates -1 and 1 (the first and last voxel
    of an axis) are the first and last grid point of that axis.

    Args:
        grid (torch.Tensor): Latent grids (B, C, g0, g1, g2), with g0, g1, g2 along the volume's axes 0, 1, 2
            (images: (B, C, g0, g1)).
        coords (torch.Tensor): Coordinates in [-1, 1] of shape (B, M, 3) or (B, M, 2), in the order of the axes.

    Returns:
        torch.Tensor: The codes at the coordinates (B, M, C), float32.
    """
    # grid_sample reads a coordinate as (x, y, z) = (last, middle, first) axis of the grid
    in_dim = coords.shape[-1]
    points = coords.flip(-1).view(*coords.shape[:2], *[1] * (in_dim - 1), in_dim)   # (B, M, 1, 1, 3) or (B, M, 1, 2)
    with torch.autocast(coords.device.type, enabled=False):
        codes = F.grid_sample(grid.float(), points.float(), mode="bilinear", padding_mode="border",
                              align_corners=True)                                # (B, C, M, 1, 1) or (B, C, M, 1)
    return codes.flatten(2).transpose(1, 2)


def decoder_param_count(
        hidden_dim: int,
        latent_dim: int,
        num_hidden_layers: int,
        num_classes: int,
        in_dim: int = 3,
        out_dim: int = 1,
        include_seg_head: bool = True,
        seg_head: str = "linear",
) -> int:
    """
    Counts the parameters of `NISFDecoder` (the latent codes are not part of it).

    Args:
        hidden_dim (int): Width h of the sine layers.
        latent_dim (int): Size D of the latent code the decoder reads (a grid's channels).
        num_hidden_layers (int): Number of sine layers L.
        num_classes (int): Number of segmentation classes C.
        in_dim (int): Coordinate dimensionality.
        out_dim (int): Intensity channels.
        include_seg_head (bool): Count the segmentation head.
        seg_head (str): "linear": (h + 1) C; "mlp": (h + 1) h + (h + 1) C.

    Returns:
        int: (in + D) h + h  +  (L - 1)(h^2 + h)  +  (h + 1) out  [+  the segmentation head].
    """
    if seg_head not in SEG_HEADS:
        raise ValueError(f"seg_head must be one of {SEG_HEADS}, got {seg_head!r}")
    h = hidden_dim
    count = (
        (in_dim + latent_dim) * h + h
        + (num_hidden_layers - 1) * (h * h + h)
        + (h + 1) * out_dim
    )
    if include_seg_head:
        count += (h + 1) * num_classes + ((h + 1) * h if seg_head == "mlp" else 0)
    return count


def decoder_width_for_budget(
        num_voxels: int,
        compression_factor: float,
        latent_dim: int,
        num_hidden_layers: int,
        in_dim: int = 3,
        out_dim: int = 1,
        budget_values: Optional[int] = None,
) -> Tuple[int, int, int]:
    """
    Finds the decoder width whose parameter count is closest to (num_voxels * out_dim) / compression_factor.
    The sine layers and the intensity output count. The segmentation output layer does not (like MetaSeg's
    segmentation head), and neither do the per-subject latent codes.

    Args:
        num_voxels (int): Voxels of one volume.
        compression_factor (float): Voxels per budgeted parameter (10 = 10% of the voxel count).
        latent_dim (int): Size D of the latent code the decoder reads (a grid's channels).
        num_hidden_layers (int): Number of sine layers L (>= 2).
        in_dim (int): Coordinate dimensionality.
        out_dim (int): Intensity channels.
        budget_values (Optional[int]): Used instead of num_voxels * out_dim, to size a model as for another dataset.

    Returns:
        Tuple[int, int, int]: (hidden_dim, target_params, budget_params), budget_params without the seg layer.
    """
    if num_hidden_layers < 2:
        raise ValueError("num_hidden_layers must be >= 2.")
    if compression_factor <= 0.0:
        raise ValueError("compression_factor must be strictly positive.")

    def budget_params(width: int) -> int:
        return decoder_param_count(width, latent_dim, num_hidden_layers, 0, in_dim, out_dim, include_seg_head=False)

    target = max(1, int(round((budget_values or num_voxels * out_dim) / compression_factor)))
    a = float(num_hidden_layers - 1)
    b = float(in_dim + latent_dim + 1 + (num_hidden_layers - 1) + out_dim)
    c = float(out_dim - target)
    raw_h = (-b + math.sqrt(max(0.0, b * b - 4.0 * a * c))) / (2.0 * a)

    candidates = [w for w in (math.floor(raw_h), math.ceil(raw_h)) if w >= 16] or [16]
    hidden_dim = min(candidates, key=lambda w: abs(budget_params(w) - target))
    return hidden_dim, target, budget_params(hidden_dim)


def make_seg_head(hidden_dim: int, num_classes: int, kind: str) -> nn.Module:
    """
    A segmentation head on the decoder's last sine layer (PyTorch's default initialization, as in MetaSeg).

    Args:
        hidden_dim (int): Feature width h.
        num_classes (int): Number of classes C.
        kind (str): "linear" (Linear(h, C)) or "mlp" (MetaSeg's head, meta_learning/phase3.py: build_seg_head).

    Returns:
        nn.Module: The head.
    """
    if kind not in SEG_HEADS:
        raise ValueError(f"seg_head must be one of {SEG_HEADS}, got {kind!r}")
    if kind == "mlp":
        return nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )
    return nn.Linear(hidden_dim, num_classes)


class NISFDecoder(nn.Module):
    """
    Shared NISF decoder: a SIREN whose input is a coordinate concatenated with the subject's latent code,
    with two outputs on the last sine layer: the intensity (a linear layer) and the class logits (a linear
    layer as in the NISF paper, or MetaSeg's 2-layer MLP head; see SEG_HEADS).

    The latent code is one vector per subject, or, with `latent_grid_shape`, the subject's latent grid
    interpolated at the coordinate (see LATENT_KINDS). The decoder itself is the same for both.

    The first layer is applied as W_x x + (W_z z + b). With a vector, the latent part is computed once per
    subject instead of once per voxel; this equals a linear layer on the concatenation [x, z].
    """

    def __init__(
            self,
            latent_dim: int,
            hidden_dim: int,
            num_hidden_layers: int = 5,
            num_classes: int = 5,
            in_dim: int = 3,
            out_dim: int = 1,
            omega_0: float = 30.0,
            seg_head: str = "linear",
            latent_grid_shape: Optional[Sequence[int]] = None,
    ) -> None:
        """
        Initializes the decoder with SIREN initialization (the segmentation head keeps PyTorch's default
        initialization, as in MetaSeg).

        The coordinate columns and the bias of the first layer get the usual SIREN first-layer bound
        1 / in_dim (as in MetaSeg's coordinate-only SIREN); with the bound 1 / (in_dim + latent_dim) of a
        plain first layer, the latent's fan-in would lower the coordinate frequencies 40-fold.
        The latent columns keep the bound 1 / (in_dim + latent_dim).

        Args:
            latent_dim (int): Size D of the latent code the decoder reads (a grid's channels).
            hidden_dim (int): Width h of the sine layers.
            num_hidden_layers (int): Number of sine layers L.
            num_classes (int): Number of segmentation classes C.
            in_dim (int): Coordinate dimensionality.
            out_dim (int): Intensity channels.
            omega_0 (float): SIREN frequency factor.
            seg_head (str): "linear" or "mlp" (see SEG_HEADS).
            latent_grid_shape (Optional[Sequence[int]]): Grid (g0, g1, g2), or (g0, g1) for images, of a subject's
                latent; None = one vector.
        """
        if seg_head not in SEG_HEADS:
            raise ValueError(f"seg_head must be one of {SEG_HEADS}, got {seg_head!r}")
        if latent_grid_shape is not None and len(latent_grid_shape) != in_dim:
            raise ValueError(f"latent_grid_shape needs {in_dim} axes, got {tuple(latent_grid_shape)}")
        super().__init__()
        self.latent_dim = latent_dim
        self.latent_grid_shape = None if latent_grid_shape is None else tuple(int(g) for g in latent_grid_shape)
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        self.num_classes = num_classes
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.omega_0 = omega_0
        self.seg_head = seg_head

        self.first_layer = SineLayer(in_dim + latent_dim, hidden_dim, is_first=True, omega_0=omega_0)
        with torch.no_grad():
            coord_bound = 1.0 / in_dim
            self.first_layer.linear.weight[:, :in_dim].uniform_(-coord_bound, coord_bound)
            self.first_layer.linear.bias.uniform_(-coord_bound, coord_bound)

        self.hidden_layers = nn.Sequential(*[
            SineLayer(hidden_dim, hidden_dim, is_first=False, omega_0=omega_0)
            for _ in range(num_hidden_layers - 1)
        ])

        self.recon_out = nn.Linear(hidden_dim, out_dim)
        recon_bound = math.sqrt(6.0 / hidden_dim) / omega_0
        with torch.no_grad():
            self.recon_out.weight.uniform_(-recon_bound, recon_bound)
            self.recon_out.bias.zero_()

        self.seg_out = make_seg_head(hidden_dim, num_classes, seg_head)

    @property
    def latent_shape(self) -> Tuple[int, ...]:
        """Shape of one subject's latent: (latent_dim,), or (latent_dim, g0, g1, g2) for a grid."""
        return (self.latent_dim,) + (self.latent_grid_shape or ())

    @property
    def latent_kind(self) -> str:
        """"vector" or "grid" (see LATENT_KINDS)."""
        return "vector" if self.latent_grid_shape is None else "grid"

    def forward(self, coords: torch.Tensor, latents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decodes the coordinates of B subjects.

        Args:
            coords (torch.Tensor): Coordinates in [-1, 1] of shape (B, M, in_dim).
            latents (torch.Tensor): The subjects' latents of shape (B, *latent_shape).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Intensities (B, M, out_dim) and class logits (B, M, C).
        """
        features = self.features(coords, latents)
        return self.recon_out(features), self.seg_out(features)

    def features(self, coords: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """
        The last sine layer's features, on which both outputs sit.

        Args:
            coords (torch.Tensor): Coordinates in [-1, 1] of shape (B, M, in_dim).
            latents (torch.Tensor): The subjects' latents of shape (B, *latent_shape): one code (B, latent_dim) per
                subject, or one grid (B, latent_dim, g0, g1, g2) per subject, interpolated at the coordinates.

        Returns:
            torch.Tensor: Features of shape (B, M, hidden_dim).
        """
        weight = self.first_layer.linear.weight
        bias = self.first_layer.linear.bias
        pre_coords = F.linear(coords, weight[:, :self.in_dim])
        if latents.dim() == 2:
            pre_latent = F.linear(latents, weight[:, self.in_dim:], bias).unsqueeze(1)
        else:
            pre_latent = F.linear(sample_latent_grid(latents, coords), weight[:, self.in_dim:], bias)
        features = torch.sin(self.omega_0 * (pre_coords + pre_latent))
        return self.hidden_layers(features)


def decoder_from_checkpoint(ckpt: Dict[str, Any], device: torch.device) -> NISFDecoder:
    """
    Rebuilds the decoder of a training checkpoint (train.py) with its weights.

    Args:
        ckpt (Dict[str, Any]): The loaded checkpoint. Checkpoints older than the latent grid have no
            "latent_grid_shape" and hold a vector-latent decoder.
        device (torch.device): Device of the decoder.

    Returns:
        NISFDecoder: The decoder, in training mode, its parameters requiring gradients.
    """
    tcfg = ckpt["config"]
    decoder = NISFDecoder(
        latent_dim=tcfg["latent_dim"],
        hidden_dim=int(ckpt["hidden_dim"]),
        num_hidden_layers=tcfg["num_hidden_layers"],
        num_classes=tcfg["num_classes"],
        in_dim=tcfg["in_dim"],
        out_dim=tcfg["out_dim"],
        omega_0=tcfg["omega_0"],
        seg_head=tcfg.get("seg_head", "linear"),
        latent_grid_shape=ckpt.get("latent_grid_shape"),
    ).to(device)
    decoder.load_state_dict(ckpt["decoder_state_dict"])
    return decoder


def is_checkpoint_epoch(epoch: int, checkpoint_epochs: Sequence[int], max_epochs: int) -> bool:
    """
    Whether a training epoch gets a checkpoint: the epochs listed, and the last one.

    Args:
        epoch (int): Completed epochs.
        checkpoint_epochs (Sequence[int]): Epochs with a checkpoint.
        max_epochs (int): Total epochs of the run.

    Returns:
        bool: True if this epoch gets a checkpoint.
    """
    return epoch == max_epochs or epoch in set(checkpoint_epochs)


def psnr_from_mse(mse: float) -> float:
    """PSNR in dB of intensities in [0, 1] (100 dB for a perfect match)."""
    return 10.0 * math.log10(1.0 / mse) if mse > 0.0 else 100.0


def dice_counts(
        pred: torch.Tensor,
        target: torch.Tensor,
        num_classes: int,
        ignore_index: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Per-class Dice counts of a set of voxels.

    Args:
        pred (torch.Tensor): Predicted labels (N,), long.
        target (torch.Tensor): True labels (N,), long.
        num_classes (int): Number of classes C.
        ignore_index (Optional[int]): Voxels with this true label are left out, prediction included.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Intersections |P_c ∩ T_c| and cardinalities |P_c| + |T_c|, each (C,) float64.
    """
    if ignore_index is not None:
        valid = target != ignore_index
        pred, target = pred[valid], target[valid]
    inter = torch.bincount(target[pred == target], minlength=num_classes)[:num_classes]
    card = (
        torch.bincount(pred, minlength=num_classes)[:num_classes]
        + torch.bincount(target, minlength=num_classes)[:num_classes]
    )
    return inter.to(torch.float64), card.to(torch.float64)


def dice_from_counts(
        inter: np.ndarray,
        card: np.ndarray,
        has_background: bool = True,
) -> Tuple[List[float], float, float]:
    """
    Dice per class, over all classes and over the foreground classes, from accumulated counts.
    Like MetaSeg's Phase 3, a class absent from both prediction and ground truth scores 1.0.

    Args:
        inter (np.ndarray): Intersections per class (C,).
        card (np.ndarray): Cardinalities per class (C,).
        has_background (bool): False = every class is a real one, see bcss.dice_without_background.

    Returns:
        Tuple[List[float], float, float]: (per-class Dice, mean Dice, mean foreground Dice).
    """
    if not has_background:
        return bcss.dice_without_background(inter, card)
    eps = 1e-6
    per_class = [1.0 if c == 0.0 else float((2.0 * i + eps) / (c + eps)) for i, c in zip(inter, card)]
    dice_all = float(np.mean(per_class))
    dice_fg = float(np.mean(per_class[1:])) if len(per_class) > 1 else dice_all
    return per_class, dice_all, dice_fg


@torch.no_grad()
def evaluate_full_volume(
        decoder: NISFDecoder,
        latent: torch.Tensor,
        coords_flat: torch.Tensor,
        img_u8: torch.Tensor,
        seg_u8: torch.Tensor,
        spatial_shape: Tuple[int, int, int],
        num_classes: int,
        amp_enabled: bool,
        chunk_size: int = 500_000,
        return_volumes: bool = False,
        extra_seg_heads: Optional[Dict[str, nn.Module]] = None,
        ignore_index: Optional[int] = None,
        has_background: bool = True,
        logits_callback: Optional[Callable[[str, int, torch.Tensor], None]] = None,
) -> Dict[str, Any]:
    """
    Decodes every voxel of one subject in chunks: PSNR of the intensities (clamped to [0, 1]) and Dice
    of the argmax labels against the ground truth, for the decoder's own head and any extra heads applied
    to the same features.

    Args:
        decoder (NISFDecoder): The decoder.
        latent (torch.Tensor): The subject's latent (1, *decoder.latent_shape).
        coords_flat (torch.Tensor): Coordinate grid (N_voxels, in_dim) in [-1, 1].
        img_u8 (torch.Tensor): True intensities (N_voxels, 1), uint8, on the decoder's device.
        seg_u8 (torch.Tensor): True labels (N_voxels,), uint8, on the decoder's device.
        spatial_shape (Tuple[int, int, int]): Volume shape.
        num_classes (int): Number of classes C.
        amp_enabled (bool): Use bfloat16 autocast.
        chunk_size (int): Voxels per forward pass.
        return_volumes (bool): Also return the reconstructed and predicted volumes (CPU numpy).
        extra_seg_heads (Optional[Dict[str, nn.Module]]): Further segmentation heads on the decoder's features, by name.
        ignore_index (Optional[int]): Voxels with this true label count in no Dice, prediction included.
        has_background (bool): False = every class is a real one, see bcss.dice_without_background.
        logits_callback (Optional[Callable]): Called with (head name, "" for the decoder's own; first voxel; logits)
            for every chunk.

    Returns:
        Dict[str, Any]: full_vol_mse, full_vol_psnr_db, full_vol_dice_all, full_vol_dice_fg, dice_per_class,
        and recon_vol (float32) / pred_seg_vol (uint8) of shape `spatial_shape` if requested.
        "extra_heads" maps each extra head's name to its full_vol_dice_all, full_vol_dice_fg, dice_per_class
        (and pred_seg_vol if requested).
    """
    device_type = coords_flat.device.type
    num_voxels = coords_flat.shape[0]
    heads: Dict[str, nn.Module] = {"": decoder.seg_out, **(extra_seg_heads or {})}
    sq_err_sum = torch.zeros((), dtype=torch.float64, device=coords_flat.device)
    inter = {k: torch.zeros(num_classes, dtype=torch.float64, device=coords_flat.device) for k in heads}
    card = {k: torch.zeros(num_classes, dtype=torch.float64, device=coords_flat.device) for k in heads}
    recon_chunks: List[torch.Tensor] = []
    seg_chunks: Dict[str, List[torch.Tensor]] = {k: [] for k in heads}

    for start in range(0, num_voxels, chunk_size):
        end = min(start + chunk_size, num_voxels)
        with torch.amp.autocast(device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            features = decoder.features(coords_flat[start:end].unsqueeze(0), latent)[0]
            recon = decoder.recon_out(features)
            logits = {k: head(features) for k, head in heads.items()}

        pred_img = recon.float().clamp(0.0, 1.0)
        target_img = img_u8[start:end].float() * (1.0 / 255.0)
        sq_err_sum += (pred_img - target_img).pow(2).sum(dtype=torch.float64)
        if return_volumes:
            recon_chunks.append(pred_img.cpu())

        target_cls = seg_u8[start:end].long()
        for k, head_logits in logits.items():
            pred_cls = head_logits.argmax(dim=-1)
            if logits_callback is not None:
                logits_callback(k, start, head_logits)
            c_inter, c_card = dice_counts(pred_cls, target_cls, num_classes, ignore_index)
            inter[k] += c_inter
            card[k] += c_card
            if return_volumes:
                seg_chunks[k].append(pred_cls.to(torch.uint8).cpu())

    def _head_result(k: str) -> Dict[str, Any]:
        per_class, dice_all, dice_fg = dice_from_counts(inter[k].cpu().numpy(), card[k].cpu().numpy(),
                                                         has_background)
        out: Dict[str, Any] = {"full_vol_dice_all": dice_all, "full_vol_dice_fg": dice_fg, "dice_per_class": per_class}
        if return_volumes:
            out["pred_seg_vol"] = torch.cat(seg_chunks[k]).view(*spatial_shape).numpy().astype(np.uint8)
        return out

    mse = float(sq_err_sum.item()) / float(img_u8.numel())   # per value: RGB has 3 per pixel
    result: Dict[str, Any] = {"full_vol_mse": mse, "full_vol_psnr_db": psnr_from_mse(mse), **_head_result("")}
    result["extra_heads"] = {k: _head_result(k) for k in heads if k != ""}
    if return_volumes:
        result["recon_vol"] = bcss.as_image_array(torch.cat(recon_chunks), spatial_shape).astype(np.float32)
    return result


def fit_latents(
        decoder: NISFDecoder,
        img_u8: torch.Tensor,
        coords_grid: torch.Tensor,
        num_steps: int,
        voxels_per_step: int,
        latent_lr: float,
        latent_init_std: float,
        latent_reg_weight: float,
        bg_recon_weight: float,
        bg_threshold: float,
        amp_enabled: bool,
        callback_steps: Optional[Set[int]] = None,
        callback: Optional[Callable[[int, torch.Tensor, float, float], None]] = None,
        decoder_optimizer: Optional[torch.optim.Optimizer] = None,
) -> torch.Tensor:
    """
    Test-time latent fitting: fits a new latent (a code or a grid of codes, as the decoder was trained with)
    to each of B images alone (no labels), with Adam on
    the background-weighted MSE of `voxels_per_step` random voxels plus the latent prior. The decoder only
    changes if `decoder_optimizer` is given (its parameters must then require gradients).

    Each subject's loss is its own weighted MSE + latent_reg_weight * mean(z^2), and the B losses are summed.
    Adam works element by element, so every latent follows the same trajectory as when its subject is fitted
    alone (apart from the random voxels): B only changes the speed. evaluate.py (validation subjects) and
    train_heads.py (training subjects) both fit with this function, so the separate heads see features from
    the same procedure as at test time.

    Args:
        decoder (NISFDecoder): The decoder.
        img_u8 (torch.Tensor): Images (B, N_voxels, out_dim), uint8, on the decoder's device.
        coords_grid (torch.Tensor): Coordinate grid (N_voxels, in_dim) in [-1, 1].
        num_steps (int): Fitting steps.
        voxels_per_step (int): Random voxels per subject and step.
        latent_lr (float): Adam learning rate of the latents.
        latent_init_std (float): Standard deviation of the latents' Gaussian initialization.
        latent_reg_weight (float): Weight of the latent prior mean(z^2).
        bg_recon_weight (float): Weight of background voxels in the MSE.
        bg_threshold (float): Intensity at or below which a voxel is background.
        amp_enabled (bool): Use bfloat16 autocast.
        callback_steps (Optional[Set[int]]): Steps after which `callback` is called.
        callback (Optional[Callable]): callback(step, latents (B, *decoder.latent_shape) detached, step's mean
            weighted MSE, fit seconds).
        decoder_optimizer (Optional[torch.optim.Optimizer]): Also fine-tune the decoder with it (B must be 1).

    Returns:
        torch.Tensor: The fitted latents (B, *decoder.latent_shape), detached.
    """
    num_subjects, num_voxels = img_u8.shape[0], img_u8.shape[1]
    if decoder_optimizer is not None and num_subjects != 1:
        raise ValueError("A decoder fine-tuned at test time belongs to one subject: fit one subject at a time")
    device = coords_grid.device
    M = min(voxels_per_step, num_voxels)
    out_dim = img_u8.shape[-1]
    callback_steps = callback_steps or set()

    latents = nn.Parameter(torch.randn(num_subjects, *decoder.latent_shape, device=device) * latent_init_std)
    latent_opt = torch.optim.Adam([latents], lr=latent_lr, eps=LATENT_ADAM_EPS[decoder.latent_kind])
    rows = torch.arange(num_subjects, device=device)[:, None]
    fit_time = 0.0

    for step in range(1, num_steps + 1):
        t_step = time.perf_counter()
        vox = torch.randint(0, num_voxels, (num_subjects, M), device=device)
        target = img_u8[rows, vox].float() * (1.0 / 255.0)                     # (B, M, out_dim)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            recon = decoder.recon_out(decoder.features(coords_grid[vox], latents))
        l_recon = weighted_reconstruction_loss(recon.reshape(-1, out_dim), target.reshape(-1, out_dim),
                                               bg_recon_weight, bg_threshold)
        loss = num_subjects * (l_recon + latent_reg_weight * latents.pow(2).mean())

        latent_opt.zero_grad(set_to_none=True)
        if decoder_optimizer is not None:
            decoder_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        latent_opt.step()
        if decoder_optimizer is not None:
            decoder_optimizer.step()
        fit_time += time.perf_counter() - t_step

        if callback is not None and step in callback_steps:
            callback(step, latents.detach(), float(l_recon.item()), fit_time)

    return latents.detach()


def geometric_steps(first: int, last: int, factor: int = 2) -> List[int]:
    """
    first, first * factor, first * factor^2, ... up to `last`, and `last` itself: the steps or passes that are
    scored or saved (e.g. 16, 64, 256, 1024, 4096 for first 16, factor 4, last 4096).

    Args:
        first (int): First step (>= 1).
        last (int): Last step.
        factor (int): Ratio between consecutive steps (>= 2).

    Returns:
        List[int]: The steps, increasing.
    """
    if first < 1 or factor < 2:
        raise ValueError(f"need first >= 1 and factor >= 2, got first={first}, factor={factor}")
    steps = []
    step = first
    while step < last:
        steps.append(step)
        step *= factor
    return steps + [last]


def select_checkpoints(run_dir: Path, epochs: Optional[List[int]] = None) -> List[Path]:
    """
    The training checkpoints `<run_dir>/train/checkpoints/train_epoch_XXXX.pth`: all, or those of `epochs`.

    Args:
        run_dir (Path): The run folder.
        epochs (Optional[List[int]]): Training epochs to keep (None = all).

    Returns:
        List[Path]: The checkpoints, by epoch.
    """
    ckpt_dir = run_dir / "train" / "checkpoints"
    ckpt_paths = sorted(ckpt_dir.glob("train_epoch_*.pth"))
    if epochs:
        wanted = {f"train_epoch_{e:04d}" for e in epochs}
        missing = wanted - {p.stem for p in ckpt_paths}
        if missing:
            raise FileNotFoundError(f"No checkpoints {sorted(missing)} in {ckpt_dir}")
        ckpt_paths = [p for p in ckpt_paths if p.stem in wanted]
    if not ckpt_paths:
        raise FileNotFoundError(f"No train_epoch_*.pth checkpoints in {ckpt_dir}")
    return ckpt_paths


def separate_heads_dir(run_dir: Path, ckpt_stem: str) -> Path:
    """Where train_heads.py writes the separate heads of one training checkpoint."""
    return run_dir / "heads" / ckpt_stem


def load_separate_heads(
        run_dir: Path,
        ckpt_stem: str,
        device: torch.device,
) -> Tuple[Dict[int, Dict[int, nn.Module]], Dict[int, Dict[int, Dict[str, Any]]]]:
    """
    Loads the separate heads train_heads.py trained for one training checkpoint, by fitting step T_f and
    number of passes.

    Args:
        run_dir (Path): The run folder.
        ckpt_stem (str): The training checkpoint, e.g. "train_epoch_1024".
        device (torch.device): Device of the heads.

    Returns:
        Tuple[Dict[int, Dict[int, nn.Module]], Dict[int, Dict[int, Dict[str, Any]]]]: Heads (eval mode, frozen)
        and their checkpoint metadata (without the weights), both as [T_f][passes]. Empty if the stage has not run.
    """
    heads: Dict[int, Dict[int, nn.Module]] = {}
    meta: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for path in sorted(separate_heads_dir(run_dir, ckpt_stem).glob("head_tf*_loop*.pth")):
        payload = torch.load(path, map_location=device, weights_only=False)
        head = make_seg_head(int(payload["hidden_dim"]), int(payload["num_classes"]), payload["seg_head"]).to(device)
        head.load_state_dict(payload["head_state_dict"])
        head.eval()
        for p in head.parameters():
            p.requires_grad_(False)
        fit_steps, loops = int(payload["fit_steps"]), int(payload["head_loops"])
        heads.setdefault(fit_steps, {})[loops] = head
        meta.setdefault(fit_steps, {})[loops] = {k: v for k, v in payload.items() if k != "head_state_dict"}
    return heads, meta
