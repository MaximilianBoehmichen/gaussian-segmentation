"""Shared helpers to read and write the result files of train_gaussians.py."""

import math
import zlib
from pathlib import Path

import torch

from config.config import TrainingConfig
from config.types import OasisLabel
from gaussian_fitting import knn
from gaussian_fitting.gaussian_representation import GaussianIntensityField


def build_knn_index(
    gs: GaussianIntensityField, config: TrainingConfig, device: torch.device
) -> knn.StructuredVoronoiFAISSKNN:
    return knn.StructuredVoronoiFAISSKNN(
        config.k,
        dim=3,
        range_min=gs.coord_min,
        range_max=gs.coord_max,
        spacing=float(config.cell_size),
        nlist=int(math.sqrt(gs.num_gaussians)),
        nprobe=config.nprobe,
        k_candidates=config.k_candidates,
        device=device,
        metric=config.distance,
    )


def save_atomic(obj: dict, path: Path) -> None:
    """Writes to a temp file first so a crash never leaves a broken file."""
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def compress_mask(mask: OasisLabel) -> tuple[bytes, tuple[int, ...]]:
    """Losslessly compresses a uint8 label volume (~30x smaller for OASIS)."""
    return zlib.compress(mask.to(torch.uint8).numpy().tobytes(), 6), tuple(mask.shape)


def decompress_mask(data: bytes, shape: tuple[int, ...]) -> OasisLabel:
    return torch.frombuffer(bytearray(zlib.decompress(data)), dtype=torch.uint8).view(
        shape
    )


def load_result(path: Path | str) -> dict:
    """Loads a result file with the mask decoded to a uint8 tensor."""
    result = torch.load(path, weights_only=False)
    result["mask"] = decompress_mask(result["mask"], result.pop("mask_shape"))

    return result
