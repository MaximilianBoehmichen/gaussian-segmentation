"""
Weights & Biases logging shared by the INR baselines (MetaSeg stages, NISF).

Every stage opens its own W&B run. All runs of one MetaSeg run directory (`<output>/cf_<X>/<timestamp>`)
share a W&B group, so all stages of one experiment are listed together, and `job_type` names the stage.
Each stage logs its metrics against its own x-axis (e.g. `dataset_loops` for Stage 1), set with
`define_metric`, so curves can be logged in any order.

The scripts are run as files (`python stage1.py ...`), which puts this folder on `sys.path`.
"""

import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import wandb

WANDB_MODES = ("online", "offline", "disabled")
DEFAULT_WANDB_PROJECT = "gaussian-segmentation-metaseg"

# Label colors (tab10); index 0 is background, which is never drawn
LABEL_COLORS = np.array(
    [
        (0, 0, 0),
        (31, 119, 180),
        (255, 127, 14),
        (44, 160, 44),
        (214, 39, 40),
        (148, 103, 189),
        (140, 86, 75),
        (227, 119, 194),
        (127, 127, 127),
        (188, 189, 34),
        (23, 190, 207),
    ],
    dtype=np.uint8,
)


def run_group(run_dir: Path) -> str:
    """
    Names the W&B group of a MetaSeg run directory.

    Args:
        run_dir (Path): The run directory `<output>/cf_<X>/<timestamp>`.

    Returns:
        str: E.g. `cf_10-2026-10-21_18-00-00`.
    """
    return f"{run_dir.parent.name}-{run_dir.name}"


def _plain(value: Any) -> Any:
    """Converts Paths (also inside lists/tuples/dicts) to strings for the W&B config."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def init_run(
        cfg: Any,
        run_dir: Path,
        job_type: str,
        name: str,
        config: Mapping[str, Any],
        step_metrics: Mapping[str, Sequence[str]],
        run_id: Optional[str] = None,
        tags: Sequence[str] = ("metaseg",),
) -> Any:
    """
    Starts the W&B run of one stage (a no-op run when `cfg.wandb_mode == "disabled"`).

    Args:
        cfg (Any): Stage config with `wandb_project`, `wandb_entity` and `wandb_mode`.
        run_dir (Path): The MetaSeg run directory, used for the group.
        job_type (str): The stage, e.g. "stage1".
        name (str): Display name of the run.
        config (Mapping[str, Any]): Hyperparameters to store with the run.
        step_metrics (Mapping[str, Sequence[str]]): x-axis key -> key prefixes plotted against it.
        run_id (Optional[str]): Fixed run id, to continue the same W&B run when the stage is resumed.
        tags (Sequence[str]): W&B tags of the run (the baseline's name).

    Returns:
        Any: The W&B run.
    """
    if cfg.wandb_mode not in WANDB_MODES:
        raise ValueError(f"wandb_mode must be one of {WANDB_MODES}, got {cfg.wandb_mode!r}")

    run = wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        mode=cfg.wandb_mode,
        group=run_group(run_dir),
        job_type=job_type,
        name=name,
        tags=list(tags),
        config=_plain(dict(config)),
        id=re.sub(r"[^A-Za-z0-9_.-]", "-", run_id) if run_id is not None else None,
        resume="allow" if run_id is not None else None,
    )

    for step_key, prefixes in step_metrics.items():
        run.define_metric(step_key)
        for prefix in prefixes:
            run.define_metric(f"{prefix}/*", step_metric=step_key)

    return run


def numeric_items(row: Mapping[str, Any], exclude: Iterable[str] = ()) -> Dict[str, float]:
    """
    Keeps the finite numeric values of a metrics row (drops strings, NaN and excluded keys).

    Args:
        row (Mapping[str, Any]): A metrics row as written to the CSV logs.
        exclude (Iterable[str]): Keys to drop.

    Returns:
        Dict[str, float]: The numeric values.
    """
    excluded = set(exclude)
    items: Dict[str, float] = {}

    for key, value in row.items():
        if key in excluded or isinstance(value, (str, bytes)) or value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            items[key] = number

    return items


def log_row(run: Any, row: Mapping[str, Any], step_key: str, prefix: str, exclude: Iterable[str] = ()) -> None:
    """
    Logs the numeric values of a metrics row as `<prefix>/<key>` against `row[step_key]`.

    Args:
        run (Any): The W&B run.
        row (Mapping[str, Any]): A metrics row as written to the CSV logs.
        step_key (str): The key of the x-axis value in `row`.
        prefix (str): Prefix of the logged keys, registered for `step_key` in `init_run`.
        exclude (Iterable[str]): Keys of `row` that are not logged.
    """
    values = numeric_items(row, exclude=[step_key, *exclude])
    run.log({step_key: row[step_key], **{f"{prefix}/{k}": v for k, v in values.items()}})


def _middle_slices(volume: np.ndarray) -> list:
    """Middle slice along each of the 3 axes, flipped vertically to match `origin="lower"` plots."""
    return [np.flipud(volume.take(volume.shape[axis] // 2, axis=axis)) for axis in range(3)]


def _pad(panel: np.ndarray, height: int, width: int) -> np.ndarray:
    """Centers an (H, W, 3) panel on a black canvas of the given size."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    top = (height - panel.shape[0]) // 2
    left = (width - panel.shape[1]) // 2
    canvas[top:top + panel.shape[0], left:left + panel.shape[1]] = panel
    return canvas


def _gray_to_rgb(image: np.ndarray) -> np.ndarray:
    """Maps an intensity slice in [0, 1] to uint8 RGB."""
    gray = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=-1)


def _overlay_labels(image: np.ndarray, labels: np.ndarray, alpha: float) -> np.ndarray:
    """
    Blends the label colors over an intensity slice. Background (label 0) is left out, so the
    image shows through unchanged there.

    Args:
        image (np.ndarray): Intensity slice in [0, 1] of shape (H, W).
        labels (np.ndarray): Label slice of shape (H, W).
        alpha (float): Opacity of the label colors.

    Returns:
        np.ndarray: uint8 RGB slice of shape (H, W, 3).
    """
    rgb = _gray_to_rgb(image).astype(np.float32)
    labels = np.clip(labels.astype(np.int64), 0, len(LABEL_COLORS) - 1)
    foreground = labels > 0
    rgb[foreground] = (1.0 - alpha) * rgb[foreground] + alpha * LABEL_COLORS[labels[foreground]]
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def middle_slice_grid(
        image: np.ndarray,
        recon: np.ndarray,
        gt_seg: np.ndarray,
        pred_seg: np.ndarray,
        separator: int = 2,
        alpha: float = 0.5,
) -> np.ndarray:
    """
    Builds one RGB image of the middle slices along the 3 axes of a volume.

    Rows: input intensity, INR reconstruction, ground-truth labels over the input,
    predicted labels over the input (background label not drawn).
    Columns: middle slice along axis 0, 1 and 2.

    Args:
        image (np.ndarray): Input intensity volume in [0, 1] of shape (D, H, W).
        recon (np.ndarray): Reconstructed intensity volume in [0, 1] of shape (D, H, W).
        gt_seg (np.ndarray): Ground-truth label volume of shape (D, H, W).
        pred_seg (np.ndarray): Predicted label volume of shape (D, H, W).
        separator (int): Width of the gaps between panels in pixels.
        alpha (float): Opacity of the label colors over the image.

    Returns:
        np.ndarray: uint8 RGB image of shape (rows * H_max + gaps, 3 * W_max + gaps, 3).
    """
    image_slices = _middle_slices(image)
    rows = [
        [_gray_to_rgb(s) for s in image_slices],
        [_gray_to_rgb(s) for s in _middle_slices(recon)],
        [_overlay_labels(i, s, alpha) for i, s in zip(image_slices, _middle_slices(gt_seg))],
        [_overlay_labels(i, s, alpha) for i, s in zip(image_slices, _middle_slices(pred_seg))],
    ]
    height = max(p.shape[0] for row in rows for p in row)
    width = max(p.shape[1] for row in rows for p in row)

    grid_rows = []
    for row in rows:
        gap = np.full((height, separator, 3), 255, dtype=np.uint8)
        panels = [_pad(p, height, width) for p in row]
        grid_rows.append(np.concatenate([panels[0], gap, panels[1], gap, panels[2]], axis=1))

    gap = np.full((separator, grid_rows[0].shape[1], 3), 255, dtype=np.uint8)
    pieces = [grid_rows[0]]
    for grid_row in grid_rows[1:]:
        pieces += [gap, grid_row]

    return np.concatenate(pieces, axis=0)


def add_wandb_arguments(parser: Any, default_project: str = DEFAULT_WANDB_PROJECT) -> None:
    """
    Adds the W&B flags, named like the Stage config fields they override.

    Args:
        parser (argparse.ArgumentParser): The stage's argument parser.
        default_project (str): The project the script's config uses by default (for the help text).
    """
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help=f"W&B project (default {default_project})."
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="W&B entity (team or user); default is your W&B default entity."
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=None,
        choices=WANDB_MODES,
        help="W&B mode (default online; 'offline' syncs later with `wandb sync`, 'disabled' turns logging off)."
    )
