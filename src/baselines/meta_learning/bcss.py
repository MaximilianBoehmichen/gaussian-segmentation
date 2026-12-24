"""
BCSS (breast cancer histology tiles) for the INR baselines: loading, labels, and scoring per source image.
Used by the MetaSeg stages and by NISF (../nisf), next to their OASIS loading.

Dataset folder (`--dataset_path`, normally <BCSS>/2048 with all tiles; its fully-labelled and needs-masking siblings
are a partition of it, so never combine them):
    {train,val,test}/{images,masks}/<same filename>.png, manifest.csv
Images are 2048 x 2048 RGB uint8, masks hold one class code per pixel. The files are only ever read.

Unlabelled pixels: mask code 0 means "no label", not background. Codes are remapped with a lookup table to classes
0..C-1, and code 0 (plus the codes of `--bcss_ignored_codes`) to IGNORE_INDEX. Ignored pixels keep their image values
and are still reconstructed, but they are no target of the segmentation loss and count in no metric, neither as
prediction nor as target. There is no background class: every class is a real one, so "foreground" Dice = Dice.

Scoring: tiles of one source image overlap. `StitchedScorer` sums the class logits of all tiles over the source image
(padding dropped), takes the argmax once per source pixel, and adds it to one confusion matrix over the split.

Check a dataset folder (files, codes, class shares, whether manifest.csv puts overlapping tiles where they match):
    python bcss.py --dataset_path <BCSS>/2048 --bcss_ignored_codes none
"""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from wandb_logging import LABEL_COLORS, middle_slice_grid

DATASETS = ("oasis", "bcss")
IGNORE_INDEX = 255
MAX_CODE = 21                                   # the BCSS class codes are 0..21
CLASS_NAMES = ("tumor", "stroma", "inflammatory", "necrosis", "other")
CLASS_CODES = {0: (1, 19, 20), 1: (2,), 2: (3, 10, 11), 3: (4,)}    # all remaining nonzero codes: 4, "other"
OTHER_CLASS = 4
OASIS_VOXELS = 160 * 192 * 224                  # 6,881,280

# What BCSS changes in a stage's config (only the fields that config has)
BCSS_SETTINGS: Dict[str, Any] = {
    "in_dim": 2,
    "out_dim": 3,
    "num_classes": len(CLASS_NAMES),
    "ignore_index": IGNORE_INDEX,
    "has_background": False,
    "bg_recon_weight": 1.0,                     # OASIS down-weights black background voxels; no such thing here
    # Same model and latent sizes as on OASIS (decided 2026-12-24): the budgets are OASIS's voxel count / compression
    # factor, not the tile's 2048 * 2048 * 3 values. Factor 10 is thus ~18x compression of a tile's RGB values.
    "budget_values": OASIS_VOXELS,
}


# ---------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------

def add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    """Adds the dataset flags of the first stage of a pipeline (later stages read them from the run)."""
    parser.add_argument("--dataset", type=str, default=None, choices=DATASETS,
                        help="Layout of --dataset_path: 'oasis' (3D volumes, default) or 'bcss' (2D RGB tiles).")
    parser.add_argument("--bcss_ignored_codes", type=str, nargs="+", default=None, metavar="CODE",
                        help="BCSS only, required there: nonzero mask codes that are ignored like the unlabelled "
                             "code 0 instead of being 'other', e.g. '7 15' (exclude, undetermined), or 'none'.")


def parse_ignored_codes(values: Optional[Sequence[Any]]) -> List[int]:
    """
    Parses `--bcss_ignored_codes`.

    Args:
        values (Optional[Sequence[Any]]): Codes as strings or ints, or ["none"].

    Returns:
        List[int]: The sorted codes (empty for "none").
    """
    if values is None:
        raise ValueError("BCSS needs --bcss_ignored_codes: 'none', or the nonzero codes to ignore, e.g. '7 15'")
    if [str(v).lower() for v in values] == ["none"]:
        return []
    codes = sorted({int(v) for v in values})
    if any(not 1 <= c <= MAX_CODE for c in codes):
        raise ValueError(f"--bcss_ignored_codes must be codes in 1..{MAX_CODE}, got {codes}")
    return codes


def configure(cfg: Any, dataset: str, ignored_codes: Optional[Sequence[Any]] = None) -> None:
    """
    Sets a stage config up for its dataset, in place. OASIS configs are left as they are.

    Args:
        cfg (Any): Stage config dataclass.
        dataset (str): "oasis" or "bcss".
        ignored_codes (Optional[Sequence[Any]]): See `parse_ignored_codes`; required for BCSS.
    """
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    if dataset != "bcss":
        return
    settings = {**BCSS_SETTINGS, "dataset": "bcss", "bcss_ignored_codes": parse_ignored_codes(ignored_codes)}
    for name, value in settings.items():
        if hasattr(cfg, name):
            setattr(cfg, name, value)
    # W&B run ids are built from the factor and the run name, so equal names on both datasets must not share a project
    if getattr(cfg, "wandb_project", "").startswith("gaussian-segmentation-") and "bcss" not in cfg.wandb_project:
        cfg.wandb_project += "-bcss"
    if getattr(cfg, "enable_visualization", False):
        raise ValueError("--enable_visualization writes 3D NIfTI volumes and is not available for BCSS")


def metaseg_run_dataset(run_dir: Path) -> Tuple[str, Optional[List[int]]]:
    """
    The dataset a MetaSeg run was started with, from its Stage 1 config.

    Args:
        run_dir (Path): The run folder.

    Returns:
        Tuple[str, Optional[List[int]]]: The dataset ("oasis" for runs older than this option) and BCSS's ignored codes
        in the form `configure` takes.
    """
    path = run_dir / "phase1" / "stage1_config.yml"
    if not path.exists():
        return "oasis", None
    with open(path) as f:
        saved = yaml.safe_load(f) or {}
    return run_dataset(saved)


def run_dataset(saved_config: Dict[str, Any]) -> Tuple[str, Optional[List[int]]]:
    """Dataset and ignored codes of a saved training config, in the form `configure` takes."""
    dataset = saved_config.get("dataset", "oasis")
    codes = saved_config.get("bcss_ignored_codes")
    return dataset, (["none"] if codes == [] else codes)


# ---------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class BCSSTile:
    """One tile in CPU RAM, with the fields the stages expect of a subject, and its place in the source image."""
    subject_id: str                             # filename without extension
    spatial_shape: Tuple[int, int]              # (rows, columns)
    img_uint8: Optional[torch.Tensor]           # (rows * columns, 3), uint8
    seg_uint8: Optional[torch.Tensor]           # (rows * columns,), uint8: 0..C-1 or IGNORE_INDEX
    source: Optional[str] = None                # manifest.csv (loaded for evaluation)
    x: int = 0
    y: int = 0
    content_w: int = 0
    content_h: int = 0
    affine: np.ndarray = field(default_factory=lambda: np.eye(4))


def label_lookup_table(ignored_codes: Sequence[int] = ()) -> np.ndarray:
    """
    Lookup table from mask codes to classes.

    Args:
        ignored_codes (Sequence[int]): Nonzero codes ignored like code 0.

    Returns:
        np.ndarray: (256,) uint8; code 0, `ignored_codes` and invalid codes map to IGNORE_INDEX.
    """
    lut = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    lut[1:MAX_CODE + 1] = OTHER_CLASS
    for cls, codes in CLASS_CODES.items():
        lut[list(codes)] = cls
    lut[list(ignored_codes)] = IGNORE_INDEX
    return lut


def list_tiles(dataset_dir: Path, split: str) -> List[str]:
    """
    Tile names (without extension) of a split, sorted. Every image needs its mask and vice versa.
    """
    split_dir = dataset_dir / split
    images = {p.stem for p in (split_dir / "images").glob("*.png")}
    masks = {p.stem for p in (split_dir / "masks").glob("*.png")}
    if images != masks:
        raise FileNotFoundError(f"{split_dir}: images and masks differ, e.g. {sorted(images ^ masks)[:5]}")
    if not images:
        raise FileNotFoundError(f"No tiles in {split_dir}/images")
    return sorted(images)


def read_manifest(dataset_dir: Path, split: str, names: Sequence[str]) -> pd.DataFrame:
    """
    The manifest rows of some tiles: where each lies in its source image.

    Args:
        dataset_dir (Path): Dataset folder.
        split (str): "train", "val" or "test".
        names (Sequence[str]): Tile names.

    Returns:
        pd.DataFrame: Indexed by tile name, in the order of `names`, with source, x, y, content_w, content_h.
    """
    path = dataset_dir / "manifest.csv"
    df = pd.read_csv(path)
    needed = ["source", "x", "y", "content_w", "content_h"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path} has no columns {missing} (columns: {list(df.columns)})")
    if "split" in df.columns:
        df = df[df["split"].astype(str) == split]

    # the filename column is not named in the dataset notes: it is the one that holds the tiles' names
    wanted = set(names)
    for column in df.columns:
        if not pd.api.types.is_string_dtype(df[column]) and df[column].dtype != object:
            continue
        stems = df[column].astype(str).map(lambda v: Path(v).stem)
        if wanted <= set(stems):
            rows = df.assign(_name=stems)
            rows = rows[rows["_name"].isin(wanted)]
            if rows["_name"].duplicated().any():
                raise ValueError(f"{path}: several rows for one tile, e.g. "
                                 f"{rows.loc[rows['_name'].duplicated(), '_name'].iloc[0]}")
            out = rows.set_index("_name").loc[list(names), needed]
            return out.astype({"source": str, "x": int, "y": int, "content_w": int, "content_h": int})
    raise ValueError(f"{path} has no column with the filenames of all {split} tiles (columns: {list(df.columns)})")


def load_split(
        dataset_dir: Path,
        split: str,
        ignored_codes: Sequence[int],
        names: Optional[Sequence[str]] = None,
        max_tiles: int = -1,
        with_images: bool = True,
        with_masks: bool = True,
        with_manifest: bool = False,
        pin_memory: bool = False,
        workers: int = 8,
) -> List[BCSSTile]:
    """
    Loads tiles into CPU RAM as flat uint8 tensors, the masks remapped to classes.

    Args:
        dataset_dir (Path): Dataset folder.
        split (str): "train", "val" or "test".
        ignored_codes (Sequence[int]): Nonzero codes ignored like code 0.
        names (Optional[Sequence[str]]): Load exactly these tiles, in this order (None = the whole split).
        max_tiles (int): Only the first tiles (<= 0: all).
        with_images (bool): Load the images.
        with_masks (bool): Load the masks.
        with_manifest (bool): Add each tile's place in its source image, and order the tiles by source image.
        pin_memory (bool): Pin the tensors if CUDA is available.
        workers (int): Threads that read files.

    Returns:
        List[BCSSTile]: The tiles.
    """
    available = list_tiles(dataset_dir, split)
    if names is None:
        names = available
    else:
        names = list(names)
        missing = sorted(set(names) - set(available))
        if missing:
            raise FileNotFoundError(f"{len(missing)} tiles of the run are not in {dataset_dir / split}: {missing[:5]}")
    place = None
    if with_manifest:
        place = read_manifest(dataset_dir, split, names)
        names = list(place.sort_values(["source", "y", "x"], kind="stable").index)
    if max_tiles > 0:
        names = names[:max_tiles]

    lut = label_lookup_table(ignored_codes)
    use_pin = pin_memory and torch.cuda.is_available()

    def _load(name: str) -> BCSSTile:
        img = seg = None
        shape: Tuple[int, int] = (0, 0)
        if with_images:
            path = dataset_dir / split / "images" / f"{name}.png"
            with Image.open(path) as im:
                if im.mode != "RGB":
                    raise ValueError(f"{path} is {im.mode}, not RGB")
                img_np = np.array(im)
            shape = img_np.shape[:2]
            img = torch.from_numpy(img_np).reshape(-1, 3)
        if with_masks:
            path = dataset_dir / split / "masks" / f"{name}.png"
            with Image.open(path) as im:
                codes = np.array(im)
            if codes.ndim != 2 or codes.dtype != np.uint8 or codes.max() > MAX_CODE:
                raise ValueError(f"{path}: expected one uint8 channel with codes 0..{MAX_CODE}, got shape "
                                 f"{codes.shape}, {codes.dtype}, max {codes.max()}")
            if with_images and codes.shape != shape:
                raise ValueError(f"{path}: mask {codes.shape} and image {shape} differ in size")
            shape = codes.shape
            seg = torch.from_numpy(lut[codes]).reshape(-1)
        if use_pin:
            img = img.pin_memory() if img is not None else None
            seg = seg.pin_memory() if seg is not None else None
        tile = BCSSTile(name, (int(shape[0]), int(shape[1])), img, seg)
        if place is not None:
            row = place.loc[name]
            tile.source, tile.x, tile.y = row["source"], int(row["x"]), int(row["y"])
            tile.content_w, tile.content_h = int(row["content_w"]), int(row["content_h"])
        return tile

    print(f"Loading {len(names)} BCSS {split} tiles from {dataset_dir} (ignored codes: {[0, *ignored_codes]})...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tiles = list(pool.map(_load, names))

    if len({t.spatial_shape for t in tiles}) != 1:
        raise ValueError(f"Tiles of different sizes: {sorted({t.spatial_shape for t in tiles})}")
    if with_masks:
        valid = np.array([float((t.seg_uint8 != IGNORE_INDEX).float().mean()) for t in tiles])
        print(f"Loaded {len(tiles)} tiles: {100 * valid.mean():.1f}% of the pixels are labelled, "
              f"{int((valid < 1).sum())} tiles have unlabelled pixels, {int((valid == 0).sum())} have no label at all")
    return tiles


# ---------------------------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------------------------

def nan_mean(values: Sequence[float]) -> float:
    """Mean of the values that are not NaN (NaN if there are none)."""
    kept = [v for v in values if not math.isnan(v)]
    return float(np.mean(kept)) if kept else float("nan")


def dice_without_background(inter: Sequence[float], card: Sequence[float]) -> Tuple[List[float], float, float]:
    """
    Dice per class from summed counts, for labels without a background class. A class absent from both prediction and
    target is NaN and left out of the mean (scoring it 1, as for OASIS, would reward tiles with few classes).

    Args:
        inter (Sequence[float]): Intersections per class.
        card (Sequence[float]): |prediction| + |target| per class.

    Returns:
        Tuple[List[float], float, float]: Dice per class, their mean, and the mean again as "foreground" Dice, since
        every class is a real one.
    """
    per_class = [float("nan") if c == 0 else float(2.0 * i / c) for i, c in zip(inter, card)]
    mean = nan_mean(per_class)
    return per_class, mean, mean


def scores_from_confusion(confusion: np.ndarray) -> Dict[str, Any]:
    """
    Dice and IoU from a confusion matrix.

    Args:
        confusion (np.ndarray): (C, C) pixel counts, rows = true class, columns = predicted class.

    Returns:
        Dict[str, Any]: dice, iou (per class), mean_dice, mean_iou, pixel_accuracy, num_pixels.
    """
    tp = np.diag(confusion).astype(np.float64)
    card = confusion.sum(0).astype(np.float64) + confusion.sum(1)
    total = float(confusion.sum())
    dice = [float(2 * t / c) if c > 0 else float("nan") for t, c in zip(tp, card)]
    iou = [float(t / (c - t)) if c > 0 else float("nan") for t, c in zip(tp, card)]
    return {"dice": dice, "iou": iou, "mean_dice": nan_mean(dice), "mean_iou": nan_mean(iou),
            "pixel_accuracy": float(tp.sum() / total) if total > 0 else float("nan"), "num_pixels": int(total)}


class StitchedScorer:
    """
    Scores a split once per source pixel instead of once per tile: the logits of overlapping tiles are averaged over the
    source image (the argmax of the sum is the argmax of the mean), padding and ignored pixels are left out, and
    one confusion matrix per scored model is accumulated over the split.

    Several models ("keys", e.g. fitting step and head) are scored at once. Only labelled pixels that lie in more than
    one tile need their logits kept, and only until the source image's last tile; every other pixel is counted right away.
    For each tile: `start_tile(i)`, then `add(key, start, logits)` for its pixel ranges, then `finish_tile()`.
    The tiles of one source image must follow each other, as `load_split(..., with_manifest=True)` orders them.
    """

    def __init__(self, tiles: Sequence[BCSSTile], num_classes: int, device: torch.device) -> None:
        """
        Args:
            tiles (Sequence[BCSSTile]): The split's tiles, loaded with the manifest.
            num_classes (int): Number of classes C.
            device (torch.device): Device of the logits.
        """
        self.tiles = list(tiles)
        self.num_classes = num_classes
        self.device = device
        self.members: Dict[str, List[int]] = {}
        for i, t in enumerate(self.tiles):
            if t.source is None:
                raise ValueError("StitchedScorer needs tiles loaded with their manifest rows")
            rows, cols = t.spatial_shape
            if not (0 < t.content_w <= cols and 0 < t.content_h <= rows):
                raise ValueError(f"{t.subject_id}: content {t.content_w} x {t.content_h} does not fit its tile")
            self.members.setdefault(t.source, []).append(i)
        for source, idx in self.members.items():
            if idx != list(range(idx[0], idx[-1] + 1)):
                raise ValueError(f"The tiles of source image {source} do not follow each other")

        self.confusion: Dict[Hashable, torch.Tensor] = {}
        self._source: Optional[str] = None
        self._slots: Dict[int, torch.Tensor] = {}
        self._overlap_target: Optional[torch.Tensor] = None
        self._sums: Dict[Hashable, torch.Tensor] = {}
        self._tile: Optional[int] = None
        self._tile_slots: Optional[torch.Tensor] = None
        self._tile_target: Optional[torch.Tensor] = None

    def _regions(self, source: str) -> Tuple[List[Tuple[int, slice, slice]], Tuple[int, int]]:
        """Each tile's content region on the source image's canvas, and the canvas size."""
        idx = self.members[source]
        x0, y0 = min(self.tiles[i].x for i in idx), min(self.tiles[i].y for i in idx)
        regions = []
        for i in idx:
            t = self.tiles[i]
            regions.append((i, slice(t.y - y0, t.y - y0 + t.content_h), slice(t.x - x0, t.x - x0 + t.content_w)))
        return regions, (max(r.stop for _, r, _ in regions), max(c.stop for _, _, c in regions))

    def check_overlaps(self, tolerance: float = 1e-3) -> Dict[str, float]:
        """
        Checks the manifest's positions: where tiles overlap, they must show the same pixels and labels.

        Args:
            tolerance (float): Largest share of differing overlap pixels that is accepted.

        Returns:
            Dict[str, float]: num_sources, overlap_share (of the canvas pixels covered by tiles), label_mismatch and
            image_mismatch (shares of the compared pixels).
        """
        compared = label_diff = image_diff = covered = overlapping = 0
        for source in self.members:
            regions, size = self._regions(source)
            labels = np.zeros(size, dtype=np.uint8)
            count = np.zeros(size, dtype=np.uint16)
            image = np.zeros((*size, 3), dtype=np.uint8) if self.tiles[regions[0][0]].img_uint8 is not None else None
            for i, r, c in regions:
                t = self.tiles[i]
                content = (slice(0, t.content_h), slice(0, t.content_w))
                seg = t.seg_uint8.view(*t.spatial_shape).numpy()[content]
                seen = count[r, c] > 0
                compared += int(seen.sum())
                label_diff += int((labels[r, c] != seg)[seen].sum())
                if image is not None:
                    img = t.img_uint8.view(*t.spatial_shape, 3).numpy()[content]
                    image_diff += int((image[r, c] != img).any(-1)[seen].sum())
                    image[r, c] = img
                labels[r, c] = seg
                count[r, c] += 1
            covered += int((count > 0).sum())
            overlapping += int((count > 1).sum())
        result = {
            "num_sources": len(self.members),
            "overlap_share": overlapping / max(1, covered),
            "label_mismatch": label_diff / max(1, compared),
            "image_mismatch": image_diff / max(1, compared),
        }
        print(f"Stitching {len(self.tiles)} tiles into {len(self.members)} source images: "
              f"{100 * result['overlap_share']:.1f}% of the pixels lie in several tiles; there, "
              f"{100 * result['label_mismatch']:.3f}% of the labels and {100 * result['image_mismatch']:.3f}% of the "
              f"image pixels differ")
        if max(result["label_mismatch"], result["image_mismatch"]) > tolerance:
            raise ValueError("Overlapping tiles do not match: x, y, content_w, content_h of manifest.csv are not used "
                             "as they are meant (expected: pixels of the source image, content at the tile's top left)")
        return result

    def _open_source(self, source: str) -> None:
        regions, size = self._regions(source)
        target = np.full(size, IGNORE_INDEX, dtype=np.uint8)
        count = np.zeros(size, dtype=np.uint16)
        for i, r, c in regions:
            t = self.tiles[i]
            seg = t.seg_uint8.view(*t.spatial_shape).numpy()[:t.content_h, :t.content_w]
            target[r, c] = seg
            count[r, c] += 1
        labelled = target != IGNORE_INDEX
        overlap = labelled & (count > 1)
        slots = np.full(size, -1, dtype=np.int32)                 # -1: not scored, -2: only in this tile
        slots[labelled] = -2
        slots[overlap] = np.arange(int(overlap.sum()), dtype=np.int32)
        for i, r, c in regions:
            t = self.tiles[i]
            tile_slots = np.full(t.spatial_shape, -1, dtype=np.int32)
            tile_slots[:t.content_h, :t.content_w] = slots[r, c]
            self._slots[i] = torch.from_numpy(tile_slots.reshape(-1))
        self._overlap_target = torch.from_numpy(target[overlap])
        self._sums = {}
        self._source = source

    def start_tile(self, index: int) -> None:
        """Announces the tile whose logits come next (its position in `tiles`)."""
        source = self.tiles[index].source
        if source != self._source:
            if self._slots:
                raise ValueError(f"Source image {self._source} still has tiles that were not scored")
            self._open_source(source)
        self._tile = index
        self._tile_slots = self._slots[index].to(self.device).long()
        self._tile_target = self.tiles[index].seg_uint8.to(self.device).long()

    def _count(self, key: Hashable, target: torch.Tensor, pred: torch.Tensor) -> None:
        C = self.num_classes
        counts = torch.bincount(target.long() * C + pred.long(), minlength=C * C).view(C, C).cpu()
        self.confusion[key] = self.confusion.get(key, torch.zeros(C, C, dtype=torch.int64)) + counts

    @torch.no_grad()
    def add(self, key: Hashable, start: int, logits: torch.Tensor) -> None:
        """
        Adds one model's logits for the tile's pixels start, start + 1, ... (row by row).

        Args:
            key (Hashable): The model being scored.
            start (int): First pixel.
            logits (torch.Tensor): (M, C) logits on the scorer's device.
        """
        slots = self._tile_slots[start:start + logits.shape[0]]
        single = slots == -2
        self._count(key, self._tile_target[start:start + logits.shape[0]][single], logits[single].argmax(dim=-1))
        shared = slots >= 0
        index = slots[shared].cpu()
        if index.numel():
            if key not in self._sums:
                self._sums[key] = torch.zeros(self._overlap_target.numel(), self.num_classes, dtype=torch.float16)
            # half precision on the CPU: many models are open at once and source images can be large
            self._sums[key][index] += logits[shared].to(torch.float16).cpu()

    def finish_tile(self) -> None:
        """Ends the current tile; after the source image's last one, its shared pixels are scored."""
        del self._slots[self._tile]
        self._tile = self._tile_slots = self._tile_target = None
        if not self._slots:
            for key, total in self._sums.items():
                self._count(key, self._overlap_target.to(self.device), total.to(self.device).argmax(dim=-1))
            self._sums, self._overlap_target, self._source = {}, None, None

    def scores(self) -> Dict[Hashable, Dict[str, Any]]:
        """Scores of every key over all finished source images (see `scores_from_confusion`)."""
        if self._slots:
            raise ValueError(f"Source image {self._source} still has tiles that were not scored")
        return {key: scores_from_confusion(m.numpy()) for key, m in self.confusion.items()}


def stitched_columns(scores: Dict[str, Any]) -> Dict[str, Any]:
    """Flat CSV columns of one `scores_from_confusion` result."""
    return {
        "stitched_mean_dice": round(scores["mean_dice"], 4),
        "stitched_mean_iou": round(scores["mean_iou"], 4),
        "stitched_pixel_accuracy": round(scores["pixel_accuracy"], 4),
        **{f"stitched_dice_{name}": round(v, 4) for name, v in zip(CLASS_NAMES, scores["dice"])},
        **{f"stitched_iou_{name}": round(v, 4) for name, v in zip(CLASS_NAMES, scores["iou"])},
        "stitched_num_pixels": scores["num_pixels"],
    }


# ---------------------------------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------------------------------

def evaluation_grid(image: np.ndarray, recon: np.ndarray, gt_seg: np.ndarray, pred_seg: np.ndarray,
                    max_side: int = 768) -> np.ndarray:
    """
    The logged picture of one evaluated subject: the middle slices of a volume, or a tile as 2 x 2 panels (input,
    reconstruction / true labels, predicted labels over the input; unlabelled pixels keep the plain image in the
    third panel). Large tiles are subsampled.

    Args:
        image (np.ndarray): Input in [0, 1]: (D, H, W), or (H, W, 3) for a tile.
        recon (np.ndarray): Reconstruction, same shape.
        gt_seg (np.ndarray): True labels: (D, H, W) or (H, W).
        pred_seg (np.ndarray): Predicted labels, same shape.
        max_side (int): Longest side of a tile's panels.

    Returns:
        np.ndarray: uint8 RGB picture.
    """
    if gt_seg.ndim == 3:
        return middle_slice_grid(image, recon, gt_seg, pred_seg)
    step = max(1, math.ceil(max(gt_seg.shape) / max_side))
    rgb, rec = ((np.clip(a[::step, ::step], 0, 1) * 255).astype(np.uint8) for a in (image, recon))

    def _overlay(labels: np.ndarray) -> np.ndarray:
        labels = labels[::step, ::step]
        out = rgb.astype(np.float32)
        drawn = labels != IGNORE_INDEX
        out[drawn] = 0.5 * out[drawn] + 0.5 * LABEL_COLORS[labels[drawn].astype(np.int64) + 1]
        return out.astype(np.uint8)

    v = np.full((rgb.shape[0], 4, 3), 255, np.uint8)
    top = np.concatenate([rgb, v, rec], axis=1)
    bottom = np.concatenate([_overlay(gt_seg), v, _overlay(pred_seg)], axis=1)
    return np.concatenate([top, np.full((4, top.shape[1], 3), 255, np.uint8), bottom], axis=0)


def grid_caption(gt_seg: np.ndarray) -> str:
    """Explains the panels of `evaluation_grid`."""
    if gt_seg.ndim == 3:
        return ("Rows: input, reconstruction, true labels over input, predicted labels over input. "
                "Columns: middle slice along axis 0, 1, 2.")
    return ("Top: input, reconstruction. Bottom: true labels (unlabelled pixels uncoloured), predicted labels. "
            "Blue tumor, orange stroma, green inflammatory, red necrosis, purple other.")


def as_image_array(values: torch.Tensor, spatial_shape: Sequence[int]) -> np.ndarray:
    """Reshapes per-pixel values (N, channels) or (N,) to the image, dropping a single channel."""
    if values.dim() == 2 and values.shape[1] == 1:
        values = values[:, 0]
    return values.reshape(*spatial_shape, *values.shape[1:]).numpy()


def main() -> None:
    """Checks a dataset folder (reads every tile of every split)."""
    parser = argparse.ArgumentParser(description="Checks a BCSS dataset folder. Only reads files.")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--bcss_ignored_codes", type=str, nargs="+", required=True)
    parser.add_argument("--splits", type=str, nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    for split in args.splits:
        tiles = load_split(Path(args.dataset_path), split, parse_ignored_codes(args.bcss_ignored_codes),
                           with_manifest=True)
        counts = sum(torch.bincount(t.seg_uint8.long(), minlength=256) for t in tiles)[:len(CLASS_NAMES)].double()
        shares = 100 * counts / counts.sum()
        print(f"{split}: labelled pixels by class: "
              + ", ".join(f"{n} {s:.1f}%" for n, s in zip(CLASS_NAMES, shares.tolist())))
        StitchedScorer(tiles, len(CLASS_NAMES), torch.device("cpu")).check_overlaps()


if __name__ == "__main__":
    main()
