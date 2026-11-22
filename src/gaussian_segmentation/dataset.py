from collections.abc import Callable
from pathlib import Path
from typing import Annotated, TypedDict

import faiss
import torch
from annotated_types import Ge, Gt, Interval
from torch.utils.data import Dataset
from torch_geometric.data import Data

from config.config import TrainingConfig
from config.types import (
    ControlPointCandidates,
    ControlPoints,
    EdgeIndex,
    GridShape,
    GridVector,
    MuTensor,
    OasisLabel,
    Split,
    VoxelCoords,
    VoxelKNN,
)
from gaussian_fitting import knn
from gaussian_fitting.gaussian_representation import GaussianIntensityField
from gaussian_fitting.results import decompress_mask, save_atomic

# Number of fitted samples per folder of the train_gaussians.py output
EXPECTED_SAMPLES: dict[str, int] = {"train": 394, "val": 20}


class ControlGraph(TypedDict):
    candidates: ControlPointCandidates
    range_min: GridVector
    spacing: GridVector
    grid_shape: GridShape
    k: int


class SampleInfo(TypedDict):
    sample_id: str
    repetition: int
    metrics: dict[str, float]


class GaussianGraphSample(TypedDict):
    data: Data
    mask: OasisLabel
    control_graph: ControlGraph
    info: SampleInfo


def gaussian_knn_graph(mus: MuTensor, k: int) -> EdgeIndex:
    """Exact L2 kNN graph between the Gaussians on the CPU.

    Args:
        mus (MuTensor): The Gaussian centers.
        k (int): Neighbors per Gaussian.

    Returns:
        The edges with flow neighbor -> center (PyG source_to_target).
    """
    points = mus.detach().cpu().float().contiguous().numpy()

    index = faiss.IndexFlatL2(points.shape[1])
    index.add(points)
    _, neighbors = index.search(points, k + 1)

    src = torch.from_numpy(
        neighbors[:, 1:]
    ).flatten()  # first neighbor is the Gaussian itself
    dst = torch.arange(points.shape[0]).repeat_interleave(k)

    return torch.stack([src, dst])


def control_points(
    range_min: GridVector, range_max: GridVector, spacing: GridVector
) -> tuple[ControlPoints, GridShape]:
    """The regular grid of control points, as in StructuredVoronoiFAISSKNN.

    Args:
        range_min (GridVector): Coordinates of the first control point.
        range_max (GridVector): Upper bound of the coordinates.
        spacing (GridVector): Distance between control points along each axis.

    Returns:
        The control point coordinates and the number of control points per axis.
    """
    grid_shape = torch.round((range_max - range_min) / spacing).to(torch.long) + 1
    axes = [
        torch.arange(int(grid_shape[i]), dtype=torch.float32) * spacing[i]
        + range_min[i]
        for i in range(grid_shape.numel())
    ]

    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).view(
        -1, grid_shape.numel()
    ), grid_shape


def control_point_candidates(
    mus: MuTensor, points: ControlPoints, k_candidates: int
) -> ControlPointCandidates:
    """Exact L2 candidate pool of the Gaussians per control point on the CPU.

    Args:
        mus (MuTensor): The Gaussian centers.
        points (ControlPoints): The control point coordinates.
        k_candidates (int): Candidates per control point.

    Returns:
        The candidate indices per control point.
    """
    index = faiss.IndexFlatL2(mus.shape[1])
    index.add(mus.detach().cpu().float().contiguous().numpy())
    _, candidates = index.search(points.contiguous().numpy(), k_candidates)

    return torch.from_numpy(candidates).to(torch.int32)


def voxel_coords(
    spatial_shape: tuple[int, ...], device: torch.device | str
) -> VoxelCoords:
    """All voxel coordinates, row v corresponds to mask.flatten()[v]."""
    grid_axes = [torch.arange(s, device=device) for s in spatial_shape]

    return (
        torch.stack(torch.meshgrid(*grid_axes, indexing="ij"), dim=-1)
        .float()
        .view(-1, len(spatial_shape))
    )


@torch.no_grad()
def expand_voxel_graph(
    data: Data, control_graph: ControlGraph, coords: VoxelCoords
) -> VoxelKNN:
    """Voxel -> Gaussian kNN of one sample, identical to the forward pass of the fitting.

    Args:
        data (Data): The unbatched graph, pos must be on the target device.
        control_graph (ControlGraph): The control graph of the same sample.
        coords (VoxelCoords): The voxel coordinates from voxel_coords().

    Returns:
        The Gaussian indices per voxel, local to the data.
    """
    return knn.query_control_points(
        coords,
        control_graph["candidates"].to(data.pos.device),
        data.pos,
        control_graph["range_min"],
        control_graph["spacing"],
        control_graph["grid_shape"],
        int(control_graph["k"]),
    )


class GaussianGraphDataset(Dataset[GaussianGraphSample]):
    """The Dataset class for the Gaussian Graphs fitted by train_gaussians.py."""

    root: Path
    transforms: Callable[[Data], Data]
    cache_dir: Path | None
    epoch: int
    repetitions: int
    k_graph: int

    _sample_dirs: list[Path]

    def __init__(
        self,
        root: Path | str,
        split: Split,
        *,
        transforms: Callable[[Data], Data] = lambda x: x,
        cache_dir: Path | str | None = None,
        epoch: Annotated[int, Ge(0)] = 1000,
        repetitions: Annotated[int, Gt(0)] = 10,
        k_graph: Annotated[int, Gt(0)] = 16,
        val_fraction: Annotated[float, Interval(gt=0, lt=1)] = 0.1,
        split_seed: int = 848577,
    ) -> None:
        """Initializes the dataset.

        Args:
            root (Path): Output directory of train_gaussians.py containing train/ and val/.
            split (Split): "train" and "val" are a seeded split of train/, "test" is val/.
            transforms (Callable[[Data], Data]): Non-spatial transforms applied to the Data at access,
                after the cache (e.g. ToBidirectional or encodings of data.x).
            cache_dir (Path | None): If set, the processed samples are cached there before the transforms.
            epoch (int): Which saved snapshot to use.
            repetitions (int): How many of the saved repetitions to use, len = samples * repetitions.
            k_graph (int): Neighbors per Gaussian in the L2 Gaussian graph.
            val_fraction (float): Fraction of the train/ samples used for "val".
            split_seed (int): Seed of the train/val split.
        """
        self.root = Path(root)
        self.transforms = transforms
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.epoch = epoch
        self.repetitions = repetitions
        self.k_graph = k_graph

        self._sample_dirs = self._select_samples(split, val_fraction, split_seed)

        missing = [
            d / f"{r}.pt"
            for d in self._sample_dirs
            for r in range(repetitions)
            if not (d / f"{r}.pt").exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} of {len(self)} result files missing, e.g. {missing[0]}"
            )

    def _list_samples(self, folder: str) -> list[Path]:
        """Lists the sample dirs of a folder and enforces their expected number.

        Args:
            folder (str): The folder of the train_gaussians.py output.

        Returns:
            The sorted sample dirs.
        """
        dirs = sorted(d for d in (self.root / folder).iterdir() if d.is_dir())

        if len(dirs) != EXPECTED_SAMPLES[folder]:
            raise FileNotFoundError(
                f"expected {EXPECTED_SAMPLES[folder]} samples in {self.root / folder}, found {len(dirs)}"
            )

        return dirs

    def _select_samples(
        self, split: Split, val_fraction: float, seed: int
    ) -> list[Path]:
        """Selects the sample dirs of the split.

        Args:
            split (Split): Split of the dataset.
            val_fraction (float): Fraction of the train/ samples used for "val".
            seed (int): Seed of the train/val split.

        Returns:
            The sorted sample dirs of the split.
        """
        if split == "test":
            return self._list_samples("val")

        dirs = self._list_samples("train")
        perm = torch.randperm(
            len(dirs), generator=torch.Generator().manual_seed(seed)
        ).tolist()
        n_val = round(len(dirs) * val_fraction)
        chosen = perm[:n_val] if split == "val" else perm[n_val:]

        return [dirs[i] for i in sorted(chosen)]

    def _cache_path(self, path: Path) -> Path:
        tag = f"e{self.epoch}_k{self.k_graph}"

        return (
            self.cache_dir
            / path.parent.parent.name
            / path.parent.name
            / f"{path.stem}_{tag}.pt"
        )

    @torch.no_grad()
    def _process(self, path: Path) -> GaussianGraphSample:
        """Loads a result file and computes the Gaussian graph and the control graph.

        Args:
            path (Path): Path to the result file.

        Returns:
            The untransformed dataset sample.
        """
        result = torch.load(path, weights_only=False, map_location="cpu")
        config = TrainingConfig(**result["config"])

        if config.distance != "l2":
            raise NotImplementedError(
                f"{path} was fitted with {config.distance}, only l2 is supported"
            )

        snapshots = result["epochs"]
        if self.epoch not in snapshots:
            raise KeyError(
                f"epoch {self.epoch} not saved in {path}, available: {sorted(snapshots)}"
            )

        model = GaussianIntensityField(**result["model_args"])
        model.load_state_dict(snapshots[self.epoch]["state_dict"])

        mus = model.mus.detach()
        L = model.get_L_matrix()
        tril = torch.tril_indices(model.D, model.D)

        edge_index = gaussian_knn_graph(mus, self.k_graph)

        data = Data(
            x=torch.cat([L[:, tril[0], tril[1]], model.intensities], dim=-1),
            pos=mus,
            edge_index=edge_index,
            edge_attr=mus[edge_index[0]] - mus[edge_index[1]],
        )

        spacing = torch.full((model.D,), float(config.cell_size))
        points, grid_shape = control_points(model.coord_min, model.coord_max, spacing)

        control_graph: ControlGraph = {
            "candidates": control_point_candidates(mus, points, config.k_candidates),
            "range_min": model.coord_min,
            "spacing": spacing,
            "grid_shape": grid_shape,
            "k": config.k,
        }

        return {
            "data": data,
            "mask": decompress_mask(result["mask"], result["mask_shape"]),
            "control_graph": control_graph,
            "info": {
                "sample_id": result["sample_id"],
                "repetition": result["repetition"],
                "metrics": snapshots[self.epoch]["metrics"],
            },
        }

    def __len__(self) -> int:
        """Gives the length of the dataset's current split.

        Returns:
            The number of samples times the repetitions.
        """
        return len(self._sample_dirs) * self.repetitions

    def __getitem__(self, index: int) -> GaussianGraphSample:
        """Gives the data for a given selected sample and repetition.

        Args:
            index (int): The index of the sample.

        Returns:
            The sample for the index after applied transforms.
        """
        sample_idx, rep = divmod(index, self.repetitions)
        path = self._sample_dirs[sample_idx] / f"{rep}.pt"

        if self.cache_dir is not None and self._cache_path(path).exists():
            sample = torch.load(self._cache_path(path), weights_only=False)
        else:
            sample = self._process(path)

            if self.cache_dir is not None:
                cache_path = self._cache_path(path)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                save_atomic(sample, cache_path)

        sample["data"] = self.transforms(sample["data"])

        return sample
