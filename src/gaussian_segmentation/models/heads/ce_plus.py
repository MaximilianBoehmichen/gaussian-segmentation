from typing import Annotated

import torch
from annotated_types import Gt, Interval
from torch import nn
from torch_geometric.data import Batch

from config.types import (
    CellCandidateIndices,
    CellCandidatePositions,
    CellVoxelFeatures,
    CellVoxelIntensities,
    GaussianFeatureTensor,
    VoxelCoords,
)
from gaussian_segmentation.dataset import ControlGraphBatch
from gaussian_segmentation.models.heads.ce import CrossAttentionHead

# Cells rendered at once, ~1 GB of temporary tensors with k = 24
RENDER_CHUNK_CELLS = 512


class CrossAttentionPlusHead(CrossAttentionHead):
    """The CrossAttentionHead, whose voxel queries also get the intensity of the fitted
    Gaussians rendered at their voxel.
    """

    intensity_proj: nn.Linear

    def __init__(
            self,
            latent_dim: Annotated[int, Gt(0)],
            num_classes: Annotated[int, Gt(0)] = 5,
            hidden_dim: Annotated[int, Gt(0)] = 128,
            num_layers: Annotated[int, Gt(0)] = 2,
            heads: Annotated[int, Gt(0)] = 4,
            rff_sigma: Annotated[float, Gt(0)] = 0.1,
            rff_features: Annotated[int, Gt(0)] = 64,
            dropout: Annotated[float, Interval(ge=0, lt=1)] = 0.0,
            attention_dropout: Annotated[float, Interval(ge=0, lt=1)] = 0.0,
    ) -> None:
        """Initializes the head.

        Args:
            latent_dim (int): Size of the latent vector per node.
            num_classes (int): Number of output classes.
            hidden_dim (int): Width of the cross-attention, must be divisible by heads.
            num_layers (int): Number of cross-attention blocks.
            heads (int): Number of attention heads.
            rff_sigma (float): Standard deviation of the fixed RFF frequencies, in 1/voxel.
            rff_features (int): Number of RFF frequencies, the encoding has twice as many.
            dropout (float): Dropout of the attention and FFN outputs before each residual.
            attention_dropout (float): Dropout of the attention weights.
        """
        super().__init__(
            latent_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            heads=heads,
            rff_sigma=rff_sigma,
            rff_features=rff_features,
            dropout=dropout,
            attention_dropout=attention_dropout,
        )

        self.intensity_proj = nn.Linear(1, hidden_dim)

    def _queries(
            self,
            offsets: VoxelCoords,
            relative: CellCandidatePositions,
            candidates: CellCandidateIndices,
            data: Batch,
            control_graph: ControlGraphBatch,
    ) -> CellVoxelFeatures:
        """The voxel queries of all cells, from the voxel positions and the rendered intensity.

        Args:
            offsets (VoxelCoords): The voxels relative to the cell center, the same for every cell.
            relative (CellCandidatePositions): The candidates relative to their cell center.
            candidates (CellCandidateIndices): The node indices of the candidates.
            data (Batch): The batched Gaussian graphs.
            control_graph (ControlGraphBatch): The batched control graphs.

        Returns:
            The voxel queries per cell.
        """
        intensities = self._render_intensities(
            offsets, relative, candidates, data.x, int(control_graph["k"][0])
        )

        return super()._queries(
            offsets, relative, candidates, data, control_graph
        ) + self.intensity_proj(intensities.unsqueeze(-1))

    @torch.no_grad()
    def _render_intensities(
            self,
            offsets: VoxelCoords,
            relative: CellCandidatePositions,
            candidates: CellCandidateIndices,
            x: GaussianFeatureTensor,
            k: Annotated[int, Gt(0)],
    ) -> CellVoxelIntensities:
        """Renders the fitted intensity field at the voxels of each cell.

        As in knn.query_control_points, each voxel uses the k nearest candidates (L2) of
        its cell, weighted as in GaussianIntensityField.forward.

        Args:
            offsets (VoxelCoords): The voxels relative to the cell center, the same for every cell.
            relative (CellCandidatePositions): The candidates relative to their cell center.
            candidates (CellCandidateIndices): The node indices of the candidates.
            x (GaussianFeatureTensor): The node features, starting with the 6 Cholesky
                entries of the precision and the intensity.
            k (int): Gaussians per voxel, as in the fitting.

        Returns:
            The rendered intensity per cell and voxel.
        """
        tril = torch.tril_indices(3, 3, device=x.device)
        intensities = []

        with torch.amp.autocast(x.device.type, enabled=False):
            for rel, cand in zip(
                    relative.float().split(RENDER_CHUNK_CELLS),
                    candidates.split(RENDER_CHUNK_CELLS),
            ):
                num_cells = rel.shape[0]
                distances = torch.cdist(offsets.expand(num_cells, -1, -1), rel)
                nearest = distances.topk(k, dim=-1, largest=False).indices.flatten(1)

                features = x[cand, :7].float().gather(
                    1, nearest.unsqueeze(-1).expand(-1, -1, 7)
                ).view(num_cells, -1, k, 7)
                diff = offsets.view(1, -1, 1, 3) - rel.gather(
                    1, nearest.unsqueeze(-1).expand(-1, -1, 3)
                ).view(num_cells, -1, k, 3)

                L = features.new_zeros(*features.shape[:-1], 3, 3)
                L[..., tril[0], tril[1]] = features[..., :6]
                # (x - mu)^T L L^T (x - mu) = |L^T (x - mu)|^2
                inner = (L.mT @ diff.unsqueeze(-1)).squeeze(-1).square().sum(dim=-1)

                weights = torch.exp(-0.5 * inner)
                weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)
                intensities.append((weights * features[..., 6]).sum(dim=-1))

        return torch.cat(intensities)
