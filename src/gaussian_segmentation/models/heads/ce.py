import math
from typing import Annotated

import torch
import torch.nn.functional as F
from annotated_types import Gt, Interval
from torch import nn
from torch_geometric.data import Batch

from config.types import (
    CellCandidateIndices,
    CellCandidatePositions,
    CellIndicesBatch,
    CellTokens,
    CellVoxelFeatures,
    FourierFeatures,
    NodeLatents,
    VoxelCoords,
    VoxelLogProbsBatch,
)
from gaussian_segmentation.dataset import (
    ControlGraphBatch,
    control_points,
    voxel_coords,
)


class CrossAttentionBlock(nn.Module):
    """A pre-LN Transformer decoder block with cross-attention only."""

    heads: int
    dropout: float
    attention_dropout: float
    norm_query: nn.LayerNorm
    norm_tokens: nn.LayerNorm
    query: nn.Linear
    key: nn.Linear
    value: nn.Linear
    out: nn.Linear
    norm_ffn: nn.LayerNorm
    ffn: nn.Sequential

    def __init__(
            self,
            dim: Annotated[int, Gt(0)],
            heads: Annotated[int, Gt(0)],
            dropout: Annotated[float, Interval(ge=0, lt=1)] = 0.0,
            attention_dropout: Annotated[float, Interval(ge=0, lt=1)] = 0.0,
    ) -> None:
        """Initializes the block.

        Args:
            dim (int): Width of the voxel features and tokens, must be divisible by heads.
            heads (int): Number of attention heads.
            dropout (float): Dropout of the attention and FFN outputs before each residual.
            attention_dropout (float): Dropout of the attention weights.
        """
        super().__init__()

        self.heads = heads
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.norm_query = nn.LayerNorm(dim)
        self.norm_tokens = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LeakyReLU(0.2),
            nn.Linear(dim, dim),
        )

    def forward(self, h: CellVoxelFeatures, tokens: CellTokens) -> CellVoxelFeatures:
        """Lets the voxels of each cell attend to the tokens of the same cell.

        Args:
            h (CellVoxelFeatures): The voxel features per cell.
            tokens (CellTokens): The candidate tokens per cell.

        Returns:
            The updated voxel features.
        """
        tokens = self.norm_tokens(tokens)

        q = self._split_heads(self.query(self.norm_query(h)))
        k = self._split_heads(self.key(tokens))
        v = self._split_heads(self.value(tokens))

        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attention_dropout if self.training else 0.0
        )
        attended = attended.transpose(1, 2).flatten(2)

        h = h + F.dropout(self.out(attended), p=self.dropout, training=self.training)
        h = h + F.dropout(
            self.ffn(self.norm_ffn(h)), p=self.dropout, training=self.training
        )

        return h

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(cells, length, dim) -> (cells, heads, length, dim / heads)."""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)


class CrossAttentionHead(nn.Module):
    """Lets all voxels of a cell attend to the cell's candidate Gaussians.

    The voxel queries and the candidate tokens get random Fourier features of their
    position relative to the cell center, with the same frequencies.
    """

    rff_frequencies: torch.Tensor
    query_proj: nn.Linear
    latent_proj: nn.Linear
    position_proj: nn.Linear
    blocks: nn.ModuleList
    norm: nn.LayerNorm
    classifier: nn.Linear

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
        super().__init__()

        if hidden_dim % heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads})"
            )

        self.register_buffer(
            "rff_frequencies", torch.randn(3, rff_features) * rff_sigma
        )
        self.query_proj = nn.Linear(2 * rff_features, hidden_dim)
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)
        self.position_proj = nn.Linear(2 * rff_features, hidden_dim)
        self.blocks = nn.ModuleList(
            CrossAttentionBlock(hidden_dim, heads, dropout, attention_dropout)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
            self,
            latents: NodeLatents,
            data: Batch,
            control_graph: ControlGraphBatch,
            cells: CellIndicesBatch,
    ) -> VoxelLogProbsBatch:
        """Predicts the class log-probabilities of all voxels of the given cells.

        Args:
            latents (NodeLatents): The latent vector per node.
            data (Batch): The batched Gaussian graphs.
            control_graph (ControlGraphBatch): The batched control graphs.
            cells (CellIndicesBatch): The flat cell indices per sample.

        Returns:
            The log-probabilities per sample and voxel, cell by cell and within a cell
            in the order of voxel_coords, to be used with NLLLoss.
        """
        batch_size, num_cells = cells.shape
        range_min = control_graph["range_min"].cpu()
        spacing = control_graph["spacing"].cpu()
        grid_shape = control_graph["grid_shape"].cpu()

        points = torch.stack(
            [
                control_points(
                    range_min[i], range_min[i] + grid_shape[i] * spacing[i], spacing[i]
                )[0]
                for i in range(batch_size)
            ]
        ).to(cells.device)
        centers = points.gather(1, cells.unsqueeze(-1).expand(-1, -1, points.shape[-1]))

        candidates = control_graph["candidates"].long()
        candidates = candidates.gather(
            1, cells.unsqueeze(-1).expand(-1, -1, candidates.shape[-1])
        ) + data.ptr[:-1].view(-1, 1, 1)

        relative = data.pos[candidates] - centers.unsqueeze(-2)
        tokens: CellTokens = self.latent_proj(latents[candidates]) + self.position_proj(
            self._fourier_features(relative)
        )

        # The voxels of the first cell relative to its control point, the same for every cell
        offsets = (
                voxel_coords(tuple(int(s) for s in spacing[0]), cells.device)
                + range_min[0].to(cells.device)
                - points[0, 0]
        )
        h = self._queries(
            offsets,
            relative.flatten(0, 1),
            candidates.flatten(0, 1),
            data,
            control_graph,
        )

        tokens = tokens.flatten(0, 1)
        for block in self.blocks:
            h = block(h, tokens)

        log_p = F.log_softmax(self.classifier(self.norm(h)), dim=-1)

        return log_p.view(batch_size, -1, log_p.shape[-1])

    def _queries(
            self,
            offsets: VoxelCoords,
            relative: CellCandidatePositions,
            candidates: CellCandidateIndices,
            data: Batch,
            control_graph: ControlGraphBatch,
    ) -> CellVoxelFeatures:
        """The voxel queries of all cells, from the voxel positions in the cell.

        Args:
            offsets (VoxelCoords): The voxels relative to the cell center, the same for every cell.
            relative (CellCandidatePositions): The candidates relative to their cell center.
            candidates (CellCandidateIndices): The node indices of the candidates.
            data (Batch): The batched Gaussian graphs.
            control_graph (ControlGraphBatch): The batched control graphs.

        Returns:
            The voxel queries per cell.
        """
        return self.query_proj(self._fourier_features(offsets)).expand(
            relative.shape[0], -1, -1
        )

    def _fourier_features(self, positions: torch.Tensor) -> FourierFeatures:
        """[cos(2π p B), sin(2π p B)] in float32."""
        with torch.amp.autocast(positions.device.type, enabled=False):
            phases = 2 * math.pi * positions.float() @ self.rff_frequencies

            return torch.cat([phases.cos(), phases.sin()], dim=-1)
