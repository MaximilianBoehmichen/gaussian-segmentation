from typing import Annotated

import torch.nn.functional as F
from annotated_types import Gt, Interval
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import GraphConv

from config.types import (
    CellIndicesBatch,
    EdgeIndex,
    NodeLatents,
    VoxelCoordsBatch,
    VoxelLogProbsBatch,
)
from gaussian_segmentation.dataset import ControlGraphBatch


class ResidualGraphConv(nn.Module):
    """A pre-activation residual GraphConv block (res+ of DeeperGCN)."""

    dropout: float
    norm: nn.LayerNorm
    conv: GraphConv

    def __init__(
            self,
            dim: Annotated[int, Gt(0)],
            aggr: str,
            dropout: Annotated[float, Interval(ge=0, lt=1)] = 0.0,
    ) -> None:
        """Initializes the block.

        Args:
            dim (int): Width of the node features.
            aggr (str): Aggregation of the neighbors.
            dropout (float): Feature dropout before the GraphConv layer.
        """
        super().__init__()

        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.conv = GraphConv(dim, dim, aggr=aggr)

    def forward(self, x: NodeLatents, edge_index: EdgeIndex) -> NodeLatents:
        """Updates the nodes of one level.

        Args:
            x (NodeLatents): The node features.
            edge_index (EdgeIndex): The edges within the level.

        Returns:
            The updated node features.
        """
        h = F.leaky_relu(self.norm(x), negative_slope=0.2)
        h = F.dropout(h, p=self.dropout, training=self.training)

        return x + self.conv(h, edge_index)


class GNN3(nn.Module):
    """A GraphConv U-Net on the levels of AddControlLevels that passes its latents to a head."""

    head: nn.Module
    input_proj: nn.Sequential
    input_conv: GraphConv
    encoder: nn.ModuleList
    down_norms: nn.ModuleList
    down_convs: nn.ModuleList
    up_norms: nn.ModuleList
    skip_norms: nn.ModuleList
    up_convs: nn.ModuleList
    decoder: nn.ModuleList
    final_norm: nn.LayerNorm
    output_proj: nn.Linear

    def __init__(
            self,
            head: nn.Module,
            in_channels: Annotated[int, Gt(0)],
            hidden_dim: Annotated[int, Gt(0)],
            latent_dim: Annotated[int, Gt(0)],
            encoder_layers: tuple[int, ...] = (2, 2, 2, 2),
            decoder_layers: tuple[int, ...] = (2, 1, 1),
            dropout: Annotated[float, Interval(ge=0, lt=1)] = 0.0,
    ) -> None:
        """Initializes the model.

        Args:
            head (nn.Module): Called with (latents, level 0 of data, control_graph, queries).
            in_channels (int): Number of features per Gaussian.
            hidden_dim (int): Width of the GraphConv layers on all levels.
            latent_dim (int): Size of the latent vector per Gaussian.
            encoder_layers (tuple[int, ...]): GraphConv layers per level on the way down,
                the last level is the bottom.
            decoder_layers (tuple[int, ...]): GraphConv layers per level on the way up,
                starting with level 0.
            dropout (float): Feature dropout before each GraphConv layer within a level
                except the first.
        """
        super().__init__()

        transitions = len(encoder_layers) - 1

        self.head = head
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.input_conv = GraphConv(hidden_dim, hidden_dim, aggr="add")
        # The input_conv is the first layer of level 0
        self.encoder = nn.ModuleList(
            nn.ModuleList(
                ResidualGraphConv(hidden_dim, "mean" if level else "add", dropout)
                for _ in range(layers if level else layers - 1)
            )
            for level, layers in enumerate(encoder_layers)
        )
        self.down_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in range(transitions)
        )
        self.down_convs = nn.ModuleList(
            GraphConv((hidden_dim, 3), hidden_dim, aggr="mean")
            for _ in range(transitions)
        )
        self.up_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in range(transitions)
        )
        self.skip_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in range(transitions)
        )
        self.up_convs = nn.ModuleList(
            GraphConv((hidden_dim, hidden_dim), hidden_dim) for _ in range(transitions)
        )
        self.decoder = nn.ModuleList(
            nn.ModuleList(
                ResidualGraphConv(hidden_dim, "mean" if level else "add", dropout)
                for _ in range(layers)
            )
            for level, layers in enumerate(decoder_layers)
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(
            self,
            data: Batch,
            control_graph: ControlGraphBatch,
            queries: VoxelCoordsBatch | CellIndicesBatch,
    ) -> VoxelLogProbsBatch:
        """Computes the latents of the Gaussians and passes them to the head.

        Args:
            data (Batch): The batched HeteroData graphs of AddControlLevels.
            control_graph (ControlGraphBatch): The batched control graphs.
            queries (VoxelCoordsBatch | CellIndicesBatch): Passed to the head.

        Returns:
            The output of the head.
        """
        near = [
            data[f"level{i}", "near", f"level{i}"].edge_index
            for i in range(len(self.encoder))
        ]
        down = [
            data[f"level{i}", "down", f"level{i + 1}"].edge_index
            for i in range(len(self.down_convs))
        ]

        x = self.input_proj(data["level0"].x)
        x = self.input_conv(x, near[0])
        skips = []

        for level, blocks in enumerate(self.encoder):
            if level > 0:
                skips.append(x)
                h = F.leaky_relu(self.down_norms[level - 1](x), negative_slope=0.2)
                x = self.down_convs[level - 1](
                    (h, data[f"level{level}"].x), down[level - 1]
                )

            for block in blocks:
                x = block(x, near[level])

        for level in reversed(range(len(self.decoder))):
            h = F.leaky_relu(self.up_norms[level](x), negative_slope=0.2)
            skip = F.leaky_relu(self.skip_norms[level](skips[level]), negative_slope=0.2)
            x = self.up_convs[level]((h, skip), down[level].flip(0))

            for block in self.decoder[level]:
                x = block(x, near[level])

        x = F.leaky_relu(self.final_norm(x), negative_slope=0.2)

        return self.head(self.output_proj(x), data["level0"], control_graph, queries)
