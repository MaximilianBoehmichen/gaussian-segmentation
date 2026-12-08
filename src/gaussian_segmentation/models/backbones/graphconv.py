from typing import Annotated

import torch.nn.functional as F
from annotated_types import Gt, Interval
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import GraphConv

from config.types import CellIndicesBatch, VoxelCoordsBatch, VoxelLogProbsBatch
from gaussian_segmentation.dataset import ControlGraphBatch


class GNN2(nn.Module):
    """A flat residual GraphConv backbone that passes its node latents to a head."""

    head: nn.Module
    dropout: float
    input_proj: nn.Sequential
    convs: nn.ModuleList
    norms: nn.ModuleList
    final_norm: nn.LayerNorm
    output_proj: nn.Linear

    def __init__(
            self,
            head: nn.Module,
            in_channels: Annotated[int, Gt(0)],
            hidden_dim: Annotated[int, Gt(0)],
            latent_dim: Annotated[int, Gt(0)],
            layers: Annotated[int, Gt(0)],
            dropout: Annotated[float, Interval(ge=0, lt=1)] = 0.0,
    ) -> None:
        """Initializes the model.

        Args:
            head (nn.Module): Called with (latents, data, control_graph, queries).
            in_channels (int): Number of node features.
            hidden_dim (int): Width of the GraphConv layers.
            latent_dim (int): Size of the latent vector per node.
            layers (int): Number of GraphConv layers.
            dropout (float): Feature dropout before each GraphConv layer except the first.
        """
        super().__init__()

        self.head = head
        self.dropout = dropout
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.convs = nn.ModuleList(
            GraphConv(hidden_dim, hidden_dim, aggr="add") for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(layers - 1))
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(
            self,
            data: Batch,
            control_graph: ControlGraphBatch,
            queries: VoxelCoordsBatch | CellIndicesBatch,
    ) -> VoxelLogProbsBatch:
        """Computes the node latents and passes them to the head.

        The first layer is a plain GraphConv, the following ones are pre-activation
        residual blocks (res+ of DeeperGCN).

        Args:
            data (Batch): The batched Gaussian graphs.
            control_graph (ControlGraphBatch): The batched control graphs.
            queries (VoxelCoordsBatch | CellIndicesBatch): Passed to the head, the voxel
                coordinates for MLPHead or the cell indices for CrossAttentionHead.

        Returns:
            The output of the head.
        """
        x = self.input_proj(data.x)
        x = self.convs[0](x, data.edge_index)

        for norm, conv in zip(self.norms, self.convs[1:]):
            h = norm(x)
            h = F.leaky_relu(h, negative_slope=0.2)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + conv(h, data.edge_index)

        x = F.leaky_relu(self.final_norm(x), negative_slope=0.2)

        return self.head(self.output_proj(x), data, control_graph, queries)
