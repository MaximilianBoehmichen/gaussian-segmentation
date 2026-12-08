from typing import Annotated

import torch.nn.functional as F
from annotated_types import Gt, Interval
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import GATv2Conv

from config.types import CellIndicesBatch, VoxelCoordsBatch, VoxelLogProbsBatch
from gaussian_segmentation.dataset import ControlGraphBatch


class GNN1(nn.Module):
    """A flat residual GATv2 backbone that passes its node latents to a head."""

    head: nn.Module
    dropout: float
    input_proj: nn.Sequential
    convs: nn.ModuleList
    norms: nn.ModuleList
    output_proj: nn.Linear

    def __init__(
            self,
            head: nn.Module,
            in_channels: Annotated[int, Gt(0)],
            hidden_dim: Annotated[int, Gt(0)],
            latent_dim: Annotated[int, Gt(0)],
            layers: Annotated[int, Gt(0)],
            edge_dim: Annotated[int, Gt(0)],
            heads: Annotated[int, Gt(0)] = 4,
            dropout: Annotated[float, Interval(ge=0, lt=1)] = 0.0,
            attention_dropout: Annotated[float, Interval(ge=0, lt=1)] = 0.0,
    ) -> None:
        """Initializes the model.

        Args:
            head (nn.Module): Called with (latents, data, control_graph, queries).
            in_channels (int): Number of node features.
            hidden_dim (int): Width of the GATv2 layers, must be divisible by heads.
            latent_dim (int): Size of the latent vector per node.
            layers (int): Number of GATv2 layers.
            edge_dim (int): Number of edge features.
            heads (int): Attention heads per GATv2 layer, concatenated.
            dropout (float): Feature dropout after each layer except the last.
            attention_dropout (float): Dropout of the attention weights.
        """
        super().__init__()

        if hidden_dim % heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads})"
            )

        self.head = head
        self.dropout = dropout
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.convs = nn.ModuleList(
            GATv2Conv(
                hidden_dim,
                hidden_dim // heads,
                heads=heads,
                concat=True,
                dropout=attention_dropout,
                add_self_loops=True,
                edge_dim=edge_dim,
                fill_value=0.0,
                share_weights=False,
                residual=True,
            )
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(layers - 1))
        self.output_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(
            self,
            data: Batch,
            control_graph: ControlGraphBatch,
            queries: VoxelCoordsBatch | CellIndicesBatch,
    ) -> VoxelLogProbsBatch:
        """Computes the node latents and passes them to the head.

        Args:
            data (Batch): The batched Gaussian graphs.
            control_graph (ControlGraphBatch): The batched control graphs.
            queries (VoxelCoordsBatch | CellIndicesBatch): Passed to the head, the voxel
                coordinates for MLPHead or the cell indices for CrossAttentionHead.

        Returns:
            The output of the head.
        """
        x = self.input_proj(data.x)

        for i, conv in enumerate(self.convs):
            x = conv(x, data.edge_index, data.edge_attr)

            if i < len(self.convs) - 1:
                x = self.norms[i](x)
                x = F.leaky_relu(x, negative_slope=0.2)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return self.head(self.output_proj(x), data, control_graph, queries)
