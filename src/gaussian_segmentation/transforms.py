import torch
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import coalesce


class AddPosToX(BaseTransform):
    """Appends the voxel positions, mapped to about [-1, 1], to the node features.

    The positions are centered on the volume and divided by half of its largest side,
    the same factor for every axis. data.pos itself stays in voxel units.
    """

    center: torch.Tensor
    half_extent: float

    def __init__(self, spatial_shape: tuple[int, ...] = (160, 192, 224)) -> None:
        """Initializes the transform.

        Args:
            spatial_shape (tuple[int, ...]): Shape of the volume, the OASIS shape by default.
        """
        self.center = (torch.tensor(spatial_shape, dtype=torch.float32) - 1) / 2
        self.half_extent = max(spatial_shape) / 2

    def forward(self, data: Data) -> Data:
        """Adds the normalized positions to data.x.

        Args:
            data (Data): The graph.

        Returns:
            The graph with 3 additional node features.
        """
        pos = (data.pos - self.center.to(data.pos)) / self.half_extent
        data.x = torch.cat([data.x, pos], dim=-1)

        return data


class AddEdgeLength(BaseTransform):
    """Appends the length of the relative edge position to the edge features."""

    def forward(self, data: Data) -> Data:
        """Adds the edge lengths to data.edge_attr.

        Args:
            data (Data): The graph with edge_attr = pos[src] - pos[dst].

        Returns:
            The graph with 1 additional edge feature.
        """
        length = data.edge_attr.norm(dim=-1, keepdim=True)
        data.edge_attr = torch.cat([data.edge_attr, length], dim=-1)

        return data


class ToBidirectional(BaseTransform):
    """Adds the reverse of every edge and removes duplicates."""

    antisymmetric_attr: bool

    def __init__(self, antisymmetric_attr: bool = True) -> None:
        """Initializes the transform.

        Args:
            antisymmetric_attr (bool): Whether edge_attr flips its sign for the reverse edge
                (true for relative positions pos[src] - pos[dst]), otherwise it is copied.
        """
        self.antisymmetric_attr = antisymmetric_attr

    def forward(self, data: Data) -> Data:
        """Makes the graph of the data bidirectional.

        Args:
            data (Data): The graph.

        Returns:
            The graph with both directions of every edge.
        """
        src, dst = data.edge_index
        edge_index = torch.cat([data.edge_index, torch.stack([dst, src])], dim=1)
        edge_attr = data.edge_attr

        if edge_attr is not None:
            reverse_attr = -edge_attr if self.antisymmetric_attr else edge_attr
            edge_attr = torch.cat([edge_attr, reverse_attr])

        data.edge_index, data.edge_attr = coalesce(
            edge_index, edge_attr, num_nodes=data.num_nodes, reduce="mean"
        )

        return data
