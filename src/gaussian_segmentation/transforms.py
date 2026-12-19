import torch
from scipy.spatial import KDTree
from torch_geometric.data import Data, HeteroData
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


class AddControlLevels(BaseTransform):
    """Adds coarser levels of control nodes and converts the graph to a HeteroData.

    The Gaussians are the nodes of "level0". Each further level has a control node at the
    center of every occupied grid cell, its features are its normalized position. "down"
    edges connect each node to the control node of its cell, "near" edges connect the
    neighbors within a level: the edges of the data on level 0, the up to 26 adjacent
    cells on the other levels. The edge_attr of the data is dropped.
    """

    cell_sizes: tuple[int, ...]
    center: torch.Tensor
    half_extent: float

    def __init__(
            self,
            cell_sizes: tuple[int, ...] = (8, 16, 32),
            spatial_shape: tuple[int, ...] = (160, 192, 224),
    ) -> None:
        """Initializes the transform.

        Args:
            cell_sizes (tuple[int, ...]): Cell size of each level in voxels, each a multiple
                of the previous one.
            spatial_shape (tuple[int, ...]): Shape of the volume, the OASIS shape by default.
        """
        self.cell_sizes = cell_sizes
        self.center = (torch.tensor(spatial_shape, dtype=torch.float32) - 1) / 2
        self.half_extent = max(spatial_shape) / 2

    def forward(self, data: Data) -> HeteroData:
        """Builds the levels of the data.

        Args:
            data (Data): The graph of the Gaussians, on the CPU.

        Returns:
            The graph with the node types "level0", "level1", ...
        """
        graph = HeteroData()
        graph["level0"].x = data.x
        graph["level0"].pos = data.pos
        graph["level0", "near", "level0"].edge_index = data.edge_index

        pos = data.pos

        for level, cell_size in enumerate(self.cell_sizes, start=1):
            cells, control_nodes = torch.unique(
                torch.floor(pos / cell_size).long(), dim=0, return_inverse=True
            )
            neighbors = torch.from_numpy(
                KDTree(cells.numpy()).query_pairs(
                    1, p=float("inf"), output_type="ndarray"
                )
            ).T
            pos = cells * cell_size + (cell_size - 1) / 2

            graph[f"level{level}"].x = (pos - self.center) / self.half_extent
            graph[f"level{level - 1}", "down", f"level{level}"].edge_index = torch.stack(
                [torch.arange(control_nodes.numel()), control_nodes]
            )
            graph[f"level{level}", "near", f"level{level}"].edge_index = torch.cat(
                [neighbors, neighbors.flip(0)], dim=1
            )

        return graph
