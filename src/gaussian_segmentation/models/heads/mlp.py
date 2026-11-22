from typing import Annotated

import torch
import torch.nn.functional as F
from annotated_types import Gt
from torch import nn
from torch_geometric.data import Batch, Data

from config.types import (
    GaussianFeatureTensor,
    MuTensor,
    NodeLatents,
    NodeLogProbs,
    VoxelCoords,
    VoxelCoordsBatch,
    VoxelKNN,
    VoxelLogProbsBatch,
    VoxelLogWeights,
)
from gaussian_segmentation.dataset import (
    ControlGraph,
    ControlGraphBatch,
    expand_voxel_graph,
)


class MLPHead(nn.Module):
    """Classifies each node and mixes the classes per voxel with the Gaussian weights."""

    mlp: nn.Sequential

    def __init__(
            self,
            latent_dim: Annotated[int, Gt(0)],
            num_classes: Annotated[int, Gt(0)] = 5,
            hidden_dim: Annotated[int, Gt(0)] = 128,
            num_layers: Annotated[int, Gt(0)] = 2,
    ) -> None:
        """Initializes the head.

        Args:
            latent_dim (int): Size of the latent vector per node.
            num_classes (int): Number of output classes.
            hidden_dim (int): Width of the hidden layers.
            num_layers (int): Number of linear layers, including the output layer.
        """
        super().__init__()

        layers: list[nn.Module] = []
        in_dim = latent_dim

        for _ in range(num_layers - 1):
            layers += [
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.LeakyReLU(0.2),
            ]
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(
            self,
            latents: NodeLatents,
            data: Batch,
            control_graph: ControlGraphBatch,
            coords: VoxelCoordsBatch,
    ) -> VoxelLogProbsBatch:
        """Predicts the class log-probabilities of the given voxels.

        Args:
            latents (NodeLatents): The latent vector per node.
            data (Batch): The batched Gaussian graphs.
            control_graph (ControlGraphBatch): The batched control graphs.
            coords (VoxelCoordsBatch): The voxel coordinates per sample.

        Returns:
            The log-probabilities per sample and voxel, to be used with NLLLoss.
        """
        node_log_p: NodeLogProbs = F.log_softmax(self.mlp(latents), dim=-1)
        outputs = []

        for i in range(data.num_graphs):
            start, end = data.ptr[i], data.ptr[i + 1]
            pos = data.pos[start:end]
            graph: ControlGraph = {
                "candidates": control_graph["candidates"][i],
                "range_min": control_graph["range_min"][i],
                "spacing": control_graph["spacing"][i],
                "grid_shape": control_graph["grid_shape"][i],
                "k": int(control_graph["k"][i]),
            }

            knn_idx = expand_voxel_graph(
                Data(pos=pos), graph, coords[i], batch_size=100_000
            )
            log_w = self._log_weights(data.x[start:end], pos, coords[i], knn_idx)

            outputs.append(
                torch.logsumexp(
                    log_w.unsqueeze(-1) + node_log_p[start:end][knn_idx], dim=1
                )
            )

        return torch.stack(outputs)

    @staticmethod
    @torch.no_grad()
    def _log_weights(
            x: GaussianFeatureTensor,
            pos: MuTensor,
            coords: VoxelCoords,
            knn_idx: VoxelKNN,
    ) -> VoxelLogWeights:
        """Computes the log reconstruction weights of the fitting, floored at 1e-12.

        Args:
            x (GaussianFeatureTensor): Node features of one graph, the first 6 are the Cholesky values.
            pos (MuTensor): The Gaussian centers of one graph.
            coords (VoxelCoords): The voxel coordinates.
            knn_idx (VoxelKNN): The Gaussian indices per voxel.

        Returns:
            The log-weights per voxel and neighbor.
        """
        with torch.amp.autocast(x.device.type, enabled=False):
            tril = torch.tril_indices(3, 3, device=x.device)
            L = torch.zeros(x.shape[0], 3, 3, device=x.device, dtype=torch.float32)
            L[:, tril[0], tril[1]] = x[:, :6].float()
            precision = L @ L.mT

            diff = coords.float().unsqueeze(1) - pos.float()[knn_idx]
            d2 = torch.einsum("nki,nkij,nkj->nk", diff, precision[knn_idx], diff)

            w = torch.exp(-0.5 * d2)
            w = w / (w.sum(dim=1, keepdim=True) + 1e-6)

            return w.clamp(min=1e-12).log()
