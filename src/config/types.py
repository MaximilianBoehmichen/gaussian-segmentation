from typing import Literal

import torch
from jaxtyping import Float, Float32, Float64, Int, Int64, UInt8

type Split = Literal["train", "val", "test"]

type OasisLabel = UInt8[torch.Tensor, "LR SI AP"]
type OasisLabelTensor = Int64[torch.Tensor, "LR SI AP"]
type OasisVolume = Float32[torch.Tensor, "LR SI AP"]
type OasisVolumeTensor = Float64[torch.Tensor, "LR SI AP"]

type OasisLabelBatch = UInt8[OasisLabel, "B"]  # noqa: F821
type OasisVolumeBatch = Float32[OasisVolume, "B"]  # noqa: F821

type CompressedMask = tuple[bytes, tuple[int, ...]]

type Label = OasisLabel
type LabelTensor = OasisLabelTensor
type Volume = OasisVolume
type VolumeTensor = OasisVolumeTensor

type RotationMatrix = Float64[torch.Tensor, "N 3 3"]

type IntIndices = Int[torch.Tensor, "V 3"]
type FloatIndices = Float[torch.Tensor, "V 3"]

type CoordsBatch = Float32[torch.Tensor, "N 3"]
type MuTensor = Float[torch.Tensor, "num_gaussians 3"]
type PrecisionTensor = Float32[torch.Tensor, "num_gaussians 3 3"]
type GaussianFeatureTensor = Float32[torch.Tensor, "num_gaussians features"]

type EdgeIndex = Int64[torch.Tensor, "2 num_edges"]
type EdgeAttrTensor = Float32[torch.Tensor, "num_edges edge_dim"]

type NodeLatents = Float[torch.Tensor, "num_nodes latent_dim"]
type NodeLogProbs = Float[torch.Tensor, "num_nodes num_classes"]

type VoxelCoords = Float32[torch.Tensor, "num_voxels 3"]
type VoxelCoordsBatch = Float32[torch.Tensor, "B num_voxels 3"]
type VoxelKNN = Int64[torch.Tensor, "num_voxels k"]
type VoxelKNNBatch = Int64[VoxelKNN, "B"]  # noqa: F821
type VoxelLogWeights = Float[torch.Tensor, "num_voxels k"]
type VoxelLogProbs = Float[torch.Tensor, "num_voxels num_classes"]
type VoxelLogProbsBatch = Float[torch.Tensor, "B num_voxels num_classes"]
type VoxelIndicesBatch = Int64[torch.Tensor, "B num_voxels"]
type VoxelTargets = Int64[torch.Tensor, "num_voxels"]  # noqa: F821
type VoxelIndices = Int64[torch.Tensor, "num_voxels"]  # noqa: F821
type LabelBatch = UInt8[torch.Tensor, "B LR SI AP"]

type ConfusionMatrix = Int64[torch.Tensor, "num_classes num_classes"]
type SampleClassDice = Float[torch.Tensor, "num_samples foreground_classes"]
type SampleMetric = Float[torch.Tensor, "num_samples"]  # noqa: F821

type CellIndices = Int64[torch.Tensor, "num_cells"]  # noqa: F821
type CellIndicesBatch = Int64[torch.Tensor, "B num_cells"]
type CellVoxelIndices = Int64[torch.Tensor, "num_cells cell_volume"]
type CellTokens = Float[torch.Tensor, "num_cells k_candidates dim"]
type CellVoxelFeatures = Float[torch.Tensor, "num_cells cell_volume dim"]
type CellVoxelIntensities = Float32[torch.Tensor, "num_cells cell_volume"]
type CellCandidatePositions = Float32[torch.Tensor, "num_cells k_candidates 3"]
type CellCandidateIndices = Int64[torch.Tensor, "num_cells k_candidates"]
type FourierFeatures = Float32[torch.Tensor, "*batch rff_dim"]

type ControlPoints = Float32[torch.Tensor, "num_control_points 3"]
type ControlPointCandidates = Int[torch.Tensor, "num_control_points k_candidates"]
type ControlPointCandidatesBatch = Int[
    torch.Tensor, "B num_control_points k_candidates"
]
type GridVector = Float32[torch.Tensor, "3"]
type GridVectorBatch = Float32[torch.Tensor, "B 3"]
type GridShape = Int64[torch.Tensor, "3"]
type GridShapeBatch = Int64[torch.Tensor, "B 3"]
type KBatch = Int64[torch.Tensor, "B"]  # noqa: F821
