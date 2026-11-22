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
type EdgeAttrTensor = Float32[torch.Tensor, "num_edges 3"]

type VoxelCoords = Float32[torch.Tensor, "num_voxels 3"]
type VoxelKNN = Int64[torch.Tensor, "num_voxels k"]
type VoxelKNNBatch = Int64[VoxelKNN, "B"]  # noqa: F821

type ControlPoints = Float32[torch.Tensor, "num_control_points 3"]
type ControlPointCandidates = Int[torch.Tensor, "num_control_points k_candidates"]
type GridVector = Float32[torch.Tensor, "3"]
type GridShape = Int64[torch.Tensor, "3"]
