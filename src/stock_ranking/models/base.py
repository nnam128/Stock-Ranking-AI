"""Replaceable PyTorch components for the two-branch, three-head architecture."""

from abc import ABC, abstractmethod

from torch import Tensor, nn

from .contracts import ModelInputs, ModelOutputs


class BaseTemporalEncoder(nn.Module, ABC):
    """Share weights across tickers; preserve B and N, reduce only history L."""

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Size of each temporal embedding."""

    @abstractmethod
    def forward(self, temporal: Tensor, valid_mask: Tensor) -> Tensor:
        """[B,N,L,F_time] -> [B,N,output_dim]; sanitize and mask padding."""


class BaseCrossSectionalEncoder(nn.Module, ABC):
    """Exchange context within each query, retaining one embedding per ticker.

    No ticker positional encoding or causal mask. In eval mode, permuting tickers
    and their mask must permute outputs identically. Queries never attend across B.
    """

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Size of each cross-sectional embedding."""

    @abstractmethod
    def forward(self, snapshot: Tensor, valid_mask: Tensor) -> Tensor:
        """[B,N,F_cross] -> [B,N,output_dim]; True mask means a valid token.

        Sanitize padding before projection; invert valid_mask for PyTorch's
        key-padding convention and mask invalid output positions afterwards.
        """


class BaseFusion(nn.Module, ABC):
    """Combine embeddings at the same ticker position without query pooling."""

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Size of each shared embedding supplied to all heads."""

    @abstractmethod
    def forward(
        self, temporal: Tensor, cross_sectional: Tensor, valid_mask: Tensor
    ) -> Tensor:
        """Two [B,N,D_branch] tensors -> [B,N,output_dim], masking padding."""


class BasePredictionHead(nn.Module, ABC):
    @abstractmethod
    def forward(self, embedding: Tensor, valid_mask: Tensor) -> Tensor:
        """[B,N,D_fusion] -> [B,N,1], with a linear final layer and masked padding."""


class BaseRankingModel(nn.Module, ABC):
    @abstractmethod
    def forward(self, inputs: ModelInputs) -> ModelOutputs:
        """Run parallel encoders, fusion and the configured independent scalar heads.

        Preserve input ticker order and validity. Targets, losses, inverse target
        transforms, risk-adjusted scoring and rank fusion belong outside forward.
        """
