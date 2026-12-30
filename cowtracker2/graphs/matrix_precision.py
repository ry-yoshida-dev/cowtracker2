from enum import Enum

import torch
from torch import nn


class MatrixPrecision(Enum):
    """
    Type of the matrix products and convolutions of the network.

    Everything else (normalizations, scales, position embeddings, tokens between the blocks of the clip encoder, and
    coordinates) stays ``float32``. ``BFLOAT16`` therefore computes what upstream computes under ``bfloat16`` autocast
    on a GPU, the setting of the paper, with weights of half the size.
    """

    FLOAT32 = "float32"
    BFLOAT16 = "bfloat16"

    @property
    def dtype(self) -> torch.dtype:
        """The type for PyTorch."""
        match self:
            case MatrixPrecision.FLOAT32:
                return torch.float32
            case MatrixPrecision.BFLOAT16:
                return torch.bfloat16

    def apply_to(self, module: nn.Module) -> None:
        """
        Convert the weights of the matrix products and convolutions in place, one layer after the other.

        Parameters
        ----------
        module : nn.Module
            Module of this package.
        """
        for layer in module.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                layer.to(self.dtype)
