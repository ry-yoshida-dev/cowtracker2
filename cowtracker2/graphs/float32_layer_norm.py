import torch
from torch import nn
from torch.nn import functional


class Float32LayerNorm(nn.LayerNorm):
    """Layer normalization computed in ``float32`` whatever the input type, as autocast does on a GPU."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Normalize the last axis.

        Parameters
        ----------
        input : torch.Tensor
            Values of any floating-point type.

        Returns
        -------
        torch.Tensor
            Normalized values of the same shape, ``float32``.
        """
        return functional.layer_norm(input.float(), self.normalized_shape, self.weight, self.bias, self.eps)
