import torch
from torch import nn


class LayerScale(nn.Module):
    """
    Learned scale of each channel of a residual branch.

    Parameters
    ----------
    width : int
        Token width.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        self.gamma: nn.Parameter = nn.Parameter(torch.full((width,), 1e-5))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Scale each channel.

        Parameters
        ----------
        tokens : torch.Tensor
            Shape ``(..., width)``.

        Returns
        -------
        torch.Tensor
            The same shape.
        """
        return tokens * self.gamma
