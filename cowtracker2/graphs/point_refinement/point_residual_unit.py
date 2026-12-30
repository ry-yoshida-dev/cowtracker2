import torch
from torch import nn
from torch.nn import functional


class PointResidualUnit(nn.Module):
    """
    Two linear layers with a skip connection, for each point on its own.

    Parameters
    ----------
    width : int
        Number of channels.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv1: nn.Linear = nn.Linear(width, width)
        self.conv2: nn.Linear = nn.Linear(width, width)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Refine features.

        Parameters
        ----------
        features : torch.Tensor
            Shape ``(..., width)``.

        Returns
        -------
        torch.Tensor
            The same shape.
        """
        refined: torch.Tensor = self.conv2(functional.relu(self.conv1(functional.relu(features))))
        return refined + features
