import torch
from torch import nn
from torch.nn import functional


class ResidualUnit(nn.Module):
    """
    Two convolutions with a skip connection.

    Upstream rectifies its input in place before adding it back, so the skip connection carries the rectified input.

    Parameters
    ----------
    width : int
        Number of channels.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv1: nn.Conv2d = nn.Conv2d(width, width, kernel_size=3, padding=1)
        self.conv2: nn.Conv2d = nn.Conv2d(width, width, kernel_size=3, padding=1)

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        """
        Refine feature maps.

        Parameters
        ----------
        maps : torch.Tensor
            Shape ``(batch, channels, height, width)``, in the type of the weights.

        Returns
        -------
        torch.Tensor
            The same shape.
        """
        rectified: torch.Tensor = functional.relu(maps)
        refined: torch.Tensor = self.conv2(functional.relu(self.conv1(rectified)))
        return refined + rectified
