import torch
from torch import nn
from torch.nn import functional


class FeedForward(nn.Module):
    """
    Two linear layers with a GELU between them, four times as wide inside.

    Parameters
    ----------
    width : int
        Token width.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1: nn.Linear = nn.Linear(width, 4 * width)
        self.fc2: nn.Linear = nn.Linear(4 * width, width)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Transform each token on its own.

        Parameters
        ----------
        tokens : torch.Tensor
            Shape ``(..., width)``.

        Returns
        -------
        torch.Tensor
            The same shape, in the type of the weights.
        """
        transformed: torch.Tensor = self.fc2(functional.gelu(self.fc1(tokens.to(self.fc1.weight.dtype))))
        return transformed
