import torch
from torch import nn

from cowtracker2.graphs.dinov3 import TransformerBlock, TransformerConfig


class TemporalBlock(nn.Module):
    """
    Transformer block across the frames of each point.

    Parameters
    ----------
    config : TransformerConfig
        Architecture.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.self_attn_block: TransformerBlock = TransformerBlock(config)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Update all tokens.

        Parameters
        ----------
        tokens : torch.Tensor
            Shape ``(S, N, width)``.

        Returns
        -------
        torch.Tensor
            The same shape.
        """
        updated: torch.Tensor = self.self_attn_block(tokens.transpose(0, 1))
        return updated.transpose(0, 1)
