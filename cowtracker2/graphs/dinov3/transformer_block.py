import torch
from torch import nn

from cowtracker2.graphs.dinov3.feed_forward import FeedForward
from cowtracker2.graphs.dinov3.layer_scale import LayerScale
from cowtracker2.graphs.dinov3.rotation import Rotation
from cowtracker2.graphs.dinov3.self_attention import SelfAttention
from cowtracker2.graphs.dinov3.transformer_config import TransformerConfig
from cowtracker2.graphs.float32_layer_norm import Float32LayerNorm


class TransformerBlock(nn.Module):
    """
    Pre-normalized self-attention and feed-forward network, the block of every transformer of the network.

    Parameters
    ----------
    config : TransformerConfig
        Architecture.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.norm1: Float32LayerNorm = Float32LayerNorm(config.width, eps=config.normalization_epsilon)
        self.attn: SelfAttention = SelfAttention(config)
        self.ls1: nn.Module = LayerScale(config.width) if config.is_layer_scaled else nn.Identity()
        self.norm2: Float32LayerNorm = Float32LayerNorm(config.width, eps=config.normalization_epsilon)
        self.mlp: FeedForward = FeedForward(config.width)
        self.ls2: nn.Module = LayerScale(config.width) if config.is_layer_scaled else nn.Identity()

    def forward(self, tokens: torch.Tensor, rotation: Rotation | None = None) -> torch.Tensor:
        """
        Update all tokens.

        Parameters
        ----------
        tokens : torch.Tensor
            Shape ``(batch, tokens, width)``.
        rotation : Rotation | None
            Position embedding of the last tokens; None gives them no position.

        Returns
        -------
        torch.Tensor
            The same shape and type.
        """
        tokens = tokens + self.ls1(self.attn(self.norm1(tokens), rotation))
        updated: torch.Tensor = tokens + self.ls2(self.mlp(self.norm2(tokens)))
        return updated
