import torch
from torch import nn
from torch.nn import functional

from cowtracker2.graphs.dinov3.rotation import Rotation
from cowtracker2.graphs.dinov3.transformer_config import TransformerConfig
from cowtracker2.graphs.float32_layer_norm import Float32LayerNorm


class SelfAttention(nn.Module):
    """
    Multi-head self-attention, optionally with normalized queries and keys and rotary position embeddings.

    Upstream masks the bias of the keys; here the bias in the checkpoint is masked when it is loaded.

    Parameters
    ----------
    config : TransformerConfig
        Architecture.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.num_heads: int = config.num_heads
        self.qkv: nn.Linear = nn.Linear(config.width, 3 * config.width)
        self.q_norm: nn.Module = nn.Identity()
        self.k_norm: nn.Module = nn.Identity()
        if config.is_query_key_normalized:
            self.q_norm = Float32LayerNorm(config.head_width)
            self.k_norm = Float32LayerNorm(config.head_width)
        self.proj: nn.Linear = nn.Linear(config.width, config.width)

    def forward(self, tokens: torch.Tensor, rotation: Rotation | None = None) -> torch.Tensor:
        """
        Attend between all tokens of each sequence.

        Parameters
        ----------
        tokens : torch.Tensor
            Shape ``(batch, tokens, width)``.
        rotation : Rotation | None
            Position embedding of the last tokens; None gives them no position.

        Returns
        -------
        torch.Tensor
            The same shape, in the type of the weights.
        """
        projected: torch.Tensor = self.qkv(tokens.to(self.qkv.weight.dtype))
        query, key, value = torch.unflatten(projected, -1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4).unbind(0)
        query, key = self.q_norm(query), self.k_norm(key)
        if rotation is not None:
            query, key = rotation.rotate(query), rotation.rotate(key)
        attended: torch.Tensor = functional.scaled_dot_product_attention(
            query.to(value.dtype), key.to(value.dtype), value
        )
        mixed: torch.Tensor = self.proj(attended.transpose(1, 2).flatten(2))
        return mixed
