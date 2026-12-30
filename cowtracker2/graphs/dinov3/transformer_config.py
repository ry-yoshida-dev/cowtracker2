from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class TransformerConfig:
    """
    Architecture of a stack of :class:`TransformerBlock`.

    Parameters
    ----------
    width : int
        Token width.
    num_heads : int
        Number of attention heads.
    depth : int
        Number of blocks.
    normalization_epsilon : float
        Epsilon of the layer normalizations before attention and feed-forward network.
    is_query_key_normalized : bool
        Whether queries and keys are normalized before attention.
    is_layer_scaled : bool
        Whether each residual branch has a learned scale per channel.
    """

    width: int
    num_heads: int
    depth: int
    normalization_epsilon: float = 1e-5
    is_query_key_normalized: bool = False
    is_layer_scaled: bool = True

    def __post_init__(self) -> None:
        if min(self.width, self.num_heads, self.depth) <= 0:
            raise ValueError(f"width, num_heads and depth must be positive, got {self}.")
        if self.width % self.num_heads != 0:
            raise ValueError(f"width ({self.width}) must be a multiple of num_heads ({self.num_heads}).")

    @property
    def head_width(self) -> int:
        """Width of an attention head."""
        return self.width // self.num_heads
