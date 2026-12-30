from dataclasses import dataclass, field

from cowtracker2.graphs.dinov3 import TransformerConfig


@dataclass(frozen=True, kw_only=True)
class PointRefinerConfig:
    """
    Architecture of the track head. The defaults match the released checkpoint.

    Parameters
    ----------
    feature_width : int
        Channels of the feature maps and of the hidden state of a point.
    transformer : TransformerConfig
        Blocks attending across the points of each frame.
    temporal_normalization_epsilon : float
        Epsilon of the layer normalizations of the blocks attending across the frames of each point.
    temporal_interval : int
        Number of blocks across points before each block across frames.
    tapped_blocks : tuple[int, int, int, int]
        Indices of the blocks across points whose tokens are decoded, in ascending order.
    decoder_widths : tuple[int, int, int, int]
        Channels the tokens of each tapped block are projected to.
    decoder_width : int
        Channels of the decoder; its output has half as many.
    position_table_side : int
        Rows and columns of the learned table of point positions.
    position_cell_size : int
        Feature map cells per cell of the grid the table is resized to.
    time_table_length : int
        Number of frames of the time embedding, which is resized to the length of the clip.
    num_iterations : int
        Number of refinements of the tracks.
    """

    feature_width: int = 64
    transformer: TransformerConfig = field(
        default_factory=lambda: TransformerConfig(
            width=384, num_heads=6, depth=12, normalization_epsilon=1e-6, is_layer_scaled=False
        )
    )
    temporal_normalization_epsilon: float = 1e-5
    temporal_interval: int = 2
    tapped_blocks: tuple[int, int, int, int] = (2, 5, 8, 11)
    decoder_widths: tuple[int, int, int, int] = (48, 96, 192, 384)
    decoder_width: int = 64
    position_table_side: int = 8
    position_cell_size: int = 4
    time_table_length: int = 256
    num_iterations: int = 6

    def __post_init__(self) -> None:
        if min(self.feature_width, self.decoder_width, self.position_table_side, *self.decoder_widths) <= 0:
            raise ValueError(f"Every width must be positive, got {self}.")
        if min(self.temporal_interval, self.position_cell_size, self.time_table_length, self.num_iterations) <= 0:
            raise ValueError(f"Every count must be positive, got {self}.")
        if self.transformer.width % 2 != 0 or self.decoder_width % 2 != 0:
            raise ValueError("The widths of the transformer and the decoder must be even.")
        if tuple(sorted(set(self.tapped_blocks))) != self.tapped_blocks or not (
            self.tapped_blocks[0] >= 0 and self.tapped_blocks[-1] < self.transformer.depth
        ):
            raise ValueError(f"tapped_blocks must ascend within [0, {self.transformer.depth}).")

    @property
    def token_width(self) -> int:
        """Width of the input token of a point: template, sampled feature, hidden state and displacement."""
        return 3 * self.feature_width + 2
