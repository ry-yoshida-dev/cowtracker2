from dataclasses import dataclass, field

from cowtracker2.graphs.dinov3 import TransformerConfig


@dataclass(frozen=True, kw_only=True)
class ClipEncoderConfig:
    """
    Architecture of the clip encoder. The defaults match the released checkpoint.

    Parameters
    ----------
    patch_size : int
        Side of a square patch in pixels.
    image_transformer : TransformerConfig
        Blocks of the DINOv3 transformer encoding each frame on its own.
    num_image_registers : int
        Number of register tokens of that transformer.
    video_transformer : TransformerConfig
        Blocks of the transformer over the clip; each index holds one within the frames and one across them.
    num_registers : int
        Number of register tokens per frame of the clip transformer, next to one camera token.
    register_attention_blocks : tuple[int, ...]
        Indices of the blocks across frames in which only the camera and register tokens attend to each other.
    tapped_blocks : tuple[int, ...]
        Indices of the blocks whose tokens the features are made of, in ascending order.
    projection_widths : tuple[int, int, int, int]
        Channels the tokens of each tapped block are projected to.
    """

    patch_size: int = 16
    image_transformer: TransformerConfig = field(
        default_factory=lambda: TransformerConfig(width=1024, num_heads=16, depth=24)
    )
    num_image_registers: int = 4
    video_transformer: TransformerConfig = field(
        default_factory=lambda: TransformerConfig(width=1024, num_heads=16, depth=24, is_query_key_normalized=True)
    )
    num_registers: int = 16
    register_attention_blocks: tuple[int, ...] = (2, 6, 9, 14, 20)
    tapped_blocks: tuple[int, ...] = (4, 11, 17, 23)
    projection_widths: tuple[int, int, int, int] = (256, 512, 1024, 1024)

    def __post_init__(self) -> None:
        if self.image_transformer.width != self.video_transformer.width:
            raise ValueError("Both transformers must have tokens of the same width.")
        if min(self.patch_size, self.num_image_registers, self.num_registers, *self.projection_widths) <= 0:
            raise ValueError(f"Every size and count must be positive, got {self}.")
        depth: int = self.video_transformer.depth
        if any(not 0 <= index < depth for index in (*self.register_attention_blocks, *self.tapped_blocks)):
            raise ValueError(f"Block indices must be in [0, {depth}).")
        if tuple(sorted(set(self.tapped_blocks))) != self.tapped_blocks:
            raise ValueError(f"tapped_blocks must ascend, got {self.tapped_blocks}.")
        if len(self.tapped_blocks) != 4:
            raise ValueError("The feature decoder fuses four tapped blocks.")

    @property
    def num_prefix_tokens(self) -> int:
        """Number of tokens before the patch tokens of a frame: the camera token and the registers."""
        return 1 + self.num_registers
