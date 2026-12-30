from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class FeatureDecoderConfig:
    """
    Architecture of the feature decoder. The defaults match the released checkpoint.

    Parameters
    ----------
    fusion_width : int
        Channels of the fused features of the clip encoder.
    side_stage_widths : tuple[int, int, int, int]
        Channels of the side network at strides 2, 4, 8 and 16.
    side_width : int
        Channels of the output of the side network.
    """

    fusion_width: int = 128
    side_stage_widths: tuple[int, int, int, int] = (64, 128, 256, 512)
    side_width: int = 128

    def __post_init__(self) -> None:
        if min(self.fusion_width, self.side_width, *self.side_stage_widths) <= 0:
            raise ValueError(f"Every width must be positive, got {self}.")
