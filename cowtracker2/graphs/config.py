from dataclasses import dataclass, field
from typing import ClassVar

from cowtracker2.graphs.clip_encoding import ClipEncoderConfig
from cowtracker2.graphs.feature_decoding import FeatureDecoderConfig
from cowtracker2.graphs.point_refinement import PointRefinerConfig


@dataclass(frozen=True, kw_only=True)
class CowTracker2Config:
    """
    Architecture of a CoWTracker2 network. The defaults match the released checkpoint.

    Parameters
    ----------
    input_size : tuple[int, int]
        ``(height, width)`` frames are resized to; a multiple of twice the patch size.
    clip_encoder : ClipEncoderConfig
        Architecture of the clip encoder.
    feature_decoder : FeatureDecoderConfig
        Architecture of the feature decoder.
    point_refiner : PointRefinerConfig
        Architecture of the track head.
    """

    FEATURE_STRIDE: ClassVar[int] = 2

    input_size: tuple[int, int] = (384, 640)
    clip_encoder: ClipEncoderConfig = field(default_factory=ClipEncoderConfig)
    feature_decoder: FeatureDecoderConfig = field(default_factory=FeatureDecoderConfig)
    point_refiner: PointRefinerConfig = field(default_factory=PointRefinerConfig)

    def __post_init__(self) -> None:
        if self.clip_encoder.patch_size != 8 * self.FEATURE_STRIDE:
            raise ValueError(f"patch_size must be {8 * self.FEATURE_STRIDE}, as the decoder enlarges patches 8 times.")
        multiple: int = 2 * self.clip_encoder.patch_size
        if any(side <= 0 or side % multiple != 0 for side in self.input_size):
            raise ValueError(f"input_size {self.input_size} must be a positive multiple of {multiple}.")

    @property
    def patch_grid(self) -> tuple[int, int]:
        """``(rows, columns)`` of patches of a frame."""
        patch_size: int = self.clip_encoder.patch_size
        return self.input_size[0] // patch_size, self.input_size[1] // patch_size

    @property
    def feature_map_shape(self) -> tuple[int, int, int]:
        """Shape ``(channels, height, width)`` of the feature map of a frame."""
        height, width = self.input_size
        return self.point_refiner.feature_width, height // self.FEATURE_STRIDE, width // self.FEATURE_STRIDE
