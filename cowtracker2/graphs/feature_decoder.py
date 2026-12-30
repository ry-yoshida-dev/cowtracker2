from typing import ClassVar

import torch
from torch import nn

from cowtracker2.graphs.config import CowTracker2Config
from cowtracker2.graphs.feature_decoding import PyramidFusion, SideNetwork


class CowTracker2FeatureDecoder(nn.Module):
    """
    Turns clip features into feature maps of half the frame size, each frame on its own.

    The frames of a clip can therefore be decoded in batches, which bounds the memory.

    Inputs (:attr:`input_names`):

    - ``clip_features``: ``(S, sum(projection_widths), H / 16, W / 16)`` from :class:`CowTracker2ClipEncoder`.
    - ``frames``: ``(S, 3, H, W)`` ``float32`` RGB in ``[0, 1]``, the frames of these features.

    Output (:attr:`output_names`), in the type of the weights:

    - ``feature_maps``: ``(S, feature_width, H / 2, W / 2)``.

    Parameters
    ----------
    config : CowTracker2Config
        Architecture.
    """

    input_names: ClassVar[tuple[str, ...]] = ("clip_features", "frames")
    output_names: ClassVar[tuple[str, ...]] = ("feature_maps",)
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {
        "clip_features": {0: "num_frames"},
        "frames": {0: "num_frames"},
    }
    checkpoint_prefixes: ClassVar[dict[str, str]] = {
        "pyramid_fusion.": "tracking_head.feature_extractor.",
        "side_network.": "tracking_head.fnet.",
        "output_projection.": "tracking_head.fmap_conv.",
    }

    def __init__(self, config: CowTracker2Config) -> None:
        super().__init__()
        self.config: CowTracker2Config = config
        decoder = config.feature_decoder
        self.pyramid_fusion: PyramidFusion = PyramidFusion(config.clip_encoder.projection_widths, decoder.fusion_width)
        self.side_network: SideNetwork = SideNetwork(decoder.side_stage_widths, decoder.side_width)
        self.output_projection: nn.Conv2d = nn.Conv2d(
            decoder.fusion_width + decoder.side_width, config.point_refiner.feature_width, kernel_size=1
        )

    def example_inputs(self, num_frames: int = 3) -> dict[str, torch.Tensor]:
        """
        Build example inputs for export, keyed by :attr:`input_names`.

        Parameters
        ----------
        num_frames : int
            Number of frames.

        Returns
        -------
        dict[str, torch.Tensor]
            Inputs on the module's device.
        """
        device: torch.device = self.output_projection.weight.device
        return {
            "clip_features": torch.randn(
                num_frames, sum(self.config.clip_encoder.projection_widths), *self.config.patch_grid, device=device
            ),
            "frames": torch.rand(num_frames, 3, *self.config.input_size, device=device),
        }

    def forward(self, clip_features: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """
        Decode frames.

        Parameters
        ----------
        clip_features : torch.Tensor
            Clip features of the frames.
        frames : torch.Tensor
            The frames.

        Returns
        -------
        torch.Tensor
            ``feature_maps``.
        """
        fused: torch.Tensor = self.pyramid_fusion(clip_features.to(self.output_projection.weight.dtype))
        maps: torch.Tensor = self.output_projection(torch.cat([fused, self.side_network(frames)], dim=1))
        return maps
