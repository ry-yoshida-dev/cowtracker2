from typing import ClassVar

import torch
from torch import nn

from cowtracker2.graphs.clip_encoding import TokenProjection, VideoTransformer
from cowtracker2.graphs.config import CowTracker2Config


class CowTracker2ClipEncoder(nn.Module):
    """
    Encodes all frames of a clip together, its first frame being the query frame.

    Input (:attr:`input_names`):

    - ``frames``: ``(S, 3, H, W)`` ``float32`` RGB in ``[0, 1]``, ``(H, W) == config.input_size``, at least 2 frames.
      The mean and standard deviation of the backbone are applied inside.

    Output (:attr:`output_names`), in the type of the weights:

    - ``clip_features``: ``(S, sum(projection_widths), H / 16, W / 16)``, the tokens of the four tapped blocks,
      projected as upstream's track head does first. The tokens themselves are six times as large.

    Parameters
    ----------
    config : CowTracker2Config
        Architecture.
    """

    input_names: ClassVar[tuple[str, ...]] = ("frames",)
    output_names: ClassVar[tuple[str, ...]] = ("clip_features",)
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {"frames": {0: "num_frames"}}
    checkpoint_prefixes: ClassVar[dict[str, str]] = {
        "transformer.": "aggregator.",
        "projection.": "tracking_head.feature_extractor.",
    }

    def __init__(self, config: CowTracker2Config) -> None:
        super().__init__()
        self.config: CowTracker2Config = config
        self.transformer: VideoTransformer = VideoTransformer(config.clip_encoder)
        self.projection: TokenProjection = TokenProjection(config.clip_encoder)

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
        device: torch.device = self.transformer.camera_token.device
        return {"frames": torch.rand(num_frames, 3, *self.config.input_size, device=device)}

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Encode a clip.

        Parameters
        ----------
        frames : torch.Tensor
            Shape ``(S, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            ``clip_features``.
        """
        if tuple(frames.shape[1:]) != (3, *self.config.input_size):
            raise ValueError(f"frames must have shape (S, 3, {self.config.input_size}), got {tuple(frames.shape)}.")
        # Each block's tokens are projected at once and dropped, as they are the largest tensors of the network.
        return torch.cat(
            [
                self.projection(tokens, level, self.config.patch_grid)
                for level, tokens in enumerate(self.transformer(frames))
            ],
            dim=1,
        )
