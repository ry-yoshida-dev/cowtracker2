from collections.abc import Iterator
from typing import ClassVar

import torch
from torch import nn

from cowtracker2.graphs.clip_encoding.config import ClipEncoderConfig
from cowtracker2.graphs.dinov3 import ImageTransformer, RotaryEmbedding, Rotation, TransformerBlock


class VideoTransformer(nn.Module):
    """
    Transformer alternating attention within each frame of a clip and across all its frames (VGGT-Omega).

    The first frame has a camera token and registers of its own, so it is the reference of the clip.

    Parameters
    ----------
    config : ClipEncoderConfig
        Architecture.
    """

    MEAN: ClassVar[tuple[float, float, float]] = (0.485, 0.456, 0.406)
    STANDARD_DEVIATION: ClassVar[tuple[float, float, float]] = (0.229, 0.224, 0.225)

    def __init__(self, config: ClipEncoderConfig) -> None:
        super().__init__()
        self.config: ClipEncoderConfig = config
        width: int = config.video_transformer.width
        self.patch_embed: ImageTransformer = ImageTransformer(
            config.image_transformer, config.patch_size, config.num_image_registers
        )
        self.rope_embed: RotaryEmbedding = RotaryEmbedding(config.video_transformer.head_width)
        depth: int = config.video_transformer.depth
        self.frame_blocks: nn.ModuleList = nn.ModuleList(
            [TransformerBlock(config.video_transformer) for _ in range(depth)]
        )
        self.inter_frame_blocks: nn.ModuleList = nn.ModuleList(
            [TransformerBlock(config.video_transformer) for _ in range(depth)]
        )
        # Tokens of the first frame, then those of every other frame.
        self.camera_token: nn.Parameter = nn.Parameter(torch.zeros(1, 2, 1, width))
        self.register_token: nn.Parameter = nn.Parameter(torch.zeros(1, 2, config.num_registers, width))

    def forward(self, frames: torch.Tensor) -> Iterator[torch.Tensor]:
        """
        Encode a clip, giving the tokens of each tapped block as soon as they are known.

        Parameters
        ----------
        frames : torch.Tensor
            RGB values in ``[0, 1]``, shape ``(S, 3, H, W)`` with at least 2 frames.

        Yields
        ------
        torch.Tensor
            Row-major patch tokens after the block within frames and the one across them, side by side, shape
            ``(S, patches, 2 * width)``, ``float32``.
        """
        num_frames: int = frames.shape[0]
        mean: torch.Tensor = torch.tensor(self.MEAN, dtype=torch.float32, device=frames.device).view(3, 1, 1)
        deviation: torch.Tensor = torch.tensor(self.STANDARD_DEVIATION, dtype=torch.float32, device=frames.device).view(
            3, 1, 1
        )
        tokens: torch.Tensor = torch.cat(
            [
                self._per_frame(self.camera_token, num_frames),
                self._per_frame(self.register_token, num_frames),
                self.patch_embed((frames.float() - mean) / deviation),
            ],
            dim=1,
        )
        rotation: Rotation = self.rope_embed(
            (frames.shape[2] // self.config.patch_size, frames.shape[3] // self.config.patch_size)
        )
        num_prefix_tokens: int = self.config.num_prefix_tokens
        for index in range(self.config.video_transformer.depth):
            tokens = self.frame_blocks[index](tokens, rotation)
            frame_tokens: torch.Tensor = tokens
            if index in self.config.register_attention_blocks:
                prefix: torch.Tensor = self._across_frames(index, tokens[:, :num_prefix_tokens])
                tokens = torch.cat([prefix, tokens[:, num_prefix_tokens:]], dim=1)
            else:
                tokens = self._across_frames(index, tokens)
            if index in self.config.tapped_blocks:
                yield torch.cat([frame_tokens[:, num_prefix_tokens:], tokens[:, num_prefix_tokens:]], dim=-1)

    def _across_frames(self, index: int, tokens: torch.Tensor) -> torch.Tensor:
        num_tokens: int = tokens.shape[1]
        updated: torch.Tensor = self.inter_frame_blocks[index](tokens.flatten(0, 1)[None])
        return torch.unflatten(updated[0], 0, (-1, num_tokens))

    @staticmethod
    def _per_frame(token: torch.Tensor, num_frames: int) -> torch.Tensor:
        return torch.cat([token[0, :1], token[0, 1:].expand(num_frames - 1, -1, -1)])
