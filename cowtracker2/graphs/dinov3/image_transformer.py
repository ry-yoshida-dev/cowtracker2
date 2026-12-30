import torch
from torch import nn

from cowtracker2.graphs.dinov3.patch_embedding import PatchEmbedding
from cowtracker2.graphs.dinov3.rotary_embedding import RotaryEmbedding
from cowtracker2.graphs.dinov3.rotation import Rotation
from cowtracker2.graphs.dinov3.transformer_block import TransformerBlock
from cowtracker2.graphs.dinov3.transformer_config import TransformerConfig
from cowtracker2.graphs.float32_layer_norm import Float32LayerNorm


class ImageTransformer(nn.Module):
    """
    DINOv3 vision transformer, which encodes each image on its own.

    The mask token of the checkpoint, which only training uses, is left out.

    Parameters
    ----------
    config : TransformerConfig
        Architecture of the blocks.
    patch_size : int
        Side of a square patch in pixels.
    num_registers : int
        Number of register tokens.
    """

    def __init__(self, config: TransformerConfig, patch_size: int, num_registers: int) -> None:
        super().__init__()
        self.patch_size: int = patch_size
        self.patch_embed: PatchEmbedding = PatchEmbedding(config.width, patch_size)
        self.cls_token: nn.Parameter = nn.Parameter(torch.zeros(1, 1, config.width))
        self.storage_tokens: nn.Parameter = nn.Parameter(torch.zeros(1, num_registers, config.width))
        self.rope_embed: RotaryEmbedding = RotaryEmbedding(config.head_width)
        self.blocks: nn.ModuleList = nn.ModuleList([TransformerBlock(config) for _ in range(config.depth)])
        self.norm: Float32LayerNorm = Float32LayerNorm(config.width)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode images.

        Parameters
        ----------
        images : torch.Tensor
            Normalized images, shape ``(batch, 3, height, width)``.

        Returns
        -------
        torch.Tensor
            Row-major patch tokens, shape ``(batch, patches, width)``, ``float32``.
        """
        batch_size: int = images.shape[0]
        rotation: Rotation = self.rope_embed((images.shape[2] // self.patch_size, images.shape[3] // self.patch_size))
        tokens: torch.Tensor = torch.cat(
            [
                self.cls_token.expand(batch_size, -1, -1),
                self.storage_tokens.expand(batch_size, -1, -1),
                self.patch_embed(images).float(),
            ],
            dim=1,
        )
        for block in self.blocks:
            tokens = block(tokens, rotation)
        patches: torch.Tensor = self.norm(tokens)[:, 1 + self.storage_tokens.shape[1] :]
        return patches
