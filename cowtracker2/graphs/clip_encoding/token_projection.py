import torch
from torch import nn

from cowtracker2.graphs.clip_encoding.config import ClipEncoderConfig
from cowtracker2.graphs.float32_layer_norm import Float32LayerNorm


class TokenProjection(nn.Module):
    """
    Projection of the tokens of each tapped block to a feature map at the resolution of the patches.

    Parameters
    ----------
    config : ClipEncoderConfig
        Architecture.
    """

    def __init__(self, config: ClipEncoderConfig) -> None:
        super().__init__()
        token_width: int = 2 * config.video_transformer.width
        self.norm: Float32LayerNorm = Float32LayerNorm(token_width)
        self.projects: nn.ModuleList = nn.ModuleList(
            [nn.Conv2d(token_width, width, kernel_size=1) for width in config.projection_widths]
        )

    def forward(self, tokens: torch.Tensor, level: int, grid_size: tuple[int, int]) -> torch.Tensor:
        """
        Project the tokens of one tapped block.

        Parameters
        ----------
        tokens : torch.Tensor
            Row-major patch tokens, shape ``(S, patches, token_width)``.
        level : int
            Index of the block among the tapped ones.
        grid_size : tuple[int, int]
            ``(rows, columns)`` of patches.

        Returns
        -------
        torch.Tensor
            Shape ``(S, projection width of the level, rows, columns)``, in the type of the weights.
        """
        convolution: nn.Module = self.projects[level]
        maps: torch.Tensor = torch.unflatten(self.norm(tokens).transpose(1, 2), 2, grid_size)
        projected: torch.Tensor = convolution(maps.to(next(convolution.parameters()).dtype))
        return projected
