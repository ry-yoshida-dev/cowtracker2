import torch
from torch import nn

from cowtracker2.graphs.feature_decoding.pyramid_layers import PyramidLayers


class PyramidFusion(nn.Module):
    """
    Dense prediction transformer decoder: fuses the levels of the clip encoder into maps of eight times their size.

    Parameters
    ----------
    level_widths : tuple[int, int, int, int]
        Channels of the levels.
    width : int
        Channels of the fused features.
    """

    def __init__(self, level_widths: tuple[int, int, int, int], width: int) -> None:
        super().__init__()
        self.level_widths: tuple[int, int, int, int] = level_widths
        first, second, _, last = level_widths
        self.resize_layers: nn.ModuleList = nn.ModuleList(
            [
                nn.ConvTranspose2d(first, first, kernel_size=4, stride=4),
                nn.ConvTranspose2d(second, second, kernel_size=2, stride=2),
                nn.Identity(),
                nn.Conv2d(last, last, kernel_size=3, stride=2, padding=1),
            ]
        )
        self.scratch: PyramidLayers = PyramidLayers(level_widths, width)

    def forward(self, clip_features: torch.Tensor) -> torch.Tensor:
        """
        Fuse the levels.

        Parameters
        ----------
        clip_features : torch.Tensor
            Channels of the four levels one after the other, at the resolution of the patches, shape
            ``(batch, sum(level_widths), rows, columns)``, in the type of the weights.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, width, 8 * rows, 8 * columns)``.
        """
        levels: list[torch.Tensor] = [
            resize(level)
            for resize, level in zip(
                self.resize_layers, torch.split_with_sizes(clip_features, self.level_widths, dim=1), strict=True
            )
        ]
        layers: PyramidLayers = self.scratch
        first: torch.Tensor = layers.layer1_rn(levels[0])
        second: torch.Tensor = layers.layer2_rn(levels[1])
        third: torch.Tensor = layers.layer3_rn(levels[2])
        fused: torch.Tensor = layers.refinenet4(layers.layer4_rn(levels[3]), None, self._size_of(third))
        fused = layers.refinenet3(fused, third, self._size_of(second))
        fused = layers.refinenet2(fused, second, self._size_of(first))
        height, width = self._size_of(first)
        fused = layers.refinenet1(fused, first, (2 * height, 2 * width))
        output: torch.Tensor = layers.output_conv1(fused)
        return output

    @staticmethod
    def _size_of(maps: torch.Tensor) -> tuple[int, int]:
        return maps.shape[2], maps.shape[3]
