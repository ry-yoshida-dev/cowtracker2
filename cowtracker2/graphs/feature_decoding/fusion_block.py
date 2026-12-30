import torch
from torch import nn
from torch.nn import functional

from cowtracker2.graphs.feature_decoding.residual_unit import ResidualUnit


class FusionBlock(nn.Module):
    """
    Merges features with those of the next finer level and enlarges them.

    Parameters
    ----------
    width : int
        Number of channels.
    is_merging : bool
        Whether there are finer features to merge; the coarsest level has none before it.
    """

    def __init__(self, width: int, is_merging: bool = True) -> None:
        super().__init__()
        self.out_conv: nn.Conv2d = nn.Conv2d(width, width, kernel_size=1)
        self.resConfUnit1: ResidualUnit | None = ResidualUnit(width) if is_merging else None
        self.resConfUnit2: ResidualUnit = ResidualUnit(width)

    def forward(self, maps: torch.Tensor, level: torch.Tensor | None, size: tuple[int, int]) -> torch.Tensor:
        """
        Merge and enlarge.

        Parameters
        ----------
        maps : torch.Tensor
            Features fused so far, shape ``(batch, channels, height, width)``.
        level : torch.Tensor | None
            Features of this level, same shape; None for a block that merges none.
        size : tuple[int, int]
            ``(height, width)`` to enlarge to.

        Returns
        -------
        torch.Tensor
            Features of that size.
        """
        if self.resConfUnit1 is not None and level is not None:
            maps = maps + self.resConfUnit1(level)
        enlarged: torch.Tensor = functional.interpolate(
            self.resConfUnit2(maps), size=size, mode="bilinear", align_corners=True
        )
        fused: torch.Tensor = self.out_conv(enlarged)
        return fused
