import torch
from torch import nn

from cowtracker2.graphs.point_refinement.point_residual_unit import PointResidualUnit


class PointFusionBlock(nn.Module):
    """
    Merges the features of a point with those of the next shallower level.

    Parameters
    ----------
    width : int
        Number of channels.
    is_merging : bool
        Whether there are shallower features to merge; the deepest level has none before it.
    """

    def __init__(self, width: int, is_merging: bool = True) -> None:
        super().__init__()
        self.out_conv: nn.Linear = nn.Linear(width, width)
        self.resConfUnit1: PointResidualUnit | None = PointResidualUnit(width) if is_merging else None
        self.resConfUnit2: PointResidualUnit = PointResidualUnit(width)

    def forward(self, features: torch.Tensor, level: torch.Tensor | None = None) -> torch.Tensor:
        """
        Merge features.

        Parameters
        ----------
        features : torch.Tensor
            Features fused so far, shape ``(..., width)``.
        level : torch.Tensor | None
            Features of this level, same shape; None for a block that merges none.

        Returns
        -------
        torch.Tensor
            The same shape.
        """
        if self.resConfUnit1 is not None and level is not None:
            features = features + self.resConfUnit1(level)
        fused: torch.Tensor = self.out_conv(self.resConfUnit2(features))
        return fused
