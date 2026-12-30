import math

import torch
from torch import nn

from cowtracker2.graphs.dinov3.rotation import Rotation


class RotaryEmbedding(nn.Module):
    """
    Periods of a two-dimensional rotary position embedding, stored in the checkpoint.

    Parameters
    ----------
    head_width : int
        Width of an attention head; a multiple of 4.
    base : float
        Base of the periods, the value a checkpoint overwrites.
    """

    periods: torch.Tensor

    def __init__(self, head_width: int, base: float = 100.0) -> None:
        super().__init__()
        if head_width <= 0 or head_width % 4 != 0:
            raise ValueError(f"head_width must be a positive multiple of 4, got {head_width}.")
        exponents: torch.Tensor = 2 * torch.arange(head_width // 4, dtype=torch.float32) / (head_width // 2)
        self.register_buffer("periods", base**exponents)

    def forward(self, grid_size: tuple[int, int]) -> Rotation:
        """
        Give the rotation of each patch, whose coordinates are relative to the longer side of the grid.

        Parameters
        ----------
        grid_size : tuple[int, int]
            ``(rows, columns)`` of patches.

        Returns
        -------
        Rotation
            Angles of the patches, row-major.
        """
        rows, columns = grid_size
        longer: int = max(grid_size)
        device: torch.device = self.periods.device
        centers: torch.Tensor = torch.stack(
            torch.meshgrid(
                torch.arange(0.5, rows, dtype=torch.float32, device=device) / longer,
                torch.arange(0.5, columns, dtype=torch.float32, device=device) / longer,
                indexing="ij",
            ),
            dim=-1,
        ).flatten(0, 1)
        angles: torch.Tensor = 2 * math.pi * (2.0 * centers - 1.0)[:, :, None] / self.periods
        angles = angles.flatten(1).tile(2)
        return Rotation(sine=angles.sin(), cosine=angles.cos())
