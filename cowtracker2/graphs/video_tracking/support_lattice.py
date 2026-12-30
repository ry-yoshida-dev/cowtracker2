from dataclasses import dataclass

import torch


@dataclass(frozen=True, kw_only=True)
class SupportLattice:
    """
    Points tracked along with the queried ones, which give them the context of their surroundings.

    They are the nodes, inside the frame and near any queried point, of one square lattice centered on the frame.

    Parameters
    ----------
    radius : float
        Largest horizontal and vertical distance of a node to a queried point, in pixels of the input size.
    spacing : float
        Distance between neighboring nodes in these pixels.
    """

    radius: float = 28.0
    spacing: float = 4.5

    def __post_init__(self) -> None:
        if self.radius < 0 or self.spacing <= 0:
            raise ValueError(f"radius must not be negative and spacing must be positive, got {self}.")

    def nodes(self, query_points: torch.Tensor, input_size: tuple[int, int]) -> torch.Tensor:
        """
        Find the nodes near points.

        Parameters
        ----------
        query_points : torch.Tensor
            ``[x, y]`` in pixels of the input size, shape ``(N, 2)``, ``float32``.
        input_size : tuple[int, int]
            ``(height, width)`` of the frame.

        Returns
        -------
        torch.Tensor
            Each node once, sorted by ``x``, then ``y``, shape ``(M, 2)``.
        """
        height, width = input_size
        xs, ys = self._axis(width, query_points.device), self._axis(height, query_points.device)
        # The tolerance keeps nodes at exactly the radius.
        is_near_x: torch.Tensor = (xs[None] - query_points[:, :1]).abs() <= self.radius + 1e-4
        is_near_y: torch.Tensor = (ys[None] - query_points[:, 1:]).abs() <= self.radius + 1e-4
        is_near: torch.Tensor = (is_near_x[:, :, None] & is_near_y[:, None, :]).any(0)
        columns, rows = is_near.nonzero(as_tuple=True)
        nodes: torch.Tensor = torch.stack([xs[columns], ys[rows]], dim=-1)
        # Upstream rounds the nodes to thousandths of a pixel.
        return torch.round(nodes * 1000) / 1000

    def _axis(self, length: int, device: torch.device) -> torch.Tensor:
        center: float = (length - 1) / 2
        count: int = int(center // self.spacing)
        positions: torch.Tensor = center + self.spacing * torch.arange(
            -count, count + 1, dtype=torch.float32, device=device
        )
        return positions[(positions >= 0) & (positions <= length - 1)]
