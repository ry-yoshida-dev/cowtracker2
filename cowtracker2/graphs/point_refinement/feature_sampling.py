import torch
from torch.nn import functional


def sample_features(maps: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """
    Read feature maps between their cells, bilinearly; outside of a map there are zeros.

    Parameters
    ----------
    maps : torch.Tensor
        Shape ``(S, C, h, w)``, ``float32``, as the exact position matters.
    points : torch.Tensor
        ``[x, y]`` in cells of each map, whole numbers being the centers of cells, shape ``(S, N, 2)``, ``float32``.

    Returns
    -------
    torch.Tensor
        Shape ``(S, N, C)``, ``float32``.
    """
    height, width = maps.shape[2], maps.shape[3]
    grid: torch.Tensor = torch.stack(
        [2.0 * points[..., 0] / max(width - 1, 1) - 1.0, 2.0 * points[..., 1] / max(height - 1, 1) - 1.0], dim=-1
    )
    sampled: torch.Tensor = functional.grid_sample(maps, grid[:, :, None], mode="bilinear", align_corners=True)
    return sampled[..., 0].transpose(1, 2)
