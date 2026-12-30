import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """
    One token per square patch of an image.

    Parameters
    ----------
    width : int
        Token width.
    patch_size : int
        Side of a patch in pixels.
    """

    def __init__(self, width: int, patch_size: int) -> None:
        super().__init__()
        self.proj: nn.Conv2d = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Embed images.

        Parameters
        ----------
        images : torch.Tensor
            Shape ``(batch, 3, height, width)``.

        Returns
        -------
        torch.Tensor
            Row-major tokens, shape ``(batch, patches, width)``, in the type of the weights.
        """
        embedded: torch.Tensor = self.proj(images.to(self.proj.weight.dtype))
        return embedded.flatten(2).transpose(1, 2)
