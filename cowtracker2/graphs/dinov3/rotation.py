from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class Rotation:
    """
    Rotary position embedding of the patches of a grid.

    Parameters
    ----------
    sine : torch.Tensor
        Sines of the angles, shape ``(patches, head_width)``.
    cosine : torch.Tensor
        Cosines of the angles, same shape.
    """

    sine: torch.Tensor
    cosine: torch.Tensor

    def rotate(self, heads: torch.Tensor) -> torch.Tensor:
        """
        Rotate queries or keys by their patch positions, leaving the tokens before the patches as they are.

        Parameters
        ----------
        heads : torch.Tensor
            Other tokens, then patch tokens, shape ``(batch, heads, tokens, head_width)``.

        Returns
        -------
        torch.Tensor
            The same shape, in the type of the angles.
        """
        num_patches: int = self.sine.shape[0]
        values: torch.Tensor = heads.to(self.sine.dtype)
        patches: torch.Tensor = values[:, :, -num_patches:]
        first, second = patches.chunk(2, dim=-1)
        rotated: torch.Tensor = patches * self.cosine + torch.cat([-second, first], dim=-1) * self.sine
        return torch.cat([values[:, :, :-num_patches], rotated], dim=2)
