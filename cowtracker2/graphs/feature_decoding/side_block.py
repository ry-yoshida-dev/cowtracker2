import torch
from torch import nn


class SideBlock(nn.Module):
    """
    Residual block of the side network.

    Parameters
    ----------
    input_width : int
        Channels of the input.
    output_width : int
        Channels of the output.
    kernel_size : int
        Side of the first kernel.
    stride : int
        Stride of the first convolution.
    """

    def __init__(self, input_width: int, output_width: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.conv: nn.Sequential = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(input_width, output_width, kernel_size, stride=stride, padding=kernel_size // 2),
            nn.GELU(),
            nn.Conv2d(output_width, output_width, kernel_size=3, padding=1),
        )
        self.skip_conv: nn.Module = nn.Identity()
        if input_width != output_width or stride != 1:
            self.skip_conv = nn.Conv2d(input_width, output_width, kernel_size=1, stride=stride)

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        """
        Transform feature maps.

        Parameters
        ----------
        maps : torch.Tensor
            Shape ``(batch, input_width, height, width)``, of any floating-point type.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, output_width, height / stride, width / stride)``, in the type of the weights.
        """
        dtype: torch.dtype = next(self.conv.parameters()).dtype
        # Frames come in float32: like upstream, activate them before rounding them to the type of the weights.
        transformed: torch.Tensor = self.conv[1:](self.conv[0](maps).to(dtype))
        skipped: torch.Tensor = self.skip_conv(maps.to(dtype))
        return transformed + skipped
