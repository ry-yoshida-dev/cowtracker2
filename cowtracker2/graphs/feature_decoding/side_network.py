import torch
from torch import nn

from cowtracker2.graphs.feature_decoding.side_block import SideBlock


class SideNetwork(nn.Module):
    """
    Small convolutional network on the frames themselves, which keeps the detail patches lose (from WAFT).

    Parameters
    ----------
    stage_widths : tuple[int, int, int, int]
        Channels at strides 2, 4, 8 and 16.
    output_width : int
        Channels of the output.
    """

    def __init__(self, stage_widths: tuple[int, int, int, int], output_width: int) -> None:
        super().__init__()
        first, second, third, fourth = stage_widths
        self.ds1: SideBlock = SideBlock(3, first, kernel_size=7, stride=2)
        self.conv1: SideBlock = SideBlock(first, first)
        self.conv2: SideBlock = SideBlock(first, second, stride=2)
        self.conv3: SideBlock = SideBlock(second, third, stride=2)
        self.conv4: SideBlock = SideBlock(third, fourth, stride=2)
        self.up_4: nn.ConvTranspose2d = nn.ConvTranspose2d(fourth, third, kernel_size=2, stride=2)
        self.proj_3: SideBlock = SideBlock(third, third)
        self.up_3: nn.ConvTranspose2d = nn.ConvTranspose2d(third, second, kernel_size=2, stride=2)
        self.proj_2: SideBlock = SideBlock(second, second)
        self.up_2: nn.ConvTranspose2d = nn.ConvTranspose2d(second, first, kernel_size=2, stride=2)
        self.proj_1: SideBlock = SideBlock(first, output_width)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Encode frames.

        Parameters
        ----------
        frames : torch.Tensor
            RGB values in ``[0, 1]``, shape ``(batch, 3, height, width)``.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, output_width, height / 2, width / 2)``, in the type of the weights.
        """
        first: torch.Tensor = self.conv1(self.ds1(frames))
        second: torch.Tensor = self.conv2(first)
        third: torch.Tensor = self.conv3(second)
        third = self.proj_3(third + self.up_4(self.conv4(third)))
        second = self.proj_2(second + self.up_3(third))
        output: torch.Tensor = self.proj_1(first + self.up_2(second))
        return output
